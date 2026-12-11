import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no window: WSL has no display by default
import matplotlib.pyplot as plt
import numpy as np

from envs.landing_aviary import LandingAviary
from envs.sensors import SENSOR_LAYERS, SENSOR_LEVELS
from evaluate import load_agent, run_dir, training_env_kwargs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot what an agent sees (its observation) during one episode")
    parser.add_argument("--model", type=Path, required=True, help="e.g. results/20_fast_25kmh/checkpoints/model_4000000_steps.zip")
    parser.add_argument("--seed", type=int, default=2000, help="one episode; default from the dev range 2000-2299")
    parser.add_argument("--sensor-level", choices=SENSOR_LEVELS, default=None,
                        help="stage cam: the agent sees measured values; true values are drawn in grey")
    parser.add_argument("--estimator-gain", type=float, default=0.6, help="filter gain, 0.6 = the realistic test")
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args()


def observation_groups(env: LandingAviary) -> list[str]:
    # Same order as LandingAviary._computeObs, every group 3 values except the marker flags
    groups = ["relative position (pad - drone) [m]", "relative velocity (pad - drone) [m/s]",
              "roll / pitch / yaw [rad]", "angular velocity [rad/s]"]
    if env.own_velocity_obs:
        groups.append("own velocity [m/s]")
    if env.action_rate_limit is not None:
        frame = "relative to pad" if env.relative_action_scale is not None else "absolute"
        groups.append(f"last applied command, {frame} [m/s]")
    if env.pad_accel_obs:
        groups.append("pad acceleration [m/s^2]")
    if env.marker_obs:
        groups.append("marker visible / age of fix [-, s]")
    return groups


def main() -> None:
    args = parse_args()
    env_kwargs = training_env_kwargs(args.model)
    if args.sensor_level:
        # Same settings as the stage-cam test: the position slots show the filter's estimate (--filter-obs)
        env_kwargs.update(sensor_level=args.sensor_level, sensor_layers=SENSOR_LAYERS, estimate_obs=True,
                          estimator_gain=args.estimator_gain)
    env = LandingAviary(gui=False, **env_kwargs)
    policy = load_agent(args.model, deterministic=True)

    obs, _ = env.reset(seed=args.seed)
    policy.reset()
    seen, true_values, marker = [obs.reshape(-1)], [], [True]  # marker[k] belongs to seen[k]
    while True:
        state = env._getDroneStateVector(0)
        rel_pos, own_vel = env.pad_pos - state[0:3], state[10:13]
        true_values.append(np.hstack([rel_pos, env.pad_vel - own_vel, own_vel, env.pad_acc]))
        obs, _, terminated, truncated, info = env.step(policy.act(obs))
        marker.append(info.get("marker_visible", True))
        if terminated or truncated:
            break
        seen.append(obs.reshape(-1))
    env.close()

    seen, true_values = np.array(seen), np.array(true_values)
    time = np.arange(len(seen)) * env.CTRL_TIMESTEP
    groups = observation_groups(env)
    # Which true-value columns belong to which observation group (only the ones the sensor model changes)
    true_cols = {0: slice(0, 3), 1: slice(3, 6)}
    if env.own_velocity_obs:
        true_cols[4] = slice(6, 9)
    if env.pad_accel_obs:
        true_cols[len(groups) - 1 - int(env.marker_obs)] = slice(9, 12)

    fig, axes = plt.subplots(len(groups), 1, figsize=(10, 2.1 * len(groups)), sharex=True)
    column = 0
    for i, (ax, name) in enumerate(zip(axes, groups)):
        width = 2 if name.startswith("marker") else 3
        labels = ["roll", "pitch", "yaw"] if name.startswith("roll") else ["x", "y", "z"]
        for j, label in enumerate(labels[:width]):
            ax.plot(time, seen[:, column + j], label=label, color=f"C{j}")
            if args.sensor_level and i in true_cols:
                ax.plot(time, true_values[:, true_cols[i]][:, j], color="grey", lw=0.8, ls="--")
        if args.sensor_level:
            # Shade the steps where the camera did not see the marker (e.g. the blind zone in the last 30 cm)
            ax.fill_between(time, 0, 1, where=~np.array(marker[:len(time)], dtype=bool),
                            transform=ax.get_xaxis_transform(), color="red", alpha=0.08, lw=0)
        column += width
        ax.set_title(name, fontsize=9, loc="left")
        ax.legend(fontsize=7, loc="upper right", ncol=3)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("time [s]")
    level = f", sensors {args.sensor_level}\ngrey dashed = true value, red = marker not seen" if args.sensor_level else ""
    fig.suptitle(f"{run_dir(args.model).name} {args.model.stem} - seed {args.seed}: {info['outcome']}, {seen.shape[1]} inputs{level}", fontsize=10)
    fig.tight_layout()

    out = args.out or Path("results/compare") / f"obs_{run_dir(args.model).name}_seed{args.seed}" \
        f"{'_sens-' + args.sensor_level if args.sensor_level else ''}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"{info['outcome']}, {len(seen)} steps, {seen.shape[1]} inputs -> {out}")


if __name__ == "__main__":
    main()
