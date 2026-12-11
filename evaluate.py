import os

# One torch thread: the policy sees one observation at a time, and parallel workers would otherwise fight over cores
# with busy-waiting helper threads (same as train.py; evaluation results are identical either way)
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
import multiprocessing
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from gym_pybullet_drones.utils.utils import sync

from envs.landing_aviary import LandingAviary
from envs.sensors import SENSOR_LAYERS, SENSOR_LEVELS
from pid_baseline import PID_GAINS, PIDLander


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run fixed-seed evaluation episodes and write a CSV.")
    policy = parser.add_mutually_exclusive_group(required=True)
    policy.add_argument("--model", type=Path, help="path to a saved model .zip")
    policy.add_argument("--pid", action="store_true", help="evaluate the PID baseline instead of an agent")
    parser.add_argument("--episodes", type=int, default=100)
    # Episode i uses seed + i. Default 1000 keeps eval starts apart from the training seeds (0..n_envs-1)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=None,
                        help="default: <run>/eval/<checkpoint>_seed<seed>_n<episodes>[_<settings>].csv "
                             "(results/pid/eval/ for --pid)")
    parser.add_argument("--workers", type=int, default=1,
                        help="parallel processes; each runs a block of seeds, so the CSV is the same as with 1")
    parser.add_argument("--pad-speed", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
                        help="pad speed range in m/s; default: the model's training range (static for --pid)")
    parser.add_argument("--own-velocity-obs", action="store_true",
                        help="PID only: 15-value observation and pad-velocity feedforward "
                             "(agents always use the observation they were trained with)")
    parser.add_argument("--action-rate-limit", type=float, default=None,
                        help="PID only: max change of the velocity command per step (m/s), the same safety layer "
                             "the agent was trained with (agents use the limit from their config.json)")
    parser.add_argument("--speed-limit", type=float, default=None,
                        help="PID only: max commanded speed (m/s), default 1.0 (agents use their config.json)")
    # Task settings: default from an agent's config.json (off for the PID); given here, they override it
    parser.add_argument("--drag", action="store_true", help="air drag on")
    parser.add_argument("--start-following", action="store_true", help="drone starts flying along with the pad")
    parser.add_argument("--pad-per-physics-step", action="store_true", help="move the pad every physics step")
    parser.add_argument("--pad-accel", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
                        help="pad changes speed, accelerating/braking at this rate (m/s^2)")
    parser.add_argument("--pid-gains", choices=PID_GAINS, default=None,
                        help="PID only: the gains tuned for this stage (pid_baseline.PID_GAINS); default: the static / slow gains")
    parser.add_argument("--landing-guard", type=int, nargs="?", const=1, default=0, choices=[0, 1, 2],
                        help="PID only: fly through the landing guard, 1 = v1, 2 = v2 (agents use their config.json)")
    parser.add_argument("--road-route", action="store_true",
                        help="stage road: the vehicle drives straights and bends (agents and PID; docs/road_design.md)")
    parser.add_argument("--strict-guard", action="store_true",
                        help="the landing guard's limit also holds after the rate limiter (2026-12-11 test; agents and PID)")
    parser.add_argument("--guard-descent-scale", type=float, default=None,
                        help="multiply the descent the landing guard allows (2026-12-11 sweep; agents and PID)")
    parser.add_argument("--pad-accel-obs", action="store_true",
                        help="PID only: the pad's acceleration in the observation (agents use their config.json)")
    parser.add_argument("--sensor-level", choices=SENSOR_LEVELS, default=None,
                        help="stage cam: measured instead of true state (envs/sensors.py); for agents too, as a "
                             "robustness test. Default: the model's own setting (perfect information before run 22)")
    parser.add_argument("--filter-obs", "--pid-filter", dest="filter_obs", action="store_true",
                        help="with --sensor-level: the position slots show the filter's estimate instead of the last "
                             "camera fix (the PID's filter; for an agent design run C, same information as the PID)")
    parser.add_argument("--estimator-gain", type=float, default=None,
                        help="with --sensor-level: gain of the position filter (guard and --filter-obs); default 0.3")
    parser.add_argument("--sensor-layers", nargs="+", choices=SENSOR_LAYERS, default=None,
                        help="which sensors are imperfect (default all three); to see which one hurts")
    parser.add_argument("--stochastic", action="store_true", help="sample actions instead of taking the mean")
    parser.add_argument("--gui", action="store_true", help="watch in real time (demo only)")
    args = parser.parse_args()
    if args.own_velocity_obs and not args.pid:
        parser.error("--own-velocity-obs is only for --pid; an agent's observation comes from its config.json")
    if args.action_rate_limit is not None and not args.pid:
        parser.error("--action-rate-limit is only for --pid; an agent's limit comes from its config.json")
    if args.speed_limit is not None and not args.pid:
        parser.error("--speed-limit is only for --pid; it changes what an agent's actions mean")
    if args.pid_gains and not args.pid:
        parser.error("--pid-gains is only for --pid")
    if args.landing_guard and not args.pid:
        parser.error("--landing-guard is only for --pid; an agent's guard setting comes from its config.json")
    if args.pad_accel_obs and not args.pid:
        parser.error("--pad-accel-obs is only for --pid; an agent's observation comes from its config.json")
    if args.filter_obs and not args.sensor_level:
        parser.error("--filter-obs needs --sensor-level")
    if args.estimator_gain is not None and not args.sensor_level:
        parser.error("--estimator-gain needs --sensor-level")
    if args.sensor_layers and not args.sensor_level:
        parser.error("--sensor-layers needs --sensor-level")
    if args.gui and args.workers > 1:
        parser.error("--gui needs --workers 1")
    return args


class AgentPolicy:
    # Same reset/act interface as PIDLander, so both run through the exact same episode loop

    def __init__(self, model: PPO, deterministic: bool, normalizer=None, frame_stack: int = 1):
        self.model = model
        self.deterministic = deterministic
        self.normalizer = normalizer  # the training run's VecNormalize statistics (frozen), or None
        self.frame_stack = frame_stack
        self.stack = None

    def reset(self) -> None:
        self.stack = None

    def act(self, obs):
        if self.normalizer is not None:
            obs = self.normalizer.normalize_obs(obs)
        if self.frame_stack > 1:
            # Same as SB3's VecFrameStack: zeros at the start of an episode, newest observation last
            if self.stack is None:
                self.stack = np.zeros((*obs.shape[:-1], obs.shape[-1] * self.frame_stack), dtype=obs.dtype)
            self.stack = np.roll(self.stack, -obs.shape[-1], axis=-1)
            self.stack[..., -obs.shape[-1]:] = obs
            obs = self.stack
        action, _ = self.model.predict(obs, deterministic=self.deterministic)
        return action


def run_dir(model: Path) -> Path:
    # Checkpoints live in <run>/checkpoints/, the final model in <run>/
    return model.parent.parent if model.parent.name == "checkpoints" else model.parent


def checkpoint_label(model: Path) -> str:
    # model_3000000_steps.zip -> 3000k, model.zip -> final
    if model.stem.startswith("model_") and model.stem.endswith("_steps"):
        return f"{int(model.stem.split('_')[1]) // 1000}k"
    return "final" if model.stem == "model" else model.stem


def training_config(model: Path) -> dict:
    # Checkpoints live in <run>/checkpoints/, so look one folder up as well
    config_path = next(path for path in (model.parent / "config.json", model.parent.parent / "config.json")
                       if path.exists())
    return json.loads(config_path.read_text())


def training_env_kwargs(model: Path) -> dict:
    # The env settings a model was trained with, so it is evaluated on the same task and observation
    config = training_config(model)
    # Older runs have no pad_speed (static pad) or own_velocity_obs (12-value observation) in their config.
    # Training landing limits (safety margin) and reward settings are left out on purpose: evaluation always uses the
    # milestone limits, and rewards don't change the outcome (only the CSV's return column).
    return {
        "pad_speed_range": tuple(config.get("pad_speed", (0.0, 0.0))),
        "own_velocity_obs": config.get("own_velocity_obs", False),
        "action_rate_limit": config.get("action_rate_limit"),  # None for runs before run 6
        # Fast pad / changing speed (runs before 7 don't have these: slow pad, hover start)
        "speed_limit": config.get("speed_limit", 1.0),
        "drag": config.get("drag", False),
        "start_following": config.get("start_following", False),
        "pad_per_physics_step": config.get("pad_per_physics_step", False),
        "pad_accel_range": tuple(config["pad_accel"]) if config.get("pad_accel") else None,
        "pad_accel_obs": config.get("pad_accel_obs", False),
        "relative_action_scale": config.get("relative_action_scale"),  # None = absolute actions (before run 11)
        "landing_guard": config.get("landing_guard", False),  # off for runs before 17
        # Stage cam (run 22 on); older runs had perfect information
        "sensor_level": config.get("sensor_level"),
        "sensor_layers": tuple(config.get("sensor_layers") or SENSOR_LAYERS),
        "marker_obs": config.get("marker_obs", False),
        # Stage road (run 25 on)
        "road_route": config.get("road_route", False),
        "strict_guard": config.get("strict_guard", False),
    }


def run_episode(env: LandingAviary, policy: AgentPolicy | PIDLander, seed: int, gui: bool) -> dict:
    obs, _ = env.reset(seed=seed)
    policy.reset()
    start = env.INIT_XYZS[0].copy()
    pad_vel = env.pad_vel.copy()
    reward_sums: dict[str, float] = {}
    total, steps, wall_start = 0.0, 0, time.time()
    max_speed, max_tilt = 0.0, 0.0  # in-flight safety: loss of control shows here even when the landing still counts
    guard_steps = 0  # how often the landing guard had to slow the descent (only reported when it is on)
    seen_steps, estimate_errors = 0, []  # sensor model on: how often the marker was seen, how wrong the estimate was
    bend_steps = 0  # stage road: steps while the vehicle is in a bend
    blind_steps, entry_error = 0, None  # sensor model on: time below the camera's minimum height, error on entering it
    while True:
        obs, reward, terminated, truncated, info = env.step(policy.act(obs))
        total += reward
        steps += 1
        state = env._getDroneStateVector(0)
        max_speed = max(max_speed, float(np.linalg.norm(state[10:13])))
        max_tilt = max(max_tilt, float(np.degrees(max(abs(state[7]), abs(state[8])))))
        guard_steps += int(info.get("guard_clipped", False))
        bend_steps += int(env.road_route and env.road_curvature != 0.0)
        if "estimate_error" in info:
            seen_steps += int(info["marker_visible"])
            estimate_errors.append(info["estimate_error"])
            # Blind-zone hypothesis (2026-12-09): the less time spent dead-reckoning below the camera's minimum
            # height, the less the estimate drifts before touchdown
            if state[2] - env.pad_pos[2] < env.sensors.level.cam_min_height:
                blind_steps += 1
                if entry_error is None:
                    entry_error = info["estimate_error"]
        for key, value in info.items():
            if key.startswith("reward/"):
                reward_sums[key] = reward_sums.get(key, 0.0) + value
        if gui:
            sync(steps, wall_start, env.CTRL_TIMESTEP)
        if terminated or truncated:
            break
    return {
        "seed": seed,
        "outcome": info["outcome"],
        "success": info["outcome"] == "landed",
        "steps": steps,
        "duration_s": steps * env.CTRL_TIMESTEP,
        "return": total,
        "touchdown_speed": info["touchdown_speed"],
        "touchdown_offset": info["touchdown_offset"],
        "max_speed": max_speed,
        "max_tilt_deg": max_tilt,
        "start_x": start[0],
        "start_y": start[1],
        "start_z": start[2],
        "pad_speed": float(np.linalg.norm(pad_vel)),
        "pad_heading_deg": float(np.degrees(np.arctan2(pad_vel[1], pad_vel[0]))),
        **({"pad_accel": env.pad_accel, "pad_speed_end": float(np.linalg.norm(env.pad_vel))}
           if env.pad_accel_range is not None else {}),
        **({"guard_steps": guard_steps} if env.landing_guard else {}),
        # Stage road: was the vehicle in a bend at the end (touchdown), and how sharp is the route's sharpest bend
        **({"bend_at_end": env.road_curvature != 0.0, "curvature_end": env.road_curvature,
            "lateral_acc_end": float(np.linalg.norm(env.pad_acc)), "bend_steps_share": bend_steps / steps}
           if env.road_route else {}),
        # The error at the end is the one the drone landed with (touchdown or the last step)
        **({"marker_seen_share": seen_steps / steps, "estimate_error_mean": float(np.mean(estimate_errors)),
            "estimate_error_max": float(np.max(estimate_errors)), "estimate_error_end": estimate_errors[-1],
            "blind_zone_s": blind_steps * env.CTRL_TIMESTEP, "estimate_error_blind_entry": entry_error,
            "dead_reckon_end_s": env.sensors.time_since_detection}
           if estimate_errors else {}),
        **reward_sums,
    }


def load_agent(model: Path, deterministic: bool) -> AgentPolicy:
    # A model trained with --normalize-obs only works with the statistics saved at the same step:
    # checkpoints/model_<steps>_steps.zip -> checkpoints/model_vecnormalize_<steps>_steps.pkl, model.zip -> vecnormalize.pkl
    normalizer = None
    if training_config(model).get("normalize_obs"):
        stats = (model.with_name(model.name.replace("model_", "model_vecnormalize_")).with_suffix(".pkl")
                 if model.parent.name == "checkpoints" else model.parent / "vecnormalize.pkl")
        with open(stats, "rb") as file:
            normalizer = pickle.load(file)
        normalizer.training = False  # frozen: evaluation must not change the statistics
    return AgentPolicy(PPO.load(model, device="cpu"), deterministic, normalizer,
                       training_config(model).get("frame_stack", 1))


def make_policy(args: argparse.Namespace, env: LandingAviary) -> AgentPolicy | PIDLander:
    if args.pid:
        gains = PID_GAINS[args.pid_gains] if args.pid_gains else {}
        return PIDLander(speed_limit=env.SPEED_LIMIT, dt=env.CTRL_TIMESTEP, feedforward=args.own_velocity_obs, **gains)
    return load_agent(args.model, deterministic=not args.stochastic)


def run_seeds(job: tuple) -> tuple[list[dict], int]:
    # One worker: its own env and policy, a contiguous block of seeds. Every episode starts from env.reset(seed),
    # so the result of a seed does not depend on which episodes ran before it in the same env.
    args, env_kwargs, seeds = job
    env = LandingAviary(gui=args.gui, **env_kwargs)
    policy = make_policy(args, env)
    rows = [run_episode(env, policy, int(seed), args.gui) for seed in seeds]
    obs_size = env.obs_size
    env.close()
    return rows, obs_size


def default_out(args: argparse.Namespace, pad_speed: tuple) -> Path:
    # <policy>_seed<first>_n<episodes>[_<task settings>].csv; task settings only when they are not the policy's own
    if args.pid:
        folder = Path("results/pid/eval")
        name = "pid" + ("_ff" if args.own_velocity_obs else "")
        name += f"_rate{args.action_rate_limit:g}" if args.action_rate_limit is not None else ""
        name += f"_vmax{args.speed_limit:g}" if args.speed_limit is not None else ""
        name += "_accelobs" if args.pad_accel_obs else ""
        name += {0: "", 1: "_guard", 2: "_guard2"}[args.landing_guard]
        name += f"_gains_{args.pid_gains}" if args.pid_gains else ""
        name += "_filter" if args.filter_obs else ""
    else:
        folder = run_dir(args.model) / "eval"
        name = checkpoint_label(args.model) + ("_stochastic" if args.stochastic else "") + ("_filter" if args.filter_obs else "")
    name += f"_seed{args.seed}_n{args.episodes}"
    if args.pid or args.pad_speed is not None:  # the PID has no task of its own, so its pad speed is always named
        name += f"_pad{pad_speed[0]:g}-{pad_speed[1]:g}"
    name += "".join(f"_{label}" for label, flag in (("drag", args.drag), ("follow", args.start_following),
                                                    ("pps", args.pad_per_physics_step)) if flag)
    if args.pad_accel is not None:
        name += f"_accel{args.pad_accel[0]:g}-{args.pad_accel[1]:g}"
    if args.road_route:
        name += "_road"
    if args.strict_guard:
        name += "_strictguard"
    if args.guard_descent_scale is not None:
        name += f"_gscale{args.guard_descent_scale:g}"
    if args.sensor_level:
        name += f"_sens-{args.sensor_level}"
        if args.sensor_layers and set(args.sensor_layers) != set(SENSOR_LAYERS):
            name += "-" + "-".join(layer for layer in SENSOR_LAYERS if layer in args.sensor_layers)
        if args.estimator_gain is not None:
            name += f"_egain{args.estimator_gain:g}"
    return folder / f"{name}.csv"


def main() -> None:
    args = parse_args()
    if args.pid:
        env_kwargs = {"pad_speed_range": (0.0, 0.0), "own_velocity_obs": args.own_velocity_obs,
                      "action_rate_limit": args.action_rate_limit,
                      "speed_limit": args.speed_limit if args.speed_limit is not None else 1.0,
                      "pad_accel_obs": args.pad_accel_obs,
                      "landing_guard": args.landing_guard}
    else:
        env_kwargs = training_env_kwargs(args.model)
    if args.pad_speed is not None:
        env_kwargs["pad_speed_range"] = tuple(args.pad_speed)
    for flag in ("drag", "start_following", "pad_per_physics_step"):
        if getattr(args, flag):
            env_kwargs[flag] = True
    if args.pad_accel is not None:
        env_kwargs["pad_accel_range"] = tuple(args.pad_accel)
    if args.road_route:
        env_kwargs["road_route"] = True
    if args.strict_guard:
        if not env_kwargs.get("landing_guard"):
            raise SystemExit("--strict-guard needs a landing guard (the model's config or --landing-guard)")
        env_kwargs["strict_guard"] = True
    if args.guard_descent_scale is not None:
        if not env_kwargs.get("landing_guard"):
            raise SystemExit("--guard-descent-scale needs a landing guard (the model's config or --landing-guard)")
        env_kwargs["guard_descent_scale"] = args.guard_descent_scale
    if args.sensor_level:
        env_kwargs["sensor_level"] = args.sensor_level
        env_kwargs["sensor_layers"] = tuple(args.sensor_layers or SENSOR_LAYERS)
        env_kwargs["estimate_obs"] = args.filter_obs
        if args.estimator_gain is not None:
            env_kwargs["estimator_gain"] = args.estimator_gain
    pad_speed = env_kwargs["pad_speed_range"]
    out = args.out or default_out(args, pad_speed)
    out.parent.mkdir(parents=True, exist_ok=True)

    blocks = np.array_split(np.arange(args.seed, args.seed + args.episodes), max(1, min(args.workers, args.episodes)))
    jobs = [(args, env_kwargs, block) for block in blocks]
    if len(jobs) == 1:
        results = [run_seeds(jobs[0])]
    else:
        # spawn: fresh processes, no forked torch / PyBullet state from this one
        with multiprocessing.get_context("spawn").Pool(len(jobs)) as pool:
            results = pool.map(run_seeds, jobs)
    rows = [row for block_rows, _ in results for row in block_rows]
    obs_size = results[0][1]

    df = pd.DataFrame(rows)
    df.insert(0, "policy", "pid" if args.pid else "agent")
    df.insert(1, "model", "" if args.pid else str(args.model))
    df.to_csv(out, index=False)

    touched = df[df["outcome"].isin(["landed", "bad_landing"])]
    print(f"\n{len(df)} episodes, seeds {args.seed}..{args.seed + args.episodes - 1}, "
          f"pad speed {pad_speed[0]:g}-{pad_speed[1]:g} m/s, {obs_size}-value observation")
    print(f"success rate:      {df['success'].mean():.0%}")
    print(f"outcomes:          {df['outcome'].value_counts().to_dict()}")
    if len(touched):
        print(f"touchdown speed:   median {touched['touchdown_speed'].median():.3f} m/s, "
              f"max {touched['touchdown_speed'].max():.3f}")
        print(f"touchdown offset:  median {touched['touchdown_offset'].median():.3f} m, "
              f"max {touched['touchdown_offset'].max():.3f}")
    if len(touched):
        rings = ", ".join(f"{(touched['touchdown_offset'] < cm / 100).mean():.0%} < {cm} cm" for cm in (2, 3, 5))
        print(f"precision:         {rings}")
        soft = ", ".join(f"{(touched['touchdown_speed'] < v).mean():.0%} < {v:.2f}" for v in (0.15, 0.20, 0.25))
        print(f"softness:          {soft} m/s")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
