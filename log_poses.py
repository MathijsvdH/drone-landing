import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import json
from pathlib import Path

import numpy as np

from envs.landing_aviary import PAD_HEIGHT, PAD_SIZE, LandingAviary
from evaluate import checkpoint_label, load_agent, run_dir, training_config, training_env_kwargs
from pid_baseline import PID_GAINS, PIDLander
from record_video import route_path

# Replays episodes and writes every frame's poses to JSON, so a demo video can be rendered outside PyBullet (Blender).
# Evaluation is deterministic and seeded, so a logged episode is exactly the evaluated one; the outcome is printed
# to compare with the eval CSV. One frame per control step (30 Hz); Blender interpolates between keyframes.
# Coordinates: metres, z up (the same in Blender). Quaternions are stored as (w, x, y, z), Blender's order
# (PyBullet's own order is x, y, z, w).


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Log per-frame poses of episodes for rendering in Blender.")
    parser.add_argument("--model", type=Path, required=True,
                        help="model .zip, or 'pid' (then --task gives the task and the stage's PID gains)")
    parser.add_argument("--task", type=Path, default=None, help="with --model pid: the model whose task to fly")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--pid-gains", choices=PID_GAINS, default=None,
                        help="with --model pid: these gains instead of the task model's stage gains (e.g. road)")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="default: <run>/poses/ (for the PID: results/pid/poses/)")
    return parser.parse_args()


def make_policy(args: argparse.Namespace, env: LandingAviary):
    if str(args.model) == "pid":
        gains = PID_GAINS.get(args.pid_gains or training_config(args.task).get("preset"), {})
        return PIDLander(speed_limit=env.SPEED_LIMIT, dt=env.CTRL_TIMESTEP, feedforward=env.own_velocity_obs, **gains)
    return load_agent(args.model, deterministic=True)


def frame(env: LandingAviary) -> dict:
    state = env._getDroneStateVector(0)
    x, y, z, w = state[3:7]
    return {
        "t": round(env.step_counter / env.PYB_FREQ, 5),
        "drone_pos": state[0:3].round(5).tolist(),
        "drone_quat": [round(float(v), 6) for v in (w, x, y, z)],
        "rotor_rpm": state[16:20].round(1).tolist(),  # for spinning the propellers
        "pad_pos": env.pad_pos.round(5).tolist(),  # centre of the pad's top surface
        "pad_heading": round(float(np.arctan2(env.pad_vel[1], env.pad_vel[0])), 6),  # driving direction (rad)
        "pad_speed": round(float(np.linalg.norm(env.pad_vel)), 5),
        **({"pad_curvature": round(float(env.road_curvature), 6)} if env.road_route else {}),  # 1/m, + = left; steering
    }


def road_points(env: LandingAviary, spacing: float = 0.5) -> list[list[float]]:
    # Stage road: the whole route as (x, y, heading) every `spacing` m, from 40 m behind the start (straight) to a few
    # seconds after the episode, so Blender can lay the track along it
    path = route_path(env, behind=40.0, after=8.0)
    lead = [path[0][0:2] + (path[1][0:2] - path[0][0:2]) * f for f in np.arange(0.0, 1.0, spacing / 40.0)]
    step = max(1, int(round(spacing / (np.linalg.norm(env.pad_vel) * env.PYB_TIMESTEP))))
    heading0 = path[0][2]
    points = [[*xy, heading0] for xy in lead] + [list(point) for point in path[1::step]]
    return [[round(float(v), 4) for v in point] for point in points]


def log_episode(env: LandingAviary, policy, seed: int) -> dict:
    obs, _ = env.reset(seed=seed)
    policy.reset()
    road = road_points(env) if env.road_route else None
    frames = [frame(env)]
    while True:
        obs, _, terminated, truncated, info = env.step(policy.act(obs))
        frames.append(frame(env))
        if terminated or truncated:
            break
    return {"seed": seed, "outcome": info["outcome"], "touchdown_speed": info["touchdown_speed"],
            "touchdown_offset": info["touchdown_offset"], "frames": frames, **({"road_path": road} if road else {})}


def main() -> None:
    args = parse_args()
    is_pid = str(args.model) == "pid"
    if is_pid and args.task is None:
        raise SystemExit("--model pid needs --task <model .zip> for the task (and the stage's gains)")
    env_kwargs = training_env_kwargs(args.task if is_pid else args.model)
    if is_pid:
        env_kwargs["relative_action_scale"] = None  # the PID gives absolute commands with its own feedforward
    env = LandingAviary(**env_kwargs)
    policy = make_policy(args, env)
    label = "pid" if is_pid else checkpoint_label(args.model)
    out_dir = args.out_dir or (Path("results/pid/poses") if is_pid else run_dir(args.model) / "poses")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"policy": str(args.model), "task": str(args.task or args.model), "fps": env.CTRL_FREQ,
            "pad_size": PAD_SIZE, "pad_height": PAD_HEIGHT, "drone_model": "cf2x (mesh: gym_pybullet_drones/assets/cf2.dae)",
            "env_kwargs": {k: (list(v) if isinstance(v, tuple) else v) for k, v in env_kwargs.items()},
            "quaternion_order": "w, x, y, z"}
    for seed in args.seeds:
        episode = log_episode(env, policy, seed)
        out = out_dir / f"{label}{'_' + Path(args.task).parent.parent.name if is_pid else ''}_seed{seed}.json"
        out.write_text(json.dumps({**meta, **episode}))
        speed = episode["touchdown_speed"]
        detail = f", {speed:.2f} m/s, {episode['touchdown_offset'] * 100:.1f} cm" if speed is not None else ""
        print(f"seed {seed}: {episode['outcome']}{detail}, {len(episode['frames'])} frames -> {out}")
    env.close()


if __name__ == "__main__":
    main()
