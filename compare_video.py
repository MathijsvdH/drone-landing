import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image

from envs.landing_aviary import LandingAviary
from evaluate import AgentPolicy, load_agent, training_config, training_env_kwargs
from pid_baseline import PID_GAINS, PIDLander
from record_video import HOLD_SECONDS, caption, pretty_frame, render, reset_with_floor, video_env
from scenery import add_scenery


# Two models side by side on the same seeds, for results/compare/. The shorter episode freezes on its last frame.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Record two models side by side on the same seeds.")
    parser.add_argument("--left", type=Path, required=True, help="model .zip shown on the left")
    parser.add_argument("--right", type=Path, required=True,
                        help="model .zip shown on the right, or 'pid': the PID baseline on the left model's task "
                             "(with feedforward, and the gains tuned for the left model's stage)")
    parser.add_argument("--labels", nargs=2, required=True, metavar=("LEFT", "RIGHT"))
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True, help="e.g. results/compare/<date>_<topic>/<name>.mp4")
    parser.add_argument("--pretty", action="store_true",
                        help="demo look: full-size truck with the pad on its roof, road, trees, sky (visual only)")
    parser.add_argument("--camera", choices=["chase", "wide", "pip"], default="chase", help="with --pretty")
    parser.add_argument("--pid-gains", choices=PID_GAINS, default=None,
                        help="with --right pid: these gains instead of the left model's stage gains (e.g. road)")
    # Task settings added after the model was trained, applied to both sides (evaluate.py has the same flags)
    parser.add_argument("--road-route", action="store_true", help="stage road: straights and bends")
    parser.add_argument("--strict-guard", action="store_true", help="the guard's limit also holds after the rate limiter")
    return parser.parse_args()


def make_policy(path: Path, env: LandingAviary, stage: str | None) -> AgentPolicy | PIDLander:
    if str(path) == "pid":
        gains = PID_GAINS.get(stage, {})  # the gains tuned for the left model's stage; A/B use the defaults
        return PIDLander(speed_limit=env.SPEED_LIMIT, dt=env.CTRL_TIMESTEP, feedforward=env.own_velocity_obs, **gains)
    return load_agent(path, deterministic=True)


def episode(path: Path, env_kwargs: dict, label: str, seed: int, stage: str | None,
            pretty: bool, camera: str) -> list[np.ndarray]:
    env = video_env(**env_kwargs)
    policy = make_policy(path, env, stage)
    if pretty:
        obs, _ = env.reset(seed=seed)
        truck = add_scenery(env, seed)
    else:
        obs, _ = reset_with_floor(env, seed)
    shot = (lambda: pretty_frame(env, truck, camera)) if pretty else (lambda: render(env))
    policy.reset()
    frames = []
    while True:
        speed = np.linalg.norm(env.pad_vel)  # current speed: it changes from stage accel on
        now = f"truck {speed * 3.6:.0f} km/h" if pretty else f"pad {speed:.2f} m/s"
        frames.append(caption(shot(), f"{label}   seed {seed}   {now}   t = {env.step_counter / env.PYB_FREQ:4.1f} s"))
        obs, _, terminated, truncated, info = env.step(policy.act(obs))
        if terminated or truncated:
            break
    result = info["outcome"]
    if info["touchdown_speed"] is not None:
        result += f"  {info['touchdown_speed']:.2f} m/s  {info['touchdown_offset'] * 100:.1f} cm"
    frames.append(caption(shot(), f"{label}   seed {seed}   {result}"))
    env.close()
    print(f"{label} seed {seed}: {result}")
    return frames


def half(frame: np.ndarray) -> np.ndarray:
    return np.asarray(Image.fromarray(frame).resize((frame.shape[1] // 2, frame.shape[0] // 2)))


def main() -> None:
    args = parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Each side gets the settings it was trained with (its own observation); the task itself must be the same.
    # The PID flies the left model's task with the left model's observation.
    left_kwargs = training_env_kwargs(args.left)
    stage = args.pid_gains or training_config(args.left).get("preset")  # for the PID's gains
    for flag in ("road_route", "strict_guard"):
        if getattr(args, flag):
            left_kwargs[flag] = True
    # The PID gives absolute velocity commands with its own feedforward, so it never uses relative actions
    right_kwargs = ({**left_kwargs, "relative_action_scale": None} if str(args.right) == "pid"
                    else {**training_env_kwargs(args.right),
                          **{flag: True for flag in ("road_route", "strict_guard") if getattr(args, flag)}})
    interface_keys = {"own_velocity_obs", "pad_accel_obs", "relative_action_scale"}  # what a policy sees and outputs
    if {k: v for k, v in left_kwargs.items() if k not in interface_keys} != \
            {k: v for k, v in right_kwargs.items() if k not in interface_keys}:
        raise SystemExit("left and right were trained on different tasks")
    env = LandingAviary()
    fps = env.CTRL_FREQ  # one frame per control step = real-time playback, as in record_video.py
    env.close()
    with imageio.get_writer(args.out, fps=fps, codec="libx264", quality=8) as video:
        for seed in args.seeds:
            left = episode(args.left, left_kwargs, args.labels[0], seed, stage, args.pretty, args.camera)
            right = episode(args.right, right_kwargs, args.labels[1], seed, stage, args.pretty, args.camera)
            for i in range(max(len(left), len(right)) + int(HOLD_SECONDS * fps)):
                frame = np.hstack([half(left[min(i, len(left) - 1)]), half(right[min(i, len(right) - 1)])])
                video.append_data(np.ascontiguousarray(frame))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
