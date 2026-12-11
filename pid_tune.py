import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import itertools
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

from envs.landing_aviary import LandingAviary
from envs.sensors import SENSOR_LEVELS
from evaluate import run_episode
from pid_baseline import PIDLander

# Tunes the PID per stage (accel: fast vehicle that speeds up and brakes, fast: the same at a constant speed) on
# validation seeds, like the slow stage's KI sweep:
# the baseline gets its settings chosen on the same seeds as the agent's checkpoints, never on test seeds.
ACCEL_ENV = {"pad_speed_range": (4.0, 8.33), "speed_limit": 10.0, "drag": True, "start_following": True,
              "pad_per_physics_step": True, "pad_accel_range": (1.0, 2.0), "own_velocity_obs": True,
              "action_rate_limit": 0.08, "pad_accel_obs": True}
FAST_ENV = {k: v for k, v in ACCEL_ENV.items() if k != "pad_accel_range"}  # constant speed (preset fast)
STAGE_ENV = {"accel": ACCEL_ENV, "fast": FAST_ENV, "cam": {**FAST_ENV, "estimate_obs": True}}
STAGE_ENV["cam_descent"] = STAGE_ENV["cam"]
STAGE_ENV["cam_guard"] = {**STAGE_ENV["cam"], "strict_guard": True}
STAGE_ENV["road"] = {**FAST_ENV, "road_route": True, "strict_guard": True}
GRID_ACCEL = {
    "kp": [2.4, 3.6, 4.8],  # first sweep: 1.2 < 2.4 (40% vs 56% averaged over the grid)
    "ki": [0.5, 1.0],  # needed again at speed (drag + the inner loop's velocity lag); first sweep: 0 -> 7%, 2 overshoots
    "accel_lead": [0.0, 0.3],  # s; 0 = ignore the broadcast acceleration; 0.6 was worse in the first sweep
    "align_radius": [0.15, 0.3],  # start descending when this close horizontally
    "steady_descent": [False, True],  # only descend while the vehicle is not changing speed
}
# fast: no speed changes, so the acceleration options do nothing; KP from the slow stage's value up, KI because of drag
GRID_FAST = {
    "kp": [1.2, 2.4, 3.6, 4.8],
    "ki": [0.0, 0.5, 1.0],
    "align_radius": [0.15, 0.3],
}
# cam: stage fast with the sensor model; the PID steers on the filter's estimate (--pid-filter). New knobs: a faster
# descent spends less time dead-reckoning through the blind last 30 cm (the PID's estimate drifted ~9 cm there in the
# first smoke test), and the filter gain trades camera noise (low gain) against drift (high gain).
GRID_CAM = {
    "kp": [1.2, 2.4],  # lower KP amplifies the camera noise less
    "ki": [0.0, 1.0],
    "align_radius": [0.15, 0.3],
    "min_descent": [0.15, 0.3, 0.5],  # m/s near the pad (default 0.15)
    "descent_gain": [0.6, 1.5],  # descent speed per metre of height (default 0.6)
    "estimator_gain": [0.1, 0.3, 0.6],  # env setting: share of the way to each camera fix
}
# cam_descent (2026-12-11): the blind-zone test. Only the constant descent speed (min = max) changes, the rest stays at
# cam_realistic. In the last 20 cm the guard caps the PID anyway; a faster approach reaches the blind zone sooner and the
# rate limiter carries part of that speed through it, which is what the agent does (experiments.md 2026-12-11).
GRID_CAM_DESCENT = {
    "kp": [2.4],
    "ki": [1.0],
    "align_radius": [0.3],
    "descent": [0.5, 0.75, 1.0, 1.5],  # m/s, sets min_descent and max_descent; 0.5 = the tuned cam_realistic
    "estimator_gain": [0.6],
}
# cam_guard (2026-12-11): the PID's descent speed re-tuned for each guard descent limit, strict guard on. Without it the
# PID's own 0.5 m/s would cap it once the guard allows more, and the sweep would compare a tuned agent with a detuned PID.
GRID_CAM_GUARD = {
    "kp": [2.4],
    "ki": [1.0],
    "align_radius": [0.3],
    "descent": [0.5, 0.75, 1.0, 1.5],
    "estimator_gain": [0.6],
    "guard_descent_scale": [1.0, 1.5, 2.0, 3.0],
}
# road: the fast gains plus the tools for bends: feed the broadcast (centripetal) acceleration forward, and descend only
# on a straight (steady_descent: no descent while the broadcast acceleration is non-zero)
GRID_ROAD = {
    "kp": [2.4, 3.6],
    "ki": [0.5, 1.0],
    "align_radius": [0.15, 0.3],
    "accel_lead": [0.0, 0.15, 0.3],
    "steady_descent": [False, True],
}
GRIDS = {"accel": GRID_ACCEL, "fast": GRID_FAST, "cam": GRID_CAM, "cam_descent": GRID_CAM_DESCENT,
         "cam_guard": GRID_CAM_GUARD, "road": GRID_ROAD}
ENV_PARAMS = {"estimator_gain", "guard_descent_scale"}  # grid keys that set the environment, not the PID


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sweep PID gains for a stage on validation seeds.")
    parser.add_argument("--stage", choices=GRIDS, default="accel")
    parser.add_argument("--seed", type=int, default=500, help="validation seeds; never tune on the test seeds")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--workers", type=int, default=15)
    parser.add_argument("--pad-speed", type=float, nargs=2, default=None, metavar=("MIN", "MAX"),
                        help="override the stage's vehicle speed range (m/s), e.g. 4 5.56 for a 14-20 km/h vehicle")
    parser.add_argument("--landing-guard", type=int, default=0, choices=[0, 1, 2],
                        help="tune through the landing guard (the same safety layer the agent flies with)")
    parser.add_argument("--sensor-level", choices=SENSOR_LEVELS, default=None,
                        help="stage cam: noise level of the sensor model (needed with --stage cam)")
    parser.add_argument("--out", type=Path, default=None, help="default: results/pid/val/tune_<stage>.csv")
    return parser.parse_args()


def evaluate_config(job: tuple[dict, int, int, dict]) -> list[dict]:
    params, seed, episodes, env_kwargs = job
    env = LandingAviary(**env_kwargs, **{k: v for k, v in params.items() if k in ENV_PARAMS})
    gains = {k: v for k, v in params.items() if k not in ENV_PARAMS}
    if "descent" in gains:  # one constant descent speed
        gains["min_descent"] = gains["max_descent"] = gains.pop("descent")
    policy = PIDLander(speed_limit=env.SPEED_LIMIT, dt=env.CTRL_TIMESTEP, feedforward=True, **gains)
    rows = [{**params, **run_episode(env, policy, seed + i, gui=False)} for i in range(episodes)]
    env.close()
    return rows


def main() -> None:
    args = parse_args()
    grid = GRIDS[args.stage]
    env_kwargs = {**STAGE_ENV[args.stage], "landing_guard": args.landing_guard}
    name = args.stage
    if args.pad_speed is not None:
        env_kwargs["pad_speed_range"] = tuple(args.pad_speed)
        name += f"_pad{args.pad_speed[0]:g}-{args.pad_speed[1]:g}"
    name += {0: "", 1: "_guard", 2: "_guard2"}[args.landing_guard]
    if args.stage.startswith("cam"):
        if not args.sensor_level:
            raise SystemExit("--stage cam needs --sensor-level")
        env_kwargs["sensor_level"] = args.sensor_level
        name += f"_sens-{args.sensor_level}"
    args.out = args.out or Path(f"results/pid/val/tune_{name}.csv")
    configs = [dict(zip(grid, values)) for values in itertools.product(*grid.values())]
    with Pool(args.workers) as pool:
        results = pool.map(evaluate_config, [(params, args.seed, args.episodes, env_kwargs) for params in configs])
    df = pd.DataFrame([row for rows in results for row in rows])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    # Same rule as the slow stage's PID: highest success, then the fastest
    summary = df.groupby(list(grid)).agg(success=("success", "mean"), time_s=("duration_s", "median"),
                                         touchdown_max=("touchdown_speed", "max"), offset_max=("touchdown_offset", "max"),
                                         tilt_max=("max_tilt_deg", "max"))
    summary = summary.sort_values(["success", "time_s"], ascending=[False, True])
    print(summary.head(12).round(3).to_string())
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
