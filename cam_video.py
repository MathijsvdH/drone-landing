import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pybullet as p
from PIL import Image, ImageDraw

from envs.landing_aviary import PAD_HEIGHT, LandingAviary
from envs.sensors import SENSOR_LEVELS
from evaluate import load_agent, training_env_kwargs
from pid_baseline import PID_GAINS, PIDLander
from record_video import HOLD_SECONDS, render, reset_with_floor, video_env
from scenery import paint_sky

# Stage cam: what a downward camera on the drone would see, next to the chase view. An illustration only: no controller
# sees these images. The sensor model (envs/sensors.py) hands them a marker fix with noise, delay and dropouts, and they
# fly on the filter's estimate. Drawn over the image: the true pad centre (only the simulation knows it), the last
# camera fix (held while the marker is lost) and the filter's estimate, so the drift in the blind zone is visible.

WIDTH, HEIGHT = 1280, 720
BAR = 40  # caption bar at the top and the note at the bottom
CAM = HEIGHT - 2 * BAR  # square onboard image
SIDE = WIDTH - CAM
CAM_BELOW = 0.02  # m below the drone's centre, so the camera doesn't see its own body

GREEN, WHITE, ORANGE, RED = (60, 220, 90), (250, 250, 250), (255, 150, 30), (230, 60, 50)
DARK = (20, 20, 20)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Video of the onboard camera view in stage cam (illustration).")
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--model", type=Path, default=Path("final/models/20_fast_25kmh_seed0/model_4000000_steps.zip"))
    policy.add_argument("--pid", action="store_true",
                        help="the PID + filter with the gains tuned for this sensor level, on the model's task")
    parser.add_argument("--sensor-level", choices=SENSOR_LEVELS, default="realistic")
    # 0.6 for both controllers, as in the stage cam test (docs/experiments.md 2026-12-09)
    parser.add_argument("--estimator-gain", type=float, default=0.6)
    # Dev seeds only (docs/autopilot.md): videos must not touch the test ranges
    parser.add_argument("--strict-guard", action="store_true", help="the guard's limit also holds after the rate limiter")
    parser.add_argument("--guard-descent-scale", type=float, default=1.0,
                        help="multiply the descent the guard allows (the cam test of 2026-12-11 used 1.5 with --strict-guard)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[2000, 2001, 2002])
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args()


class PadMarker:
    # A landing "H" on the pad (visual only, no collision), so the onboard image has a marker to show. The physics pad
    # never rotates, so neither does the marker.
    PARTS = [([0.15, 0.025], [0.0, 0.11]), ([0.15, 0.025], [0.0, -0.11]), ([0.025, 0.11], [0.0, 0.0])]

    def __init__(self, env: LandingAviary):
        self.env = env
        self.bodies = []
        for half, offset in self.PARTS:
            visual = p.createVisualShape(p.GEOM_BOX, halfExtents=[*half, 0.002], rgbaColor=[0.98, 0.8, 0.1, 1],
                                         physicsClientId=env.CLIENT)
            body = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=visual,
                                     basePosition=[0, 0, -10], physicsClientId=env.CLIENT)
            self.bodies.append((body, np.array([*offset, 0.002])))

    def place(self) -> None:
        for body, offset in self.bodies:
            position = [self.env.pad_pos[0] + offset[0], self.env.pad_pos[1] + offset[1], PAD_HEIGHT + offset[2]]
            p.resetBasePositionAndOrientation(body, position, [0, 0, 0, 1], physicsClientId=self.env.CLIENT)


def camera_matrices(env: LandingAviary) -> tuple[np.ndarray, list, list]:
    # Looks along the drone's body z axis (down), image top = the drone's nose, as in the sensor model's field of view
    state = env._getDroneStateVector(0)
    rotation = np.array(p.getMatrixFromQuaternion(state[3:7])).reshape(3, 3)
    down, nose = -rotation[:, 2], rotation[:, 0]
    eye = state[0:3] + down * CAM_BELOW
    view = p.computeViewMatrix(eye.tolist(), (eye + down).tolist(), nose.tolist(), physicsClientId=env.CLIENT)
    fov = 2 * SENSOR_LEVELS[env.sensor_level].cam_half_fov_deg
    proj = p.computeProjectionMatrixFOV(fov=fov, aspect=1.0, nearVal=0.01, farVal=60, physicsClientId=env.CLIENT)
    return eye, view, proj


def shoot(env: LandingAviary, view, proj, width: int, height: int) -> np.ndarray:
    _, _, rgba, _, segmentation = p.getCameraImage(width, height, view, proj, shadow=1,
                                                   renderer=p.ER_TINY_RENDERER, physicsClientId=env.CLIENT)
    rgb = np.reshape(rgba, (height, width, 4))[:, :, :3].astype(np.uint8)
    return paint_sky(rgb, np.reshape(segmentation, (height, width)))


def to_pixel(point: np.ndarray, view, proj, size: int) -> tuple[float, float] | None:
    # PyBullet's matrices are column-major (OpenGL)
    clip = np.reshape(proj, (4, 4)).T @ np.reshape(view, (4, 4)).T @ np.append(point, 1.0)
    if clip[3] <= 0:
        return None  # behind the camera
    x, y = clip[0] / clip[3], clip[1] / clip[3]
    return (x + 1) / 2 * size, (1 - y) / 2 * size


def marker_state(env: LandingAviary) -> str:
    sensors = env.sensors
    if sensors.marker_visible:
        return "SEEN"
    captured, axis = sensors.cam_history[0]  # the frame the detector works on (cam_delay steps old)
    level = sensors.level
    if -captured[2] < level.cam_min_height:
        return f"LOST: blind zone (< {level.cam_min_height * 100:.0f} cm)"
    if not sensors._markerInView(captured, axis):
        return "LOST: out of view (tilt)"
    return "LOST: missed (blur / glare)"


def onboard(env: LandingAviary, state_text: str) -> Image.Image:
    eye, view, proj = camera_matrices(env)
    image = Image.fromarray(shoot(env, view, proj, CAM, CAM))
    draw = ImageDraw.Draw(image)
    drone = env._getDroneStateVector(0)[0:3]
    pixel = lambda point: to_pixel(point, view, proj, CAM)

    # 10 cm landing zone around the true centre, in the pad's plane
    ring = [pixel(env.pad_pos + 0.10 * np.array([np.cos(a), np.sin(a), 0])) for a in np.linspace(0, 2 * np.pi, 48)]
    if all(point is not None for point in ring):
        draw.line(ring, fill=GREEN, width=2)
    true_centre = pixel(env.pad_pos)
    if true_centre:
        x, y = true_centre
        draw.line((x - 12, y, x + 12, y), fill=GREEN, width=3)
        draw.line((x, y - 12, x, y + 12), fill=GREEN, width=3)
    fix = pixel(drone + env.sensors.rel_pos)  # held while the marker is lost
    if fix:
        x, y = fix
        draw.line((x - 9, y - 9, x + 9, y + 9), fill=WHITE, width=3)
        draw.line((x - 9, y + 9, x + 9, y - 9), fill=WHITE, width=3)
    estimate = pixel(drone + env.estimator.estimate)
    if estimate:
        x, y = estimate
        draw.ellipse((x - 14, y - 14, x + 14, y + 14), outline=ORANGE, width=4)

    seen = state_text == "SEEN"
    draw.rectangle((0, 0, CAM, 36), fill=(30, 110, 50) if seen else (140, 30, 25))
    draw.text((12, 7), f"marker {state_text}", fill=WHITE, font_size=20)
    return image


def panel(env: LandingAviary, label: str, state_text: str, blind_time: float) -> Image.Image:
    image = Image.new("RGB", (SIDE, CAM - SIDE * 9 // 16), (32, 32, 36))
    draw = ImageDraw.Draw(image)
    drone = env._getDroneStateVector(0)[0:3]
    height = (drone[2] - env.pad_pos[2]) * 100
    error = np.linalg.norm((env.estimator.estimate - (env.pad_pos - drone))[0:2]) * 100
    lines = [
        (label, WHITE),
        (f"height above pad  {height:5.0f} cm", WHITE),
        (f"marker            {state_text}", (120, 230, 140) if state_text == "SEEN" else (255, 120, 110)),
        (f"last fix          {env.sensors.time_since_detection:4.2f} s ago", WHITE),
        (f"estimate error    {error:4.1f} cm (horizontal)", ORANGE),
        (f"time in blind zone {blind_time:4.1f} s", WHITE),
    ]
    for i, (text, colour) in enumerate(lines):
        draw.text((20, 16 + 30 * i), text, fill=colour, font_size=20)
    legend = [(GREEN, "+  true pad centre, 10 cm zone (simulation only)"),
              (WHITE, "x  last camera fix (held when lost)"),
              (ORANGE, "o  filter estimate: what the controller flies on")]
    for i, (colour, text) in enumerate(legend):
        draw.text((20, 196 + 24 * i), text, fill=colour, font_size=17)
    return image


def frame(env: LandingAviary, marker: PadMarker, label: str, caption: str, blind_time: float) -> np.ndarray:
    marker.place()
    state_text = marker_state(env)
    canvas = Image.new("RGB", (WIDTH, HEIGHT), DARK)
    canvas.paste(onboard(env, state_text), (0, BAR))
    chase_h = SIDE * 9 // 16
    canvas.paste(Image.fromarray(render(env, width=SIDE, height=chase_h)), (CAM, BAR))  # the plain follow view
    canvas.paste(panel(env, label, state_text, blind_time), (CAM, BAR + chase_h))
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 10), caption, fill=(240, 240, 240), font_size=20)
    draw.text((16, HEIGHT - BAR + 10),
              "Illustration: no controller sees this image. They get a modelled marker fix (noise, delay, dropouts) "
              "and fly on the filter estimate.", fill=(190, 190, 190), font_size=16)
    return np.asarray(canvas)


def main() -> None:
    args = parse_args()
    env_kwargs = training_env_kwargs(args.model)
    if args.pid:
        env_kwargs["relative_action_scale"] = None  # the PID gives absolute velocity commands, as in compare_video.py
    env_kwargs.update(sensor_level=args.sensor_level, estimate_obs=True, estimator_gain=args.estimator_gain,
                      strict_guard=args.strict_guard, guard_descent_scale=args.guard_descent_scale)
    label = "PID + filter" if args.pid else f"agent ({args.model.parent.name}) + filter"
    if args.strict_guard:
        label += f", guard {args.guard_descent_scale:g}x strict"
    out = args.out or Path("results/compare/2026-12-11_cam_video") / (
        f"{'pid' if args.pid else args.model.parent.name}_{args.sensor_level}"
        f"{'_strict' if args.strict_guard else ''}{f'_gscale{args.guard_descent_scale:g}' if args.guard_descent_scale != 1.0 else ''}_seeds_"
        f"{'_'.join(str(seed) for seed in args.seeds)}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)

    env = video_env(**env_kwargs)
    if args.pid:
        policy = PIDLander(speed_limit=env.SPEED_LIMIT, dt=env.CTRL_TIMESTEP, feedforward=env.own_velocity_obs,
                           **PID_GAINS[f"cam_{args.sensor_level}"])
    else:
        policy = load_agent(args.model, deterministic=True)
    fps = env.CTRL_FREQ  # one frame per control step = real time
    with imageio.get_writer(out, fps=fps, codec="libx264", quality=7) as video:
        for seed in args.seeds:
            obs, _ = reset_with_floor(env, seed)
            marker = PadMarker(env)
            policy.reset()
            blind_time = 0.0  # below the camera's minimum height, where the drone dead-reckons
            while True:
                caption = (f"{args.sensor_level} sensors   seed {seed}   vehicle {np.linalg.norm(env.pad_vel) * 3.6:.0f} km/h"
                           f"   t = {env.step_counter / env.PYB_FREQ:4.1f} s")
                video.append_data(frame(env, marker, label, caption, blind_time))
                obs, _, terminated, truncated, info = env.step(policy.act(obs))
                height = env._getDroneStateVector(0)[2] - env.pad_pos[2]
                blind_time += env.CTRL_TIMESTEP * (height < env.sensors.level.cam_min_height)
                if terminated or truncated:
                    break
            result = info["outcome"]
            if info["touchdown_speed"] is not None:
                result += f"   {info['touchdown_speed']:.2f} m/s   {info['touchdown_offset'] * 100:.1f} cm off centre"
            final = frame(env, marker, label, f"{args.sensor_level} sensors   seed {seed}   {result}", blind_time)
            for _ in range(int(HOLD_SECONDS * fps)):
                video.append_data(final)
            print(f"seed {seed}: {result}   blind zone {blind_time:.1f} s")
    env.close()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
