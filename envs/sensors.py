from collections import deque
from dataclasses import dataclass

import numpy as np

# Stage cam: what the drone measures instead of the true state (docs/cam_design.md). Three layers, each can be switched
# on alone: the camera sees a marker on the pad (relative position), the vehicle broadcasts its velocity over a
# datalink, and the drone estimates its own velocity (IMU / optical flow). Attitude and angular velocity stay exact.
SENSOR_LAYERS = ("camera", "datalink", "own_velocity")


@dataclass(frozen=True)
class SensorLevel:
    # Camera + marker (relative position)
    cam_noise: float  # m, std per axis at zero distance ...
    cam_noise_per_m: float  # ... plus this fraction of the distance (a marker gets fewer pixels further away)
    cam_depth_factor: float  # the vertical (depth) error of a downward camera is larger than the sideways one
    cam_delay: int  # control steps (33 ms) between capturing a frame and having the pose
    cam_min_height: float  # m above the pad; lower, the marker no longer fits in the image
    cam_half_fov_deg: float  # the pad centre must be within this angle of the camera axis (which tilts with the drone)
    cam_miss: float  # share of frames where detection fails anyway (blur, glare) ...
    cam_miss_burst: float  # ... in runs of this many frames on average
    # Datalink (the vehicle's velocity and acceleration)
    link_period: int  # control steps between packets (3 = 10 Hz)
    link_delay: int  # control steps from sending to receiving
    link_noise: float  # m/s per axis (the vehicle's own GPS velocity error)
    link_loss: float  # share of packets lost ...
    link_loss_burst: float  # ... in runs of this many packets on average (radio links lose packets in bursts)
    # Own velocity
    own_noise: float  # m/s per axis, every step
    own_bias: float  # m/s per axis, std of a bias drawn per episode (optical flow / IMU drift; white noise alone would
    # average out when the drone dead-reckons through a dropout, a bias does not)


# Judgement calls, to be checked against rendered marker detection (cam_design.md step 0b). "realistic" uses the
# Tello EDU's mission-pad detection as the reference for the close-range loss (only above 0.3 m).
SENSOR_LEVELS = {
    "mild": SensorLevel(cam_noise=0.0025, cam_noise_per_m=0.005, cam_depth_factor=2.0, cam_delay=1,
                        cam_min_height=0.08, cam_half_fov_deg=60.0, cam_miss=0.02, cam_miss_burst=2.0,
                        link_period=3, link_delay=2, link_noise=0.02, link_loss=0.02, link_loss_burst=2.0,
                        own_noise=0.01, own_bias=0.01),
    "realistic": SensorLevel(cam_noise=0.005, cam_noise_per_m=0.01, cam_depth_factor=2.0, cam_delay=2,
                             cam_min_height=0.30, cam_half_fov_deg=45.0, cam_miss=0.05, cam_miss_burst=3.0,
                             link_period=3, link_delay=3, link_noise=0.05, link_loss=0.10, link_loss_burst=5.0,
                             own_noise=0.03, own_bias=0.03),
    "harsh": SensorLevel(cam_noise=0.01, cam_noise_per_m=0.02, cam_depth_factor=2.0, cam_delay=3,
                         cam_min_height=0.30, cam_half_fov_deg=35.0, cam_miss=0.15, cam_miss_burst=5.0,
                         link_period=6, link_delay=6, link_noise=0.10, link_loss=0.25, link_loss_burst=10.0,
                         own_noise=0.05, own_bias=0.06),
}


class BurstLoss:
    # Two-state (Gilbert-Elliott) loss model: once lost, the next one is lost too with probability 1 - 1 / burst, so
    # losses come in runs of `burst` on average, while the long-run loss share stays `loss`.

    def __init__(self, loss: float, burst: float):
        self.loss = loss
        self.recover = 1.0 / burst
        self.start = loss * self.recover / (1.0 - loss) if loss > 0 else 0.0
        self.lost = False

    def reset(self, rng: np.random.Generator) -> None:
        self.lost = bool(rng.random() < self.loss)

    def step(self, rng: np.random.Generator) -> bool:
        self.lost = bool(rng.random() < (1.0 - self.recover if self.lost else self.start))
        return self.lost


class SensorModel:

    def __init__(self, level: SensorLevel, layers: tuple[str, ...], dt: float):
        unknown = set(layers) - set(SENSOR_LAYERS)
        if unknown:
            raise ValueError(f"unknown sensor layers {unknown}; choose from {SENSOR_LAYERS}")
        self.level = level
        self.layers = set(layers)
        self.dt = dt
        self.cam_miss = BurstLoss(level.cam_miss, level.cam_miss_burst)
        self.link_loss = BurstLoss(level.link_loss, level.link_loss_burst)

    def reset(self, rng: np.random.Generator, rel_pos: np.ndarray, pad_vel: np.ndarray, pad_acc: np.ndarray,
              own_vel: np.ndarray, down_axis: np.ndarray) -> None:
        # The drone starts already following the vehicle with working sensors, so the first readings are the true
        # state (plus noise from the first update on)
        lv = self.level
        self.rng = rng
        self.step_count = 0
        self.cam_history = deque([(rel_pos.copy(), down_axis.copy())] * (lv.cam_delay + 1), maxlen=lv.cam_delay + 1)
        self.link_history = deque([(pad_vel.copy(), pad_acc.copy())] * (lv.link_delay + 1), maxlen=lv.link_delay + 1)
        self.rel_pos = rel_pos.copy()
        self.pad_vel = pad_vel.copy()
        self.pad_acc = pad_acc.copy()
        self.marker_visible = True
        self.fresh = True  # a new camera measurement arrived this step
        self.time_since_detection = 0.0
        self.own_bias = rng.normal(0.0, lv.own_bias, 3) if "own_velocity" in self.layers else np.zeros(3)
        self.own_vel = own_vel + self.own_bias
        self.cam_miss.reset(rng)
        self.link_loss.reset(rng)

    def update(self, rel_pos: np.ndarray, pad_vel: np.ndarray, pad_acc: np.ndarray, own_vel: np.ndarray,
               down_axis: np.ndarray) -> None:
        lv = self.level
        self.step_count += 1
        if "camera" in self.layers:
            self.cam_history.append((rel_pos.copy(), down_axis.copy()))
            captured, axis = self.cam_history[0]  # the frame taken cam_delay steps ago
            missed = self.cam_miss.step(self.rng)
            self.fresh = self._markerInView(captured, axis) and not missed
            if self.fresh:
                sigma = lv.cam_noise + lv.cam_noise_per_m * float(np.linalg.norm(captured))
                self.rel_pos = captured + self.rng.normal(0.0, sigma, 3) * np.array([1.0, 1.0, lv.cam_depth_factor])
                self.time_since_detection = 0.0
            else:
                self.time_since_detection += self.dt  # the last measurement is held, as a real pipeline hands it over
            self.marker_visible = self.fresh
        else:
            self.rel_pos = rel_pos.copy()
        if "datalink" in self.layers:
            self.link_history.append((pad_vel.copy(), pad_acc.copy()))
            sent = self.step_count - lv.link_delay
            if sent >= 0 and sent % lv.link_period == 0 and not self.link_loss.step(self.rng):
                velocity, acceleration = self.link_history[0]
                # Horizontal noise only: the vehicle drives on flat ground, so its vertical velocity is known to be 0
                self.pad_vel = velocity + self.rng.normal(0.0, lv.link_noise, 3) * np.array([1.0, 1.0, 0.0])
                self.pad_acc = acceleration.copy()
        else:
            self.pad_vel, self.pad_acc = pad_vel.copy(), pad_acc.copy()
        if "own_velocity" in self.layers:
            self.own_vel = own_vel + self.own_bias + self.rng.normal(0.0, lv.own_noise, 3)
        else:
            self.own_vel = own_vel.copy()

    def _markerInView(self, rel_pos: np.ndarray, down_axis: np.ndarray) -> bool:
        # rel_pos = pad minus drone, so the drone's height above the pad top is -rel_pos[2]
        if -rel_pos[2] < self.level.cam_min_height:
            return False
        distance = float(np.linalg.norm(rel_pos))
        if distance == 0.0:
            return False
        angle = np.degrees(np.arccos(np.clip(np.dot(rel_pos / distance, down_axis), -1.0, 1.0)))
        return bool(angle <= self.level.cam_half_fov_deg)


class RelativePositionEstimator:
    # Complementary filter on the relative position: between camera frames, predict with the measured relative velocity
    # (dead reckoning); on each frame, move a share `gain` of the way towards it. A frame shows where the pad was
    # `delay` steps ago, so it is compared with the estimate for that moment, not with the current one.
    # Used by the landing guard (agent and PID alike) and by the PID's filter, so both rely on the same estimate.

    def __init__(self, gain: float, delay: int, dt: float):
        self.gain, self.delay, self.dt = gain, delay, dt

    def reset(self, rel_pos: np.ndarray) -> None:
        self.estimate = rel_pos.copy()
        self.increments: deque = deque([np.zeros(3)] * self.delay, maxlen=self.delay)

    def update(self, rel_vel: np.ndarray, measurement: np.ndarray | None) -> np.ndarray:
        step = rel_vel * self.dt
        self.estimate = self.estimate + step
        if self.delay:
            self.increments.append(step)
        if measurement is not None:
            then = self.estimate - sum(self.increments, np.zeros(3))
            self.estimate = self.estimate + self.gain * (measurement - then)
        return self.estimate
