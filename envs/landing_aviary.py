import time

import numpy as np
import pybullet as p
import gymnasium as gym
from gymnasium import spaces

from gym_pybullet_drones.envs.BaseRLAviary import BaseRLAviary
from gym_pybullet_drones.utils.enums import ActionType, DroneModel, ObservationType, Physics

from envs.sensors import SENSOR_LAYERS, SENSOR_LEVELS, RelativePositionEstimator, SensorModel

# Pad: flat box lying on the ground plane (metres)
PAD_SIZE = 0.5
PAD_HEIGHT = 0.05

# Start position relative to the pad centre
START_XY_RANGE = 1.0  # horizontal offset sampled uniformly in [-range, +range]
START_Z_RANGE = (1.0, 1.5)  # height above the ground
# Following start (fast pad): the drone starts with the pad's velocity plus this error per horizontal axis (m/s),
# like the GPS-following phase before a real landing on a moving vehicle
FOLLOW_VEL_ERROR = 0.5

# Changing pad speed: the pad drives toward a new target speed (from pad_speed_range) every few seconds,
# speeding up or braking at an acceleration drawn per episode from pad_accel_range
SPEED_SEGMENT_SEC = (1.0, 3.0)
# Stage road (docs/road_design.md): the vehicle drives straights and bends at its constant speed. At 25 km/h a 15-40 m
# radius would be 1.2-3.2 m/s^2 sideways, a car driving normally through a bend; capped at ROAD_MAX_LATERAL_ACC.
ROAD_RADIUS = (15.0, 40.0)  # m
# Bends are never sharper than this: the rate limiter changes the velocity command by at most 0.08 m/s per 33 ms =
# 2.4 m/s^2, so no controller can follow a vehicle turning harder (step 0, experiments.md 2026-12-11: ~10% success
# above it for both). Capped at exactly the limiter's rate (user's choice), so the sharpest bends have no margin.
ROAD_MAX_LATERAL_ACC = 2.4  # m/s^2
ROAD_BEND_DEG = (30.0, 90.0)  # heading change per bend
ROAD_STRAIGHT_SEC = (1.0, 4.0)

# Success criteria (milestone 1). Evaluation always uses these; training can use stricter ones
MAX_TOUCHDOWN_SPEED = 0.5  # m/s, relative to the pad
MAX_TOUCHDOWN_OFFSET = 0.10  # m, horizontal distance to the pad centre

# Crash / out-of-bounds limits
MAX_TILT = 1.0  # rad (~57 deg) on roll or pitch; the built-in PID recovers fine from ~35 deg at 1 m/s
MAX_HORIZONTAL_DIST = 3.0  # m from the pad centre
MAX_HEIGHT = 3.0  # m above the pad

# Reward terms
PROGRESS_WEIGHT = 10.0  # x (previous - current distance); potential-based, so the optimal policy is unchanged
TIME_PENALTY = -0.01  # every step, so hovering forever is not free
LANDING_REWARD = 100.0  # soft, centred touchdown (at the exact centre if the reward is graded, run 7)
BAD_LANDING_PENALTY = -20.0  # touched the pad too fast or off-centre; mild so the agent doesn't avoid the pad
CRASH_PENALTY = -100.0  # ground contact, too much tilt, or out of bounds

# Landing guard (stage fast, run 17): a safety layer that only limits how fast the drone may descend, like the landing
# logic of real autopilots (PX4 slows the descent near the ground, MPC_LAND_ALT / MPC_LAND_SPEED, and its precision
# landing only descends within a horizontal radius of the target, PLD_HACC_RAD).
GUARD_RADIUS = 0.04  # m; within this horizontal offset the cone allows a touchdown
GUARD_SLOPE = 2.0  # cone: no descent below 2 x (horizontal offset - GUARD_RADIUS) above the pad
GUARD_TAU = 0.5  # s; above the cone, approach its boundary no faster than in this time (the rate limiter can follow)
GUARD_LAND_SPEED = 0.25  # m/s, max descent right at the pad ...
GUARD_LAND_GAIN = 1.0  # ... plus this much per metre of height (so ~0.3 m/s in the last 5 cm)
# Guard v2 (2026-12-04): run 17's failures were soft grazes off-centre, the drone hanging at its contact height while the
# vehicle pulled ahead. v2 measures height from where the drone touches, climbs back when it is below the cone (PX4's
# precision landing also climbs when the target drifts off at low height), and always allows a slow final descent.
GUARD_CONTACT_HEIGHT = 0.04  # m; centre-of-mass height above the pad top at first contact (measured 2.5-4.0 cm)
GUARD_CLIMB = 0.5  # m/s, max climb the guard commands to get back above the cone
GUARD_MIN_DESCENT = 0.1  # m/s, always allowed above the cone, so the last centimetres don't take forever
GUARD_DEADBAND = 0.04  # m; v2 only climbs when this far below the cone (in between: hold), so a wobble doesn't bob
# v2's cone, chosen with the PID on seeds 100000-100299 (all 12 tried variants 100%; this one is the tightest that
# costs little time: 7.65 s vs 7.3 s without a guard, max offset 4.6 cm). v1 keeps GUARD_RADIUS / GUARD_SLOPE.
GUARD2_RADIUS = 0.05
GUARD2_SLOPE = 1.5


class LandingAviary(BaseRLAviary):

    def __init__(self,
                 drone_model: DroneModel = DroneModel.CF2X,
                 physics: Physics = Physics.PYB,
                 pyb_freq: int = 240,
                 ctrl_freq: int = 30,
                 gui: bool = False,
                 record: bool = False,
                 speed_limit: float = 1.0,
                 episode_len_sec: float = 15.0,
                 pad_speed_range: tuple[float, float] = (0.0, 0.0),
                 own_velocity_obs: bool = False,
                 touchdown_speed_limit: float = MAX_TOUCHDOWN_SPEED,
                 touchdown_offset_limit: float = MAX_TOUCHDOWN_OFFSET,
                 fast_reset: bool = True,
                 action_rate_limit: float | None = None,
                 landing_reward_edge: float = LANDING_REWARD,
                 landing_speed_reward_edge: float = LANDING_REWARD,
                 bad_landing_penalty: float = BAD_LANDING_PENALTY,
                 drag: bool = False,
                 start_following: bool = False,
                 pad_per_physics_step: bool = False,
                 pad_accel_range: tuple[float, float] | None = None,
                 pad_accel_obs: bool = False,
                 relative_action_scale: float | None = None,
                 landing_guard: bool | int = False,
                 fast_speed_share: float | None = None,
                 sensor_level: str | None = None,
                 sensor_layers: tuple[str, ...] = SENSOR_LAYERS,
                 marker_obs: bool = False,
                 estimator_gain: float = 0.3,
                 estimate_obs: bool = False,
                 strict_guard: bool = False,
                 guard_descent_scale: float = 1.0,
                 road_route: bool = False,
                 ):
        self.EPISODE_LEN_SEC = episode_len_sec
        self.pad_speed_range = pad_speed_range  # m/s, sampled per episode; (0, 0) = static pad
        # Fast-pad settings, all off by default (then episodes are exactly as before):
        # - start_following: the drone starts flying along with the pad instead of hovering
        # - pad_per_physics_step: move the pad every physics step (240 Hz) instead of jumping once per control step;
        #   at 8.3 m/s a control-step jump is 28 cm, which would make the pad leap away under the drone
        # - pad_accel_range: the pad speeds up and brakes (m/s^2) instead of driving at one constant speed
        self.start_following = start_following
        self.pad_per_physics_step = pad_per_physics_step
        self.pad_accel_range = pad_accel_range
        # Stage road: the vehicle follows a route of straights and bends (constant speed) instead of a straight line
        self.road_route = road_route
        if road_route and pad_accel_range is not None:
            raise ValueError("road_route drives at a constant speed; it can't be combined with pad_accel_range")
        if road_route and pad_speed_range[0] <= 0:
            raise ValueError("road_route needs a moving vehicle (pad_speed_range above 0)")
        # Set before super().__init__, which already calls _observationSpace
        self.own_velocity_obs = own_velocity_obs
        # Max change of the velocity command per control step (m/s); None = commands applied as they come
        self.action_rate_limit = action_rate_limit
        self.applied_cmd = np.zeros(3)
        # Actions relative to the pad (from stage accel on, residual control): the action is a correction of at most this many m/s
        # on top of the pad's velocity, instead of an absolute velocity up to the speed limit. With speed limit 10 an
        # absolute action turns exploration noise into +-3 m/s; relative to the pad it stays at the slow stage's scale.
        # None = absolute velocity actions, as before.
        self.relative_action_scale = relative_action_scale
        # Landing guard: limits only the descent part of the velocity command (see GUARD_*), between the policy and the
        # rate limiter. Off = commands go through unchanged, as before.
        self.landing_guard = int(landing_guard)  # 0 off, 1 = v1 (run 17; True in its config), 2 = v2
        # Off: the guard only limits the command before the rate limiter, as in every run so far. On: its limit also
        # holds after the rate limiter (2026-12-11 test, evaluation only).
        self.strict_guard = strict_guard
        # Multiplies the descent the guard allows (1.0 = as designed). For the 2026-12-11 sweep: how fast should the drone
        # come down through the camera's blind zone? Faster means less estimate drift but harder touchdowns.
        self.guard_descent_scale = guard_descent_scale
        self.guard_clipped = False
        # Training only: this share of episodes draws the pad speed from the top quarter of pad_speed_range (where
        # stage fast's failures are); None = uniform, as before. Evaluation never sets it.
        self.fast_speed_share = fast_speed_share
        # The vehicle broadcasts its current acceleration (from stage accel on, like a datalink from a cooperative vehicle)
        self.pad_accel_obs = pad_accel_obs
        self.pad_acc = np.zeros(3)
        # Stage cam (envs/sensors.py): the observation, the relative action and the landing guard use what the drone
        # measures (camera, datalink, own velocity) instead of the true state. None = perfect information, as before.
        # Reward and outcome keep using the true state: they are the referee, not something the drone senses.
        self.sensor_level = sensor_level
        self.sensor_layers = tuple(sensor_layers)
        self.sensors: SensorModel | None = None
        if sensor_level is not None:
            level = SENSOR_LEVELS[sensor_level]
            self.sensors = SensorModel(level, self.sensor_layers, 1.0 / ctrl_freq)
            # The guard needs one position estimate that survives dropouts; the PID's filter uses the same estimator
            self.estimator = RelativePositionEstimator(estimator_gain, level.cam_delay, 1.0 / ctrl_freq)
        # Marker state in the observation (from stage cam on): is the marker seen now, and for how long it hasn't been
        self.marker_obs = marker_obs
        # The relative-position slots show the filter's estimate instead of the last camera fix: the PID's filter
        # (cam_design.md), or run C for an agent. Only meaningful with the sensor model on.
        self.estimate_obs = estimate_obs
        self.obs_size = (12 + 3 * own_velocity_obs + 3 * (action_rate_limit is not None) + 3 * pad_accel_obs
                         + 2 * marker_obs)
        self.pad_pos = np.array([0.0, 0.0, PAD_HEIGHT])  # centre of the pad's top surface
        self.pad_vel = np.zeros(3)
        # A landing only counts as "landed" under these limits. Training can make them stricter than the
        # milestone (a safety margin), so the agent's normal spread still passes the milestone at test time.
        self.touchdown_speed_limit = touchdown_speed_limit
        self.touchdown_offset_limit = touchdown_offset_limit
        # Precision ("archery board"): the landing reward drops linearly from LANDING_REWARD at the pad centre to
        # landing_reward_edge at the offset limit. Equal to LANDING_REWARD = the old flat reward.
        self.landing_reward_edge = landing_reward_edge
        # Softness (run 8): the same kind of cone on touchdown speed, LANDING_REWARD at 0 m/s down by
        # (LANDING_REWARD - landing_speed_reward_edge) at the speed limit. Both cones add up; the worst landing that
        # still counts (both at their limit) gets edge + speed edge - LANDING_REWARD, which must stay above a miss.
        self.landing_speed_reward_edge = landing_speed_reward_edge
        self.bad_landing_penalty = bad_landing_penalty
        self.world_state: int | None = None  # saved PyBullet world for the fast reset, set below
        if drag:
            physics = Physics.PYB_DRAG  # the library's drag model: air resistance grows with speed and rotor speed
        super().__init__(drone_model=drone_model,
                         num_drones=1,
                         physics=physics,
                         pyb_freq=pyb_freq,
                         ctrl_freq=ctrl_freq,
                         gui=gui,
                         record=record,
                         obs=ObservationType.KIN,
                         act=ActionType.VEL,
                         )
        self.SPEED_LIMIT = speed_limit  # library default is ~0.25 m/s, too slow to follow a moving pad
        # Not with GUI/recording: the library sets up its debug items and video logging in the full reset
        if fast_reset and not gui and not record:
            self.world_state = p.saveState(physicsClientId=self.CLIENT)

    def reset(self, seed=None, options=None):
        # The library's reset deletes the PyBullet world and reloads the plane and drone URDFs (~18 ms, as long
        # as ~30 control steps, so a third of the env time once episodes are ~2 s). The fast reset restores the
        # world saved right after it was built instead (same bodies, no contacts, zero velocities) and only moves
        # the drone to its new start. Checked: identical episodes, eval CSVs and training checkpoints.
        if self.world_state is None:
            return super().reset(seed=seed, options=options)
        gym.Env.reset(self, seed=seed, options=options)  # what the library's reset does first: seeds np_random
        p.restoreState(self.world_state, physicsClientId=self.CLIENT)
        self._housekeeping()
        self._updateAndStoreKinematicInformation()
        return self._computeObs(), self._computeInfo()

    def _housekeeping(self):
        # Called by the library on reset, after np_random is seeded
        xy = self.np_random.uniform(-START_XY_RANGE, START_XY_RANGE, size=2)
        z = self.np_random.uniform(*START_Z_RANGE)
        # Drawn after the start position, so a static pad gives exactly the same episodes as before
        heading = self.np_random.uniform(0, 2 * np.pi)
        speed = self.np_random.uniform(*self.pad_speed_range)
        if self.fast_speed_share is not None and self.np_random.random() < self.fast_speed_share:
            low, high = self.pad_speed_range
            speed = self.np_random.uniform(high - (high - low) / 4, high)
        self.pad_pos = np.array([0.0, 0.0, PAD_HEIGHT])
        self.pad_vel = speed * np.array([np.cos(heading), np.sin(heading), 0.0])
        self.pad_heading = np.array([np.cos(heading), np.sin(heading), 0.0])
        self.pad_time = 0.0
        self.pad_acc = np.zeros(3)
        # Extra draws only when a setting is on, after all the others, so default episodes don't change
        follow_error = np.zeros(3)
        if self.start_following:
            follow_error[0:2] = self.np_random.uniform(-FOLLOW_VEL_ERROR, FOLLOW_VEL_ERROR, size=2)
            # Start the pad half an episode's drive before the origin, so a fast pad stays on the ground plane
            # (its collision box is 200 x 200 m; 8.3 m/s x 15 s = 125 m)
            self.pad_pos = self.pad_pos - self.pad_vel * self.EPISODE_LEN_SEC / 2
        if self.pad_accel_range is not None:
            self.pad_accel = self.np_random.uniform(*self.pad_accel_range)
            self.speed_schedule = self._drawSpeedSchedule()
        if self.road_route:
            self.route = self._drawRoute(speed)
            self.road_curvature = self.route[0][1]
            self.pad_acc = self._centripetal()
        self.INIT_XYZS = np.array([[self.pad_pos[0] + xy[0], self.pad_pos[1] + xy[1], z]])
        if self.world_state is None:
            super()._housekeeping()  # library: zero its counters, (re)load plane, drone and pad
        else:
            self._housekeepingWithoutReload()
        start_vel = self.pad_vel + follow_error if self.start_following else np.zeros(3)
        if self.start_following:
            p.resetBaseVelocity(self.DRONE_IDS[0], linearVelocity=start_vel.tolist(), physicsClientId=self.CLIENT)
            self._movePadBody()
        self.ctrl[0].reset()  # the library never resets the PID, so integral errors leak between episodes
        self.prev_dist = float(np.linalg.norm(self.pad_pos - self.INIT_XYZS[0]))
        self.prev_rel_vel = np.zeros(3)
        self.outcome = "flying"
        self.reward_terms = self._zeroRewardTerms()
        self.touchdown_speed: float | None = None  # set on first contact with the pad
        self.touchdown_offset: float | None = None
        self.too_fast = False  # why a touchdown was a bad landing (both can be true)
        self.off_centre = False
        # The rate limiter starts from the drone's start velocity (0 from hover, ~ the pad's velocity when following)
        self.applied_cmd = start_vel.copy()
        if self.sensors is not None:
            # Own random stream, seeded from the episode's after every other draw, so the episode itself (start, vehicle)
            # is the same with and without sensor noise. The sensors start in _computeObs, once the state is known.
            self.sensor_rng = np.random.default_rng(int(self.np_random.integers(2**63)))
            self.sensors_started = False

    def _housekeepingWithoutReload(self):
        # The parts of BaseAviary._housekeeping that step() relies on, without reloading the world.
        # GUI-only fields stay as set by the first (full) housekeeping, since the fast reset is off with GUI.
        self.RESET_TIME = time.time()
        self.step_counter = 0
        self.last_clipped_action = np.zeros((self.NUM_DRONES, 4))
        self.pos = np.zeros((self.NUM_DRONES, 3))
        self.quat = np.zeros((self.NUM_DRONES, 4))
        self.rpy = np.zeros((self.NUM_DRONES, 3))
        self.vel = np.zeros((self.NUM_DRONES, 3))
        self.ang_v = np.zeros((self.NUM_DRONES, 3))
        # restoreState already put the pad back at the origin and the drone at rest; move the drone to its start
        p.resetBasePositionAndOrientation(self.DRONE_IDS[0], self.INIT_XYZS[0],
                                          p.getQuaternionFromEuler(self.INIT_RPYS[0]), physicsClientId=self.CLIENT)

    def _addObstacles(self):
        half = [PAD_SIZE / 2, PAD_SIZE / 2, PAD_HEIGHT / 2]
        self.PAD_ID = p.createMultiBody(
            baseMass=0,  # mass 0 = static body in PyBullet
            baseCollisionShapeIndex=p.createCollisionShape(p.GEOM_BOX, halfExtents=half,
                                                           physicsClientId=self.CLIENT),
            baseVisualShapeIndex=p.createVisualShape(p.GEOM_BOX, halfExtents=half,
                                                     rgbaColor=[0.2, 0.6, 0.2, 1],
                                                     physicsClientId=self.CLIENT),
            basePosition=[self.pad_pos[0], self.pad_pos[1], PAD_HEIGHT / 2],
            physicsClientId=self.CLIENT,
        )

    def step(self, action):
        # Move the pad before the physics steps, so the observation and reward at the end of this
        # step see the pad where it was during the step. The pad is teleported (it stays a static
        # body), which is fine because the episode ends at the first contact anyway.
        if not self.pad_per_physics_step:
            self._advancePad(self.CTRL_TIMESTEP)
        if self.relative_action_scale is not None:
            action = self._relativeToAbsolute(action)
        if self.landing_guard:
            action = self._guardLanding(action)
        if self.action_rate_limit is not None:
            action = self._limitActionRate(action)
            if self.landing_guard and self.strict_guard:
                action = self._enforceGuard(action)
        return super().step(action)

    def _physics(self, rpm, nth_drone):
        # The library calls this once per physics step, right before stepSimulation (also with drag on)
        if self.pad_per_physics_step:
            self._advancePad(self.PYB_TIMESTEP)
        super()._physics(rpm, nth_drone)

    def _advancePad(self, dt: float) -> None:
        if self.pad_accel_range is not None:
            self._updatePadSpeed(dt)
        elif self.road_route:
            self._followRoute(dt)
        self.pad_pos = self.pad_pos + self.pad_vel * dt
        self._movePadBody()

    def _movePadBody(self) -> None:
        p.resetBasePositionAndOrientation(self.PAD_ID, [self.pad_pos[0], self.pad_pos[1], PAD_HEIGHT / 2],
                                          [0, 0, 0, 1], physicsClientId=self.CLIENT)

    def _drawSpeedSchedule(self) -> list[tuple[float, float]]:
        # (start time, target speed) per segment, drawn at reset so a seed fixes the whole speed profile
        schedule, t = [], 0.0
        while t < self.EPISODE_LEN_SEC:
            t += self.np_random.uniform(*SPEED_SEGMENT_SEC)
            schedule.append((t, self.np_random.uniform(*self.pad_speed_range)))
        return schedule

    def _updatePadSpeed(self, dt: float) -> None:
        # Drive toward the current segment's target speed at the episode's acceleration; heading stays the same
        self.pad_time += dt
        target = next((v for start, v in reversed(self.speed_schedule) if start <= self.pad_time),
                      float(np.linalg.norm(self.pad_vel)))
        speed = float(np.linalg.norm(self.pad_vel))
        change = float(np.clip(target - speed, -self.pad_accel * dt, self.pad_accel * dt))
        self.pad_vel = (speed + change) * self.pad_heading
        self.pad_acc = change / dt * self.pad_heading  # what the vehicle broadcasts: +-pad_accel, or 0 at its target

    def _drawRoute(self, speed: float) -> list[tuple[float, float]]:
        # (start time, curvature 1/m, + = left) per segment, alternating straight and bend, drawn at reset so a seed
        # fixes the whole route. The episode starts at a random point: in a bend or on a straight, part-way through it.
        route, t = [], 0.0
        bend = bool(self.np_random.random() < 0.5)
        first = True
        while t < self.EPISODE_LEN_SEC:
            if bend:
                radius = self.np_random.uniform(max(ROAD_RADIUS[0], speed ** 2 / ROAD_MAX_LATERAL_ACC), ROAD_RADIUS[1])
                angle = np.radians(self.np_random.uniform(*ROAD_BEND_DEG))
                curvature = float(self.np_random.choice([-1.0, 1.0])) / radius
                duration = angle * radius / speed
            else:
                curvature, duration = 0.0, self.np_random.uniform(*ROAD_STRAIGHT_SEC)
            if first:
                duration *= self.np_random.uniform(0.0, 1.0)  # what is left of the segment the episode starts in
                first = False
            route.append((t, curvature))
            t += duration
            bend = not bend
        return route

    def _centripetal(self) -> np.ndarray:
        # What the vehicle broadcasts in a bend: v^2 / R towards the inside of the bend (0 on a straight)
        speed = float(np.linalg.norm(self.pad_vel))
        left = np.array([-self.pad_heading[1], self.pad_heading[0], 0.0])
        return speed ** 2 * self.road_curvature * left

    def _followRoute(self, dt: float) -> None:
        # Turn the heading at the current segment's curvature; the speed stays the same
        self.pad_time += dt
        self.road_curvature = next(k for start, k in reversed(self.route) if start <= self.pad_time)
        speed = float(np.linalg.norm(self.pad_vel))
        angle = np.arctan2(self.pad_heading[1], self.pad_heading[0]) + speed * self.road_curvature * dt
        self.pad_heading = np.array([np.cos(angle), np.sin(angle), 0.0])
        self.pad_vel = speed * self.pad_heading
        self.pad_acc = self._centripetal()

    def _knownPadVelocity(self) -> np.ndarray:
        # The vehicle's velocity as the drone knows it: from the datalink with the sensor model on, else exact
        return self.pad_vel if self.sensors is None else self.sensors.pad_vel

    def _relativeToAbsolute(self, action: np.ndarray) -> np.ndarray:
        # Same action format as the library's VEL action, read as a correction on top of the pad's velocity (what a
        # flight stack's guidance layer does with the target's velocity from the datalink). Output: the library's
        # format for the absolute velocity, so the rate limiter and the inner loop work exactly as before.
        a = np.asarray(action, dtype=float).reshape(4)
        norm = np.linalg.norm(a[0:3])
        correction = self.relative_action_scale * abs(a[3]) * (a[0:3] / norm if norm > 0 else np.zeros(3))
        velocity = self._knownPadVelocity() + correction
        speed = np.linalg.norm(velocity)
        if speed == 0:
            return np.zeros((1, 4))
        return np.hstack([velocity / speed, min(speed / self.SPEED_LIMIT, 1.0)]).reshape(1, 4)

    def _guardLanding(self, action: np.ndarray) -> np.ndarray:
        # Safety layer: the drone may only come down close to the pad when it is lined up above it, and only slowly.
        # Below a cone (height < GUARD_SLOPE x (horizontal offset - GUARD_RADIUS)) it may not descend at all; above
        # it, the descent is capped so the cone is reached no faster than in GUARD_TAU, and never faster than
        # GUARD_LAND_SPEED + GUARD_LAND_GAIN x height. Climbing and horizontal motion are never touched, so the guard
        # can only make a landing slower, never cause one. It uses what the drone knows: its position relative to the
        # pad (datalink / camera) and its own height.
        a = np.asarray(action, dtype=float).reshape(4)
        norm = np.linalg.norm(a[0:3])
        velocity = self.SPEED_LIMIT * abs(a[3]) * (a[0:3] / norm if norm > 0 else np.zeros(3))
        floor = self._guardFloor()
        self.guard_clipped = bool(velocity[2] < floor)
        if not self.guard_clipped:
            return action
        velocity[2] = floor
        speed = np.linalg.norm(velocity)
        if speed == 0:
            return np.zeros((1, 4))
        return np.hstack([velocity / speed, min(speed / self.SPEED_LIMIT, 1.0)]).reshape(1, 4)

    def _guardFloor(self) -> float:
        # The lowest vertical velocity the guard allows now (negative = that much descent; positive = must climb)
        floor = self._guardFloorAsDesigned()
        if floor < 0 and self.guard_descent_scale != 1.0:
            return floor * self.guard_descent_scale
        return floor

    def _guardFloorAsDesigned(self) -> float:
        if self.sensors is None:
            relative = self._getDroneStateVector(0)[0:3] - self.pad_pos
        else:
            relative = -self.estimator.estimate  # what the drone believes; the true position would be cheating
        offset, height = float(np.linalg.norm(relative[0:2])), float(relative[2])
        if self.landing_guard == 2:
            cone = GUARD2_SLOPE * max(0.0, offset - GUARD2_RADIUS)
            # v2: height above the point where the drone touches; below the cone it must climb back
            clearance = height - GUARD_CONTACT_HEIGHT
            if offset > GUARD2_RADIUS and clearance < cone:
                # Not lined up and too low: climb back to the dead zone; within the dead zone: only no descent (as v1).
                # Lined up (offset within GUARD_RADIUS) a slow descent is always allowed: the contact height varies
                # with tilt (2.5-4 cm), so a fixed one would hold a lined-up drone hovering millimetres above the pad.
                return min(GUARD_CLIMB, max(0.0, (cone - GUARD_DEADBAND - clearance) / GUARD_TAU))
            return -min(max((clearance - cone) / GUARD_TAU, GUARD_MIN_DESCENT),
                        GUARD_LAND_SPEED + GUARD_LAND_GAIN * clearance)
        cone = GUARD_SLOPE * max(0.0, offset - GUARD_RADIUS)
        return -max(0.0, min((height - cone) / GUARD_TAU, GUARD_LAND_SPEED + GUARD_LAND_GAIN * max(height, 0.0)))

    def _enforceGuard(self, action: np.ndarray) -> np.ndarray:
        # strict_guard: the guard's floor also holds for the command the rate limiter lets through. Without it, a policy
        # whose horizontal changes use the limiter's whole budget keeps descending faster than the guard allows
        # (experiments.md 2026-12-11). Raising the vertical command here may exceed the rate limit, but only towards
        # less descent.
        floor = self._guardFloor()
        if self.applied_cmd[2] >= floor:
            return action
        self.applied_cmd[2] = floor
        speed = np.linalg.norm(self.applied_cmd)
        if speed == 0:
            return np.zeros((1, 4))
        return np.hstack([self.applied_cmd / speed, speed / self.SPEED_LIMIT]).reshape(1, 4)

    def _limitActionRate(self, action: np.ndarray) -> np.ndarray:
        # Safety layer between policy and drone: the velocity command may change by at most action_rate_limit per
        # step (0.08 m/s per 33 ms = 2.4 m/s^2). Faster changes wind up the library's lagging inner loop (ramp test,
        # 2026-11-20). The library reads a VEL action as velocity = SPEED_LIMIT * |a[3]| * unit(a[0:3]).
        a = np.asarray(action, dtype=float).reshape(4)
        norm = np.linalg.norm(a[0:3])
        target = self.SPEED_LIMIT * abs(a[3]) * (a[0:3] / norm if norm > 0 else np.zeros(3))
        change = target - self.applied_cmd
        size = np.linalg.norm(change)
        if size > self.action_rate_limit:
            change *= self.action_rate_limit / size
        self.applied_cmd = self.applied_cmd + change
        # Back to the library's action format
        speed = np.linalg.norm(self.applied_cmd)
        if speed == 0:
            return np.zeros((1, 4))
        return np.hstack([self.applied_cmd / speed, speed / self.SPEED_LIMIT]).reshape(1, 4)

    def _observationSpace(self) -> spaces.Box:
        return spaces.Box(low=-np.inf, high=np.inf, shape=(1, self.obs_size), dtype=np.float32)

    def _computeObs(self) -> np.ndarray:
        state = self._getDroneStateVector(0)
        rel_pos, pad_vel, own_vel, pad_acc = self.pad_pos - state[0:3], self.pad_vel, state[10:13], self.pad_acc
        if self.sensors is not None:
            rel_pos, pad_vel, own_vel, pad_acc = self._sense(state, rel_pos, own_vel)
        rel_vel = pad_vel - own_vel
        rpy, ang_vel = state[7:10], state[13:16]
        parts = [rel_pos, rel_vel, rpy, ang_vel]
        if self.own_velocity_obs:
            # The drone's own velocity (ego-motion, what an IMU / optical flow gives), not a world position.
            # With it the policy can work out the pad's velocity: pad_vel = rel_vel + own_vel.
            # Appended last, so values 0-11 mean the same as in the 12-value observation.
            parts.append(own_vel)
        if self.action_rate_limit is not None:
            # With the limiter, what the drone does depends on the command applied last step, so the policy has to
            # see it (Markov property). Appended last, so the earlier values keep their meaning.
            # With relative actions it is shown in the same frame as the action (relative to the pad).
            relative = self.relative_action_scale is not None
            parts.append(self.applied_cmd - pad_vel if relative else self.applied_cmd)
        if self.pad_accel_obs:
            # The pad's acceleration can't be inferred from one snapshot; without it a braking vehicle is only noticed
            # once the relative velocity has already built up. Appended last, so the earlier values keep their meaning.
            parts.append(pad_acc)
        if self.marker_obs:
            # Without these the policy can't tell a fresh camera fix from one held for a second
            visible = self.sensors.marker_visible if self.sensors is not None else True
            age = self.sensors.time_since_detection if self.sensors is not None else 0.0
            parts.append(np.array([float(visible), min(age, 1.0)]))
        return np.hstack(parts).reshape(1, self.obs_size).astype(np.float32)

    def _sense(self, state: np.ndarray, rel_pos: np.ndarray, own_vel: np.ndarray) -> tuple:
        # Called once per control step (and once on reset) by the library, right after the physics
        rotation = np.array(p.getMatrixFromQuaternion(state[3:7])).reshape(3, 3)
        down_axis = -rotation[:, 2]  # the camera looks along the drone's body axis, so it tilts with the drone
        if not self.sensors_started:
            self.sensors.reset(self.sensor_rng, rel_pos, self.pad_vel, self.pad_acc, own_vel, down_axis)
            self.estimator.reset(self.sensors.rel_pos)
            self.sensors_started = True
        else:
            self.sensors.update(rel_pos, self.pad_vel, self.pad_acc, own_vel, down_axis)
            self.estimator.update(self.sensors.pad_vel - self.sensors.own_vel,
                                  self.sensors.rel_pos if self.sensors.fresh else None)
        rel_pos = self.estimator.estimate.copy() if self.estimate_obs else self.sensors.rel_pos
        return rel_pos, self.sensors.pad_vel, self.sensors.own_vel, self.sensors.pad_acc

    def _computeReward(self) -> float:
        # The library calls this first after each step, so the outcome is decided here
        # and reused by _computeTerminated, _computeTruncated and _computeInfo
        state = self._getDroneStateVector(0)
        rel_pos = self.pad_pos - state[0:3]
        rel_vel = self.pad_vel - state[10:13]
        dist = float(np.linalg.norm(rel_pos))

        self.outcome = self._classifyOutcome(state, rel_pos)
        terms = self._zeroRewardTerms()
        terms["progress"] = PROGRESS_WEIGHT * (self.prev_dist - dist)
        terms["time"] = TIME_PENALTY
        if self.outcome == "landed":
            terms["landing"] = self._landingReward(self.touchdown_offset, self.touchdown_speed)
        elif self.outcome == "bad_landing":
            terms["bad_landing"] = self.bad_landing_penalty
        elif self.outcome in ("crashed", "out_of_bounds"):
            terms["crash"] = CRASH_PENALTY

        self.prev_dist = dist
        self.prev_rel_vel = rel_vel
        self.reward_terms = terms
        return float(sum(terms.values()))

    def _landingReward(self, offset: float, speed: float) -> float:
        reward = LANDING_REWARD  # flat reward when both edges are left at LANDING_REWARD, exactly as before
        if self.landing_reward_edge != LANDING_REWARD:
            # Linear cone, not rings: every centimetre closer pays, also near the centre
            fraction = offset / self.touchdown_offset_limit  # 0 at the centre, < 1 for every landing that counts
            reward -= (LANDING_REWARD - self.landing_reward_edge) * fraction
        if self.landing_speed_reward_edge != LANDING_REWARD:
            # Linear from 0 m/s, not a bonus below some threshold: every bit softer pays, also far under the limit
            reward -= (LANDING_REWARD - self.landing_speed_reward_edge) * speed / self.touchdown_speed_limit
        return reward

    def _classifyOutcome(self, state: np.ndarray, rel_pos: np.ndarray) -> str:
        if p.getContactPoints(bodyA=int(self.DRONE_IDS[0]), bodyB=self.PAD_ID,
                              physicsClientId=self.CLIENT):
            # Contact resolution has already slowed the drone down by the end of this step,
            # so use the relative velocity from the previous control step as impact speed
            self.touchdown_speed = float(np.linalg.norm(self.prev_rel_vel))
            self.touchdown_offset = float(np.linalg.norm(rel_pos[0:2]))
            self.too_fast = self.touchdown_speed >= self.touchdown_speed_limit
            self.off_centre = self.touchdown_offset >= self.touchdown_offset_limit
            return "bad_landing" if self.too_fast or self.off_centre else "landed"
        if p.getContactPoints(bodyA=int(self.DRONE_IDS[0]), bodyB=self.PLANE_ID,
                              physicsClientId=self.CLIENT):
            return "crashed"
        if abs(state[7]) > MAX_TILT or abs(state[8]) > MAX_TILT:
            return "crashed"
        if np.linalg.norm(rel_pos[0:2]) > MAX_HORIZONTAL_DIST or -rel_pos[2] > MAX_HEIGHT:
            return "out_of_bounds"
        if self.step_counter / self.PYB_FREQ > self.EPISODE_LEN_SEC:
            return "timeout"
        return "flying"

    def _computeTerminated(self) -> bool:
        return self.outcome in ("landed", "bad_landing", "crashed", "out_of_bounds")

    def _computeTruncated(self) -> bool:
        return self.outcome == "timeout"

    def _computeInfo(self) -> dict:
        return {
            "outcome": self.outcome,
            "touchdown_speed": self.touchdown_speed,
            "touchdown_offset": self.touchdown_offset,
            "too_fast": self.too_fast,
            "off_centre": self.off_centre,
            "distance": self.prev_dist,
            **({"guard_clipped": self.guard_clipped} if self.landing_guard else {}),
            **(self._sensorInfo() if self.sensors is not None and self.sensors_started else {}),
            **{f"reward/{name}": value for name, value in self.reward_terms.items()},
        }

    def _sensorInfo(self) -> dict:
        # How good the drone's picture is: marker seen this step, and the estimate's horizontal error (m)
        true_rel_pos = self.pad_pos - self._getDroneStateVector(0)[0:3]
        return {"marker_visible": self.sensors.marker_visible,
                "estimate_error": float(np.linalg.norm((self.estimator.estimate - true_rel_pos)[0:2]))}

    @staticmethod
    def _zeroRewardTerms() -> dict[str, float]:
        return {"progress": 0.0, "time": 0.0, "landing": 0.0, "bad_landing": 0.0, "crash": 0.0}
