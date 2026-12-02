import numpy as np
import pybullet as p

from envs.landing_aviary import PAD_HEIGHT, PAD_SIZE, LandingAviary

# Demo-only scenery for videos: an RC pickup with the pad as its cargo bed, a park road, grass, trees and a sky.
# Everything is visual-only (no collision shapes), so the physics and the episode are exactly those of the evaluation.
# Scale follows the simulation: the pad is 0.5 m and the drone a 9 cm Crazyflie, so the truck is RC size (~1.25 m).

ROAD_HALF = 1.3  # m; a park road, the truck in the middle of its right half

GRASS = [0.37, 0.53, 0.26, 1]
ASPHALT = [0.27, 0.27, 0.29, 1]
LINE = [0.93, 0.93, 0.88, 1]
BODY = [0.72, 0.13, 0.12, 1]
DARK = [0.08, 0.08, 0.09, 1]
GLASS = [0.45, 0.58, 0.68, 1]
PAD = [0.2, 0.2, 0.22, 1]
MARKING = [0.98, 0.8, 0.1, 1]
TRUNK = [0.36, 0.25, 0.16, 1]
GREENS = [[0.15, 0.36, 0.16, 1], [0.21, 0.43, 0.19, 1], [0.12, 0.3, 0.17, 1], [0.26, 0.46, 0.2, 1]]
SKY_TOP, SKY_HORIZON = np.array([92, 141, 204]), np.array([196, 218, 236])

ROAD_BEHIND, ROAD_AHEAD = 60.0, 200.0  # m of scenery before the truck's start and after it (30 km/h x 15 s = 125 m)


def _visual(client: int, shape: int, colour: list[float], **kwargs) -> int:
    return p.createVisualShape(shape, rgbaColor=colour, physicsClientId=client, **kwargs)


def _body(client: int, visual: int, position=None, orientation=(0, 0, 0, 1), batch=None):
    # No collision shape (index -1): nothing, including the drone, can touch it
    kwargs = {"batchPositions": batch} if batch is not None else {"basePosition": position}
    return p.createMultiBody(baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=visual,
                             baseOrientation=orientation, physicsClientId=client, **kwargs)


def _yaw_quat(yaw: float) -> list[float]:
    return list(p.getQuaternionFromEuler([0, 0, yaw]))


class Truck:
    # RC pickup built from boxes and cylinders around the pad (the pad is the cargo bed). Its frame: x forward, y left,
    # z up, origin under the pad's centre on the ground. Each part is its own body, placed every frame from the pad's
    # position and the driving direction.

    def __init__(self, client: int):
        self.client = client
        self.heading = 0.0
        bed = PAD_SIZE / 2  # 0.25
        parts = [
            # kind, half extents (box) or (radius, half width) (wheel), colour, offset (forward, left, up)
            ("box", [0.6, 0.27, 0.02], DARK, [0.3, 0, 0.02]),  # chassis, below the pad's top
            ("box", [bed + 0.03, 0.03, 0.05], BODY, [0.0, bed + 0.03, 0.05]),  # bed side walls
            ("box", [bed + 0.03, 0.03, 0.05], BODY, [0.0, -bed - 0.03, 0.05]),
            ("box", [0.03, bed + 0.06, 0.05], BODY, [-bed - 0.03, 0, 0.05]),  # tailgate
            ("box", [0.17, bed + 0.06, 0.13], BODY, [bed + 0.2, 0, 0.13]),  # cab
            ("box", [0.12, bed + 0.04, 0.06], GLASS, [bed + 0.19, 0, 0.31]),  # cab windows
            ("box", [0.135, bed + 0.05, 0.012], BODY, [bed + 0.19, 0, 0.38]),  # cab roof
            ("box", [0.15, bed + 0.06, 0.08], BODY, [bed + 0.52, 0, 0.08]),  # bonnet
            ("box", [0.02, bed + 0.07, 0.03], DARK, [bed + 0.68, 0, 0.05]),  # bumpers
            ("box", [0.02, bed + 0.07, 0.03], DARK, [-bed - 0.07, 0, 0.04]),
            ("box", [0.01, 0.05, 0.02], [1.0, 0.95, 0.7, 1], [bed + 0.67, 0.2, 0.12]),  # headlights
            ("box", [0.01, 0.05, 0.02], [1.0, 0.95, 0.7, 1], [bed + 0.67, -0.2, 0.12]),
            ("box", [0.01, 0.04, 0.02], [0.8, 0.05, 0.05, 1], [-bed - 0.065, 0.22, 0.08]),  # tail lights
            ("box", [0.01, 0.04, 0.02], [0.8, 0.05, 0.05, 1], [-bed - 0.065, -0.22, 0.08]),
            # The pad as the truck's bed. The physics pad never rotates (it stays aligned with the world axes), so its
            # own look is hidden and this copy turns with the truck. Same size and height; landings are within 10 cm
            # of the centre, so the drone always touches down inside both.
            ("box", [PAD_SIZE / 2, PAD_SIZE / 2, PAD_HEIGHT / 2], PAD, [0.0, 0.0, PAD_HEIGHT / 2]),
            # Landing marking on the pad: an "H", a few mm above the pad's top
            ("box", [0.15, 0.025, 0.002], MARKING, [0.0, 0.11, PAD_HEIGHT + 0.002]),
            ("box", [0.15, 0.025, 0.002], MARKING, [0.0, -0.11, PAD_HEIGHT + 0.002]),
            ("box", [0.025, 0.11, 0.002], MARKING, [0.0, 0.0, PAD_HEIGHT + 0.002]),
        ]
        for forward in (-0.1, bed + 0.48):  # rear and front axle
            for side in (bed + 0.1, -bed - 0.1):
                parts.append(("wheel", [0.08, 0.035], DARK, [forward, side, 0.08]))
        self.parts = []
        for kind, size, colour, offset in parts:
            if kind == "box":
                visual = _visual(client, p.GEOM_BOX, colour, halfExtents=size)
            else:
                visual = _visual(client, p.GEOM_CYLINDER, colour, radius=size[0], length=2 * size[1])
            self.parts.append((_body(client, visual, [0, 0, -50]), np.array(offset), kind))

    def place(self, pad_top: np.ndarray, heading: float) -> None:
        forward = np.array([np.cos(heading), np.sin(heading), 0])
        left = np.array([-np.sin(heading), np.cos(heading), 0])
        base = np.array([pad_top[0], pad_top[1], 0.0])
        body_quat = _yaw_quat(heading)
        wheel_quat = list(p.getQuaternionFromEuler([np.pi / 2, 0, heading]))  # cylinder axis sideways
        for body, (fwd, side, up), kind in self.parts:
            position = base + fwd * forward + side * left + np.array([0, 0, up])
            p.resetBasePositionAndOrientation(body, position.tolist(), wheel_quat if kind == "wheel" else body_quat,
                                              physicsClientId=self.client)


def heading_of(env: LandingAviary, truck: Truck) -> float:
    # Driving direction now; a standing vehicle keeps the heading it had
    if np.linalg.norm(env.pad_vel[0:2]) > 1e-6:
        truck.heading = float(np.arctan2(env.pad_vel[1], env.pad_vel[0]))
    return truck.heading


def add_scenery(env: LandingAviary, seed: int) -> Truck:
    # Call right after a full reset (the reset removes everything again). Stages B-D drive straight, so the road is
    # the line through the start point along the heading.
    client = env.CLIENT
    # The library's checkered floor is hidden (it stays solid); grass and sky take its place
    p.changeVisualShape(env.PLANE_ID, -1, rgbaColor=[1, 1, 1, 0], physicsClientId=client)
    p.changeVisualShape(env.PAD_ID, -1, rgbaColor=[1, 1, 1, 0], physicsClientId=client)  # drawn by the truck
    truck = Truck(client)
    truck.heading = float(np.arctan2(env.pad_vel[1], env.pad_vel[0])) if np.linalg.norm(env.pad_vel) > 0 else 0.0
    heading = truck.heading
    forward = np.array([np.cos(heading), np.sin(heading), 0])
    left = np.array([-np.sin(heading), np.cos(heading), 0])
    start = np.array([env.pad_pos[0], env.pad_pos[1], 0.0])
    quat = _yaw_quat(heading)
    length = ROAD_BEHIND + ROAD_AHEAD
    centre = start + left * ROAD_HALF / 2  # road centre line; the truck drives in the middle of the right half
    middle = centre + forward * (ROAD_AHEAD - ROAD_BEHIND) / 2

    def flat(half_length, half_width, colour, where, top):
        _body(client, _visual(client, p.GEOM_BOX, colour, halfExtents=[half_length, half_width, 0.001]),
              (where + [0, 0, top - 0.001]).tolist(), quat)

    flat(length / 2 + 300, 400, GRASS, middle, 0.001)
    flat(length / 2, ROAD_HALF, ASPHALT, middle, 0.002)
    for side in (1, -1):
        flat(length / 2, 0.03, LINE, middle + side * left * (ROAD_HALF - 0.08), 0.003)
    dash = _visual(client, p.GEOM_BOX, LINE, halfExtents=[0.3, 0.025, 0.001])
    dashes = [(centre + forward * s + [0, 0, 0.002]).tolist() for s in np.arange(-ROAD_BEHIND, ROAD_AHEAD, 1.8)]
    _body(client, dash, orientation=quat, batch=dashes)

    # Trees and bushes on both sides, placed from the episode's seed so a video is the same every time
    rng = np.random.default_rng(seed)
    trunk = _visual(client, p.GEOM_CYLINDER, TRUNK, radius=0.14, length=2.4)
    crowns = [_visual(client, p.GEOM_SPHERE, colour, radius=r) for colour in GREENS for r in (1.2, 1.6, 2.0)]
    bushes = [_visual(client, p.GEOM_SPHERE, colour, radius=r) for colour in GREENS for r in (0.25, 0.4)]
    trunks, spots = [], {}
    for s in np.arange(-ROAD_BEHIND, ROAD_AHEAD, 3.0):
        for side in (1, -1):
            if rng.random() < 0.5:  # a bush close to the road
                spot = centre + forward * (s + rng.uniform(-1, 1)) + side * left * rng.uniform(ROAD_HALF + 0.6, 2.5)
                spots.setdefault(bushes[rng.integers(len(bushes))], []).append((spot + [0, 0, 0.15]).tolist())
            for row in range(3):  # a near row of trees and two further back
                if rng.random() < 0.55:
                    continue
                spot = centre + forward * (s + rng.uniform(-1.2, 1.2)) + side * left * (3 + row * 6 + rng.uniform(0, 4))
                trunks.append((spot + [0, 0, 1.2]).tolist())
                crown = crowns[rng.integers(len(crowns))]
                spots.setdefault(crown, []).append((spot + [0, 0, 2.9 + rng.uniform(-0.2, 0.5)]).tolist())
    _body(client, trunk, batch=trunks)
    for visual, where in spots.items():
        _body(client, visual, batch=where)
    truck.place(env.pad_pos, heading)
    return truck


def chase_view(env: LandingAviary, heading: float) -> list[float]:
    # Behind and to the side of the truck, looking at the point between drone and pad; backs off as they separate
    drone = env._getDroneStateVector(0)[0:3]
    target = (drone + env.pad_pos) / 2
    distance = 1.6 + 1.3 * np.linalg.norm(drone - env.pad_pos)
    angle = heading + np.pi + np.radians(32)
    eye = target + np.array([np.cos(angle) * distance, np.sin(angle) * distance, 0.45 * distance])
    return p.computeViewMatrix(eye.tolist(), target.tolist(), [0, 0, 1], physicsClientId=env.CLIENT)


def wide_view(env: LandingAviary, heading: float) -> list[float]:
    # Roadside view from ahead and to the side: the whole truck on the road with the drone above it
    drone = env._getDroneStateVector(0)[0:3]
    target = (drone + env.pad_pos) / 2 + np.array([np.cos(heading), np.sin(heading), 0]) * 0.3
    angle = heading + np.radians(125)
    eye = target + np.array([np.cos(angle) * 5.5, np.sin(angle) * 5.5, 1.6])
    return p.computeViewMatrix(eye.tolist(), target.tolist(), [0, 0, 1], physicsClientId=env.CLIENT)


def paint_sky(rgb: np.ndarray, segmentation: np.ndarray) -> np.ndarray:
    # Pixels where no object was hit (segmentation -1) get a vertical gradient instead of the renderer's white
    height = rgb.shape[0]
    blend = np.linspace(0, 1, height)[:, None] ** 0.7
    sky = (SKY_TOP * (1 - blend) + SKY_HORIZON * blend).astype(np.uint8)
    out = rgb.copy()
    mask = segmentation < 0
    out[mask] = np.broadcast_to(sky[:, None, :], rgb.shape)[mask]
    return out
