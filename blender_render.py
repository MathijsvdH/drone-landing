# Renders a logged episode (log_poses.py JSON) in Blender, for the demo video. Runs inside Blender:
#   ~/tools/blender-5.3.0-linux-x64/blender -b --python blender_render.py -- --poses <file.json> --frames-dir <dir>
# then `uv run blender_video.py --poses <file.json> --frames-dir <dir> --label ... --out <mp4>` encodes the PNGs.
# The scene is rebuilt from scratch every time, at the simulation's true scale: 0.5 m pad, 9 cm Crazyflie, so the
# truck is an RC pickup (~1.25 m) with the pad as its bed, as in scenery.py. Only poses come from the simulation;
# everything else is decoration.
import argparse
import json
import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Quaternion, Vector

ROAD_HALF = 1.3
ROAD_BEHIND, ROAD_AHEAD = 40.0, 160.0


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--frames-dir", type=Path, required=True)
    parser.add_argument("--camera", choices=["chase", "wide"], default="chase")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument("--first", type=int, default=None, help="first frame to render (default: all)")
    parser.add_argument("--last", type=int, default=None)
    parser.add_argument("--check", type=int, default=None, metavar="FRAME",
                        help="build the scene, print where truck, road and drone are at this frame, don't render")
    return parser.parse_args(argv)


def material(name: str, colour, roughness=0.5, metallic=0.0, emission=0.0):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*colour, 1)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if emission:
        bsdf.inputs["Emission Color"].default_value = (*colour, 1)
        bsdf.inputs["Emission Strength"].default_value = emission
    return mat


def box(name, size, location, mat, parent=None, bevel=0.0):
    bpy.ops.mesh.primitive_cube_add(size=1, location=location)
    obj = bpy.context.active_object
    obj.name = name
    obj.scale = size  # full sizes (x, y, z)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)  # keep the position as the origin
    if bevel:
        mod = obj.modifiers.new("bevel", "BEVEL")
        mod.width, mod.segments = bevel, 3
        bpy.ops.object.shade_smooth()
    obj.data.materials.append(mat)
    if parent:
        obj.parent = parent
    return obj


def cylinder(name, radius, depth, location, rotation, mat, parent=None, vertices=32):
    bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=depth, location=location, rotation=rotation,
                                        vertices=vertices)
    obj = bpy.context.active_object
    obj.name = name
    obj.data.materials.append(mat)
    if parent:
        obj.parent = parent
    return obj


def empty(name):
    obj = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(obj)
    obj.rotation_mode = "QUATERNION"
    return obj


def build_truck(m, pad_size, pad_height):
    # Frame: x forward, y left, origin under the pad's centre on the ground (same layout as scenery.Truck)
    root = empty("truck")
    bed = pad_size / 2
    box("chassis", (1.2, 0.54, 0.04), (0.3, 0, 0.02), m["dark"], root)
    box("pad", (pad_size, pad_size, pad_height), (0, 0, pad_height / 2), m["pad"], root, bevel=0.004)
    for y in (0.11, -0.11):
        box("H_leg", (0.3, 0.05, 0.004), (0, y, pad_height + 0.002), m["marking"], root)
    box("H_bar", (0.05, 0.17, 0.004), (0, 0, pad_height + 0.002), m["marking"], root)  # between the legs, no overlap
    for side in (1, -1):
        box("bed_wall", (2 * bed + 0.06, 0.06, 0.1), (0, side * (bed + 0.03), 0.05), m["paint"], root, bevel=0.01)
    box("tailgate", (0.06, 2 * bed + 0.12, 0.1), (-bed - 0.03, 0, 0.05), m["paint"], root, bevel=0.01)
    box("cab", (0.34, 2 * bed + 0.12, 0.26), (bed + 0.2, 0, 0.13), m["paint"], root, bevel=0.025)
    box("windows", (0.24, 2 * bed + 0.08, 0.12), (bed + 0.19, 0, 0.31), m["glass"], root, bevel=0.015)
    box("roof", (0.27, 2 * bed + 0.1, 0.024), (bed + 0.19, 0, 0.38), m["paint"], root, bevel=0.01)
    box("bonnet", (0.3, 2 * bed + 0.12, 0.16), (bed + 0.52, 0, 0.08), m["paint"], root, bevel=0.03)
    box("bumper_front", (0.04, 2 * bed + 0.14, 0.06), (bed + 0.68, 0, 0.05), m["dark"], root, bevel=0.01)
    box("bumper_rear", (0.04, 2 * bed + 0.14, 0.06), (-bed - 0.07, 0, 0.04), m["dark"], root, bevel=0.01)
    for side in (1, -1):
        box("headlight", (0.02, 0.1, 0.04), (bed + 0.67, side * 0.2, 0.12), m["headlight"], root)
        box("taillight", (0.02, 0.08, 0.04), (-bed - 0.065, side * 0.22, 0.08), m["taillight"], root)
    wheels = []
    for forward in (-0.1, bed + 0.48):
        for side in (bed + 0.1, -bed - 0.1):
            tyre = cylinder("tyre", 0.08, 0.07, (forward, side, 0.08), (math.pi / 2, 0, 0), m["tyre"], root)
            hub = cylinder("hub", 0.045, 0.072, (forward, side, 0.08), (math.pi / 2, 0, 0), m["hub"], root)
            wheels += [tyre, hub]
    return root, wheels


def build_drone(m):
    # Crazyflie 2.x at true size: ~9 cm motor to motor (diagonal), 4.6 cm propellers; x forward
    root = empty("drone")
    box("body", (0.032, 0.032, 0.008), (0, 0, 0.004), m["pcb"], root, bevel=0.002)
    box("battery", (0.022, 0.016, 0.007), (0, 0, 0.0115), m["dark"], root)
    arm = 0.0397 / math.sqrt(2) * math.sqrt(2)  # library: arm length 0.0397 m from the centre to each motor
    props = []
    for i, angle in enumerate((45, 135, 225, 315)):
        a = math.radians(angle)
        x, y = arm * math.cos(a), arm * math.sin(a)
        box("arm", (arm, 0.006, 0.004), (x / 2, y / 2, 0.004), m["dark"], root).rotation_euler = (0, 0, a)
        cylinder("motor", 0.0045, 0.012, (x, y, 0.008), (0, 0, 0), m["dark"], root, vertices=16)
        # Spinning propeller drawn as a faint disc (what a camera sees at ~15,000 rpm)
        props.append(cylinder("prop", 0.0231, 0.001, (x, y, 0.0145), (0, 0, 0), m["prop"], root, vertices=32))
    return root, props


def build_world(m, start, heading, seed):
    forward = Vector((math.cos(heading), math.sin(heading), 0))
    left = Vector((-math.sin(heading), math.cos(heading), 0))
    centre = Vector((start[0], start[1], 0)) + left * ROAD_HALF / 2
    length = ROAD_BEHIND + ROAD_AHEAD
    middle = centre + forward * (ROAD_AHEAD - ROAD_BEHIND) / 2
    yaw = (0, 0, heading)
    box("grass", (length + 600, 800, 0.02), middle - Vector((0, 0, 0.01)), m["grass"]).rotation_euler = yaw
    box("road", (length, 2 * ROAD_HALF, 0.02), middle + Vector((0, 0, -0.008)), m["asphalt"]).rotation_euler = yaw
    for side in (1, -1):
        edge = box("edge", (length, 0.06, 0.02), middle + side * left * (ROAD_HALF - 0.08) + Vector((0, 0, -0.007)),
                   m["line"])
        edge.rotation_euler = yaw
    dash_mesh = None
    s = -ROAD_BEHIND
    while s < ROAD_AHEAD:
        location = centre + forward * s + Vector((0, 0, -0.007))
        if dash_mesh is None:
            dash = box("dash", (0.6, 0.05, 0.02), location, m["line"])
            dash_mesh = dash.data
        else:
            dash = bpy.data.objects.new("dash", dash_mesh)  # linked copies: cheap to render
            bpy.context.scene.collection.objects.link(dash)
            dash.location = location
        dash.rotation_euler = yaw
        s += 1.8

    rng = random.Random(seed)
    bpy.ops.mesh.primitive_cylinder_add(radius=0.14, depth=2.4, vertices=10)
    trunk_mesh = bpy.context.active_object.data
    trunk_mesh.materials.append(m["trunk"])
    bpy.data.objects.remove(bpy.context.active_object)
    crown_meshes = []
    for i, green in enumerate(m["greens"]):
        bpy.ops.mesh.primitive_ico_sphere_add(radius=1.0, subdivisions=2)
        mesh = bpy.context.active_object.data
        mesh.materials.append(green)
        bpy.data.objects.remove(bpy.context.active_object)
        crown_meshes.append(mesh)

    def place(mesh, location, scale):
        obj = bpy.data.objects.new("tree", mesh)
        bpy.context.scene.collection.objects.link(obj)
        obj.location, obj.scale = location, scale
        obj.rotation_euler = (rng.uniform(-0.2, 0.2), rng.uniform(-0.2, 0.2), rng.uniform(0, math.pi))

    s = -ROAD_BEHIND
    while s < ROAD_AHEAD:
        for side in (1, -1):
            if rng.random() < 0.5:  # bush near the road
                spot = centre + forward * (s + rng.uniform(-1, 1)) + side * left * rng.uniform(ROAD_HALF + 0.6, 2.5)
                r = rng.uniform(0.25, 0.45)
                place(rng.choice(crown_meshes), spot + Vector((0, 0, r * 0.4)), (r, r, r * 0.8))
            for row in range(3):
                if rng.random() < 0.55:
                    continue
                spot = centre + forward * (s + rng.uniform(-1.2, 1.2)) + side * left * (3 + row * 6 + rng.uniform(0, 4))
                place(trunk_mesh, spot + Vector((0, 0, 1.2)), (1, 1, 1))
                r = rng.uniform(1.2, 2.0)
                place(rng.choice(crown_meshes), spot + Vector((0, 0, 2.9 + rng.uniform(-0.2, 0.5))), (r, r, r * 0.85))
        s += 3.0


def setup_lighting():
    scene = bpy.context.scene
    world = scene.world or bpy.data.worlds.new("world")
    scene.world = world
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    background = nodes.get("Background")
    try:  # physical sky if this Blender has it, else a plain blue
        sky = nodes.new("ShaderNodeTexSky")
        links.new(sky.outputs["Color"], background.inputs["Color"])
        background.inputs["Strength"].default_value = 0.35
    except Exception:
        background.inputs["Color"].default_value = (0.45, 0.62, 0.85, 1)
        background.inputs["Strength"].default_value = 0.9
    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(50), math.radians(10), math.radians(30)))
    sun = bpy.context.active_object
    sun.data.energy = 3.5
    sun.data.angle = math.radians(3)  # slightly soft shadows


def keyframe_animation(data, truck, wheels, drone, props, camera, mode):
    frames = data["frames"]
    fps = data["fps"]
    previous_heading = frames[0]["pad_heading"]
    wheel_angle = 0.0
    for i, f in enumerate(frames):
        heading = f["pad_heading"] if f["pad_speed"] > 1e-6 else previous_heading
        previous_heading = heading
        truck.location = (f["pad_pos"][0], f["pad_pos"][1], 0)
        truck.rotation_quaternion = Euler((0, 0, heading)).to_quaternion()
        truck.keyframe_insert("location", frame=i)
        truck.keyframe_insert("rotation_quaternion", frame=i)
        wheel_angle += f["pad_speed"] / fps / 0.08  # rolling wheels (radius 8 cm)
        for wheel in wheels:
            wheel.rotation_euler = (math.pi / 2, wheel_angle, 0)
            wheel.keyframe_insert("rotation_euler", frame=i)
        drone.location = f["drone_pos"]
        drone.rotation_quaternion = Quaternion(f["drone_quat"])
        drone.keyframe_insert("location", frame=i)
        drone.keyframe_insert("rotation_quaternion", frame=i)

        # Camera, as in scenery.py: chase = behind and beside the truck looking between drone and pad
        drone_pos, pad_pos = Vector(f["drone_pos"]), Vector(f["pad_pos"])
        target = (drone_pos + pad_pos) / 2
        if mode == "chase":
            distance = 1.6 + 1.3 * (drone_pos - pad_pos).length
            angle = heading + math.pi + math.radians(32)
            eye = target + Vector((math.cos(angle) * distance, math.sin(angle) * distance, 0.45 * distance))
        else:
            target += Vector((math.cos(heading), math.sin(heading), 0)) * 0.3
            angle = heading + math.radians(125)
            eye = target + Vector((math.cos(angle) * 5.5, math.sin(angle) * 5.5, 1.6))
        camera.location = eye
        camera.rotation_quaternion = (target - eye).to_track_quat("-Z", "Y")
        camera.keyframe_insert("location", frame=i)
        camera.keyframe_insert("rotation_quaternion", frame=i)
    # Poses are sampled at 30 Hz; linear in between, so nothing overshoots
    for obj in (truck, drone, camera, *wheels):
        if obj.animation_data and obj.animation_data.action:
            for fcurve in getattr(obj.animation_data.action, "fcurves", []):
                for point in fcurve.keyframe_points:
                    point.interpolation = "LINEAR"
    return len(frames)


def use_gpu() -> str:
    # Cycles on the GPU when one is visible (OptiX first, then CUDA), else the CPU
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
        except (TypeError, ValueError):
            continue
        devices = [d for d in prefs.devices if d.type == kind]
        if devices:
            for device in prefs.devices:
                device.use = device.type == kind
            bpy.context.scene.cycles.device = "GPU"
            return kind
    bpy.context.scene.cycles.device = "CPU"
    return "CPU"


def main() -> None:
    args = parse_args()
    data = json.loads(args.poses.read_text())
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    m = {
        "grass": material("grass", (0.16, 0.32, 0.09), 0.9),
        "asphalt": material("asphalt", (0.05, 0.05, 0.055), 0.85),
        "line": material("line", (0.85, 0.85, 0.8), 0.6),
        "paint": material("paint", (0.55, 0.03, 0.025), 0.25, 0.1),
        "dark": material("dark", (0.02, 0.02, 0.022), 0.6),
        "glass": material("glass", (0.05, 0.08, 0.1), 0.05, 0.3),
        "pad": material("pad", (0.03, 0.03, 0.035), 0.7),
        "marking": material("marking", (0.95, 0.6, 0.02), 0.5),
        "tyre": material("tyre", (0.015, 0.015, 0.015), 0.8),
        "hub": material("hub", (0.6, 0.6, 0.62), 0.3, 0.8),
        "headlight": material("headlight", (1.0, 0.95, 0.8), 0.2, emission=2.0),
        "taillight": material("taillight", (0.8, 0.02, 0.02), 0.3, emission=1.0),
        "trunk": material("trunk", (0.12, 0.07, 0.035), 0.9),
        "pcb": material("pcb", (0.02, 0.05, 0.02), 0.5),
        "prop": material("prop", (0.7, 0.7, 0.72), 0.4),
        "greens": [material(f"green{i}", c, 0.8) for i, c in
                   enumerate([(0.03, 0.12, 0.03), (0.05, 0.17, 0.04), (0.02, 0.09, 0.03), (0.07, 0.2, 0.05)])],
    }
    first = data["frames"][0]
    truck, wheels = build_truck(m, data["pad_size"], data["pad_height"])
    drone, props = build_drone(m)
    build_world(m, first["pad_pos"], first["pad_heading"], data["seed"])
    setup_lighting()
    camera_data = bpy.data.cameras.new("camera")
    camera_data.lens = 30 if args.camera == "chase" else 45
    camera_data.clip_start, camera_data.clip_end = 0.02, 500
    camera = bpy.data.objects.new("camera", camera_data)
    scene.collection.objects.link(camera)
    camera.rotation_mode = "QUATERNION"
    scene.camera = camera
    n = keyframe_animation(data, truck, wheels, drone, props, camera, args.camera)

    scene.render.engine = "CYCLES"
    print("render device:", use_gpu())
    try:  # a bit more contrast than the default view transform, which looked washed out
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Medium High Contrast"
    except TypeError:
        pass
    scene.view_settings.exposure = -0.5  # sunlit asphalt was close to white
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    scene.render.resolution_x, scene.render.resolution_y = args.width, args.height
    scene.render.fps = data["fps"]
    scene.render.image_settings.file_format = "PNG"
    scene.frame_start = args.first if args.first is not None else 0
    scene.frame_end = args.last if args.last is not None else n - 1
    if args.check is not None:
        scene.frame_set(args.check)
        for name in ("road", "truck", "drone", "camera"):
            obj = bpy.data.objects[name]
            print("CHECK", name, [round(v, 2) for v in obj.matrix_world.translation],
                  [round(v, 3) for v in obj.matrix_world.to_euler()])
        frame = data["frames"][args.check]
        print("CHECK json pad", frame["pad_pos"], "heading", frame["pad_heading"], "drone", frame["drone_pos"])
        return
    args.frames_dir.mkdir(parents=True, exist_ok=True)
    scene.render.filepath = str(args.frames_dir.resolve()) + "/frame_"
    bpy.ops.render.render(animation=True)


if __name__ == "__main__":
    main()
