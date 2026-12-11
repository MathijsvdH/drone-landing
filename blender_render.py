# Renders a logged episode (log_poses.py JSON) in Blender, for the demo video. Runs inside Blender:
#   ~/tools/blender-5.3.0-linux-x64/blender -b --python blender_render.py -- --poses <file.json> --frames-dir <dir>
# then `uv run blender_video.py --poses <file.json> --frames-dir <dir> --label ... --out <mp4>` encodes the PNGs.
# The scene is rebuilt from scratch every time, at the simulation's true scale: 0.5 m pad, 9 cm Crazyflie, so the
# truck is an RC-scale military cargo truck (~1.3 m) with the pad as its bed, on a dirt track in a forest. Only poses come from the simulation;
# everything else is decoration.
import argparse
import json
import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Quaternion, Vector

ROAD_HALF = 0.8  # dirt track for the RC truck (~0.7 m wide)
# The visible ground lies this far below the physics floor (z = 0, where the pad lies), so the truck's bed is
# above its wheels. Only the look changes; a drone that crashed beside the pad would stop 16 cm above the track.
GROUND = -0.16
ROAD_BEHIND, ROAD_AHEAD = 40.0, 160.0


def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--poses", type=Path, required=True)
    parser.add_argument("--frames-dir", type=Path, required=True)
    parser.add_argument("--camera", choices=["chase", "wide", "cut", "high", "highcut"], default="chase",
                        help="cut: the wide shot first, the chase cam once the drone is within 0.5 m above the pad; "
                             "high: behind and well above the truck, so a bend in the road ahead is visible (stage road); "
                             "highcut: the high shot first, then the chase cam for the landing")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--samples", type=int, default=16, help="per pixel; the denoiser cleans up the rest")
    parser.add_argument("--no-persistent", action="store_true",
                        help="rebuild the scene for every frame (only to compare render times)")
    parser.add_argument("--first", type=int, default=None, help="first frame to render (default: all)")
    parser.add_argument("--last", type=int, default=None)
    parser.add_argument("--no-haze", action="store_true", help="no haze between the trees")
    parser.add_argument("--engine", choices=["cycles", "eevee"], default="cycles",
                        help="eevee: Blender's real-time renderer. In WSL it gets no GPU for OpenGL and was ~7x slower than "
                             "Cycles (2026-12-02); only worth trying in Blender on Windows")
    parser.add_argument("--kenney", type=Path, default=KENNEY,
                        help="Kenney Nature Kit GLTF folder for trees and plants (falls back to simple shapes)")
    parser.add_argument("--truck-preview", action="store_true",
                        help="only render the truck from four sides into --frames-dir (seconds; for its shape)")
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


def textured(name: str, colour_a, colour_b, scale=8.0, roughness=0.8, bump=0.0, wave=False):
    # Two colours mixed by procedural noise (dirt, moss, worn paint); optional bump, or tyre tread (wave)
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = roughness
    coords = nodes.new("ShaderNodeTexCoord")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = 8.0
    links.new(coords.outputs["Object"], noise.inputs["Vector"])
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].color = (*colour_a, 1)
    ramp.color_ramp.elements[1].color = (*colour_b, 1)
    links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    if bump or wave:
        bump_node = nodes.new("ShaderNodeBump")
        bump_node.inputs["Strength"].default_value = bump or 0.6
        if wave:
            tread = nodes.new("ShaderNodeTexWave")
            tread.wave_type = "RINGS"
            tread.inputs["Scale"].default_value = 30.0
            links.new(coords.outputs["Object"], tread.inputs["Vector"])
            links.new(tread.outputs["Fac"], bump_node.inputs["Height"])
        else:
            links.new(noise.outputs["Fac"], bump_node.inputs["Height"])
        links.new(bump_node.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


TRACK_FADE = 0.45  # m beyond ROAD_HALF over which the track fades into the forest floor


def track_material(uv: bool = False):
    # The whole track in one material: across the track (the object's local y, in metres) a colour ramp gives the
    # grass strip in the middle, dirt, the two wheel ruts and an edge fading into the forest floor. Noise shifts the
    # borders, so they are soft and wavy instead of straight stripes, and varies the brightness along the track.
    mat = bpy.data.materials.new("track")
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Roughness"].default_value = 0.93
    coords = nodes.new("ShaderNodeTexCoord")
    # Straight track: a box, across = its local y. Curved track (stage road): a strip whose UV is (along, across) in
    # metres, so the same ramp works along a bend.
    source = coords.outputs["UV" if uv else "Object"]
    xyz = nodes.new("ShaderNodeSeparateXYZ")
    links.new(source, xyz.inputs["Vector"])
    wobble = nodes.new("ShaderNodeTexNoise")
    wobble.inputs["Scale"].default_value = 1.2
    wobble.inputs["Detail"].default_value = 4.0
    links.new(source, wobble.inputs["Vector"])

    def math_node(op, a, b=None, value=None):
        node = nodes.new("ShaderNodeMath")
        node.operation = op
        links.new(a, node.inputs[0])
        if b is not None:
            links.new(b, node.inputs[1])
        elif value is not None:
            node.inputs[1].default_value = value
        return node.outputs[0]

    shift = math_node("MULTIPLY", math_node("SUBTRACT", wobble.outputs["Fac"], value=0.5), value=0.16)
    across = math_node("ABSOLUTE", math_node("ADD", xyz.outputs["Y"], shift))
    width = ROAD_HALF + TRACK_FADE
    ramp = nodes.new("ShaderNodeValToRGB")
    links.new(math_node("DIVIDE", across, value=width), ramp.inputs["Fac"])
    grass, dirt, light_dirt = (0.08, 0.1, 0.035), (0.17, 0.115, 0.06), (0.21, 0.15, 0.08)
    rut, floor = (0.075, 0.05, 0.028), (0.08, 0.095, 0.027)
    stops = [(0.0, grass), (0.08, grass), (0.15, light_dirt), (0.26, dirt), (0.3, rut), (0.4, rut), (0.46, dirt),
             (0.7, light_dirt), (ROAD_HALF + 0.1, floor), (width, floor)]
    elements = ramp.color_ramp.elements
    elements[0].position, elements[0].color = 0.0, (*grass, 1)
    elements[1].position, elements[1].color = 1.0, (*floor, 1)
    for position, colour in stops[1:-1]:
        element = elements.new(position / width)
        element.color = (*colour, 1)
    variation = nodes.new("ShaderNodeTexNoise")
    variation.inputs["Scale"].default_value = 9.0
    variation.inputs["Detail"].default_value = 8.0
    links.new(source, variation.inputs["Vector"])
    shade = nodes.new("ShaderNodeHueSaturation")
    links.new(ramp.outputs["Color"], shade.inputs["Color"])
    brightness = nodes.new("ShaderNodeMath")
    brightness.operation = "MULTIPLY_ADD"
    links.new(variation.outputs["Fac"], brightness.inputs[0])
    brightness.inputs[1].default_value, brightness.inputs[2].default_value = 0.5, 0.75
    links.new(brightness.outputs[0], shade.inputs["Value"])
    links.new(shade.outputs["Color"], bsdf.inputs["Base Color"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.4
    links.new(variation.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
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


def fender(name, profile, width, y, mat, parent):
    # A fender as a shaped plate: the profile (forward, height) points are a side view of its top line; the curve is
    # extruded sideways to the fender's width and given a little thickness. Reads as one bent sheet of steel.
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions = "2D"
    curve.extrude = width / 2
    curve.bevel_depth = 0.006
    spline = curve.splines.new("POLY")
    spline.points.add(len(profile) - 1)
    for point, (x, z) in zip(spline.points, profile):
        point.co = (x, z, 0, 1)
    curve.materials.append(mat)
    obj = bpy.data.objects.new(name, curve)
    bpy.context.scene.collection.objects.link(obj)
    obj.rotation_euler = (math.pi / 2, 0, 0)  # curve's x/y plane -> the truck's forward/up plane, extrusion sideways
    obj.location = (0, y, 0)
    obj.parent = parent
    return obj


def build_truck(m, pad_size, pad_height):
    # Military cargo truck in the style of an M35 "bobbed" (short bed, single rear axle), at the RC scale of the
    # simulation: ~1.35 m long, the pad is the cargo bed floor. Frame: x forward, y left, origin at the pad's centre
    # at the bed floor (z = 0, where the physics pad lies). The visible ground is GROUND below it, so the bed sits
    # above the wheels as on a real truck. Round arches over all four wheels, a bonnet about as wide as the cab.
    root = empty("truck")
    g = GROUND
    bed = pad_size / 2  # 0.25
    bed_half = bed + 0.05
    cab_half, cab_depth, cab_metal, cab_top = 0.21, 0.30, 0.2, 0.36
    hood_half, hood_length, hood_top = 0.19, 0.32, 0.18
    wheel_r = 0.085
    front_track, rear_track = 0.25, bed_half + 0.035
    box("pad", (pad_size, pad_size, pad_height), (0, 0, pad_height / 2), m["pad"], root, bevel=0.004)
    for y in (0.11, -0.11):
        box("H_leg", (0.3, 0.05, 0.004), (0, y, pad_height + 0.002), m["marking"], root)
    box("H_bar", (0.05, 0.17, 0.004), (0, 0, pad_height + 0.002), m["marking"], root)  # between the legs, no overlap

    # Cargo bed: deck plate around the pad, rails under it, slatted sides and tailgate on stakes, a solid headboard
    box("deck", (2 * bed + 0.08, 2 * bed + 0.08, 0.03), (0, 0, -0.015), m["olive_dark"], root, bevel=0.004)
    for side in (1, -1):
        box("bed_rail", (2 * bed + 0.1, 0.03, 0.045), (0, side * (bed + 0.035), -0.02), m["olive"], root, bevel=0.004)
        y = side * (bed + 0.03)
        for z in (0.045, 0.085, 0.125):
            box("slat", (2 * bed + 0.06, 0.022, 0.028), (0, y, z), m["olive"], root, bevel=0.004)
        for x in (-bed - 0.02, 0.0, bed + 0.02):
            box("stake", (0.026, 0.03, 0.15), (x, y, 0.075), m["olive_dark"], root, bevel=0.003)
    for z in (0.045, 0.085, 0.125):
        box("tailgate", (0.022, 2 * bed + 0.08, 0.028), (-bed - 0.03, 0, z), m["olive"], root, bevel=0.004)
    box("headboard", (0.03, 2 * bed + 0.08, 0.17), (bed + 0.04, 0, 0.085), m["olive_dark"], root, bevel=0.004)

    # Cab: narrower than the bed, down to just above the ground; metal lower half, canvas top, two-pane windscreen
    cab_x = bed + 0.07 + cab_depth / 2
    front = cab_x + cab_depth / 2
    nose = front + hood_length
    cab_floor = g + 0.08
    box("chassis", (nose + 0.05 + bed + 0.06, 0.34, 0.05), ((nose + 0.05 - bed - 0.06) / 2, 0, -0.055), m["dark"], root)
    box("cab", (cab_depth, 2 * cab_half, cab_metal - cab_floor), (cab_x, 0, (cab_metal + cab_floor) / 2), m["olive"],
        root, bevel=0.012)
    canvas_h = cab_top - cab_metal
    box("canvas_top", (cab_depth - 0.03, 2 * cab_half - 0.01, canvas_h), (cab_x - 0.015, 0, cab_metal + canvas_h / 2),
        m["canvas"], root, bevel=0.02)
    for side in (1, -1):
        box("door_line", (0.004, 0.004, 0.2), (cab_x - 0.03, side * (cab_half + 0.001), 0.06), m["olive_dark"], root)
        box("side_window", (0.12, 0.004, 0.08), (cab_x + 0.03, side * (cab_half - 0.002), cab_metal + 0.08),
            m["glass"], root)
        box("windscreen", (0.006, cab_half - 0.03, 0.1), (front - 0.012, side * (cab_half / 2), cab_metal + 0.07),
            m["glass"], root)
        cylinder("mirror_post", 0.004, 0.12, (front - 0.02, side * (cab_half + 0.045), cab_metal + 0.02), (0, 0, 0),
                 m["dark"], root, vertices=8)
        box("mirror", (0.008, 0.035, 0.05), (front - 0.02, side * (cab_half + 0.045), cab_metal + 0.09), m["dark"], root)
        box("step", (0.09, 0.05, 0.01), (cab_x - 0.03, side * (cab_half + 0.03), cab_floor + 0.02), m["olive_dark"], root)
    box("windscreen_frame", (0.014, 2 * cab_half, 0.014), (front - 0.008, 0, cab_metal + 0.127), m["olive_dark"], root)
    box("windscreen_post", (0.014, 0.014, 0.12), (front - 0.008, 0, cab_metal + 0.065), m["olive_dark"], root)

    # Wheels: big off-road tyres, the bed and bonnet above them
    front_axle, rear_axle = front + hood_length * 0.5, -0.1
    wheel_z = g + wheel_r
    wheels = []
    for forward, track in ((rear_axle, rear_track), (front_axle, front_track)):
        for side in (1, -1):
            y = side * track
            tyre = cylinder("tyre", wheel_r, 0.072, (forward, y, wheel_z), (math.pi / 2, 0, 0), m["tyre"], root,
                            vertices=40)
            bevel = tyre.modifiers.new("bevel", "BEVEL")
            bevel.width, bevel.segments = 0.012, 3
            hub = cylinder("hub", 0.045, 0.075, (forward, y, wheel_z), (math.pi / 2, 0, 0), m["olive_dark"], root)
            wheels += [tyre, hub]

    # Bonnet over the front wheels, about as wide as the cab; engine block and grille below and in front of it
    hood_bottom = wheel_z + wheel_r + 0.035
    box("bonnet", (hood_length, 2 * hood_half, hood_top - hood_bottom), (front + hood_length / 2, 0, (hood_top + hood_bottom) / 2),
        m["olive"], root, bevel=0.015)
    engine_half = front_track - 0.05
    box("engine", (hood_length - 0.04, 2 * engine_half, hood_bottom - g - 0.07), (front + hood_length / 2, 0, (hood_bottom + g + 0.07) / 2),
        m["dark"], root)
    grille_bottom = g + 0.06
    box("grille", (0.02, 0.3, hood_top - grille_bottom - 0.02), (nose + 0.005, 0, (hood_top + grille_bottom) / 2 - 0.01),
        m["dark"], root)
    for y in (-0.1, -0.05, 0.0, 0.05, 0.1):
        box("grille_bar", (0.012, 0.012, hood_top - grille_bottom - 0.04), (nose + 0.018, y, (hood_top + grille_bottom) / 2 - 0.01),
            m["olive_dark"], root)
    for side in (1, -1):
        cylinder("guard_post", 0.008, hood_top - grille_bottom + 0.01, (nose + 0.045, side * 0.16, (hood_top + grille_bottom) / 2),
                 (0, 0, 0), m["dark"], root, vertices=8)
    cylinder("guard_top", 0.008, 0.34, (nose + 0.045, 0, hood_top + 0.005), (math.pi / 2, 0, 0), m["dark"], root, vertices=8)
    box("bumper", (0.05, 2 * front_track + 0.14, 0.05), (nose + 0.07, 0, g + 0.065), m["olive_dark"], root, bevel=0.006)
    box("rear_bumper", (0.04, 2 * bed_half, 0.04), (-bed - 0.06, 0, -0.05), m["olive_dark"], root, bevel=0.006)
    cylinder("exhaust", 0.011, cab_top - cab_floor, (cab_x - cab_depth / 2 + 0.02, cab_half + 0.025, (cab_top + cab_floor) / 2),
             (0, 0, 0), m["dark"], root, vertices=10)
    for side in (1, -1):  # jerry cans on the bed sides, behind the cab
        box("jerry_can", (0.05, 0.022, 0.07), (bed - 0.04, side * (bed_half + 0.03), 0.05), m["olive_dark"], root,
            bevel=0.004)
        box("tail_light", (0.008, 0.03, 0.02), (-bed - 0.045, side * (bed - 0.02), -0.02), m["taillight"], root)

    # Round arches over all four tyres; headlights on the front arches
    def arch(axle):
        return [(axle + (wheel_r + 0.025) * math.cos(a), wheel_z + (wheel_r + 0.025) * math.sin(a))
                for a in [math.radians(d) for d in range(175, 4, -17)]]
    for side in (1, -1):
        fender("front_fender", arch(front_axle), 0.1, side * front_track, m["olive"], root)
        fender("rear_fender", arch(rear_axle), 0.1, side * rear_track, m["olive"], root)
        light_z = wheel_z + wheel_r + 0.05
        cylinder("headlight", 0.024, 0.03, (front_axle + 0.075, side * front_track, light_z), (0, math.pi / 2, 0),
                 m["headlight"], root, vertices=24)
        cylinder("headlight_rim", 0.03, 0.024, (front_axle + 0.065, side * front_track, light_z), (0, math.pi / 2, 0),
                 m["olive_dark"], root, vertices=24)
        box("mud_flap", (0.006, 0.08, 0.07), (rear_axle - 0.12, side * rear_track, g + 0.055), m["dark"], root)
    return root, wheels


def truck_preview(m, data, out_dir: Path) -> None:
    # The truck alone on a grey floor from four sides, for checking its shape in seconds instead of rendering a clip
    build_truck(m, data["pad_size"], data["pad_height"])
    box("floor", (20, 20, 0.02), (0, 0, GROUND - 0.01), material("floor", (0.35, 0.35, 0.35), 0.8))
    setup_lighting()
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    print("render device:", use_gpu())
    scene.cycles.samples, scene.cycles.use_denoising = 16, True
    scene.render.resolution_x, scene.render.resolution_y = 960, 540
    camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
    scene.collection.objects.link(camera)
    scene.camera = camera
    target = Vector((0.35, 0, 0.05))
    for name, eye in {"front_left": (2.0, 1.2, 0.7), "side": (0.35, 2.4, 0.35), "front": (2.6, 0, 0.3),
                      "rear_right": (-1.3, -1.4, 0.9)}.items():
        camera.location = eye
        camera.rotation_euler = (target - Vector(eye)).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(out_dir.resolve() / f"truck_{name}.png")
        bpy.ops.render.render(write_still=True)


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


# Kenney Nature Kit (CC0, kenney.nl): low-poly trees and plants, used instead of the cone / sphere stand-ins when present
KENNEY = Path.home() / "tools/kenney_nature/Models/GLTF format"
KIT = {
    "tall_pines": ["tree_pineTallA", "tree_pineTallB", "tree_pineTallC", "tree_pineTallD", "tree_pineRoundA",
                   "tree_pineRoundB", "tree_pineRoundC", "tree_pineDefaultA", "tree_pineDefaultB"],
    "leafy": ["tree_default", "tree_default_dark", "tree_oak", "tree_oak_dark", "tree_detailed", "tree_detailed_dark",
              "tree_tall", "tree_tall_dark"],
    "small_pines": ["tree_pineSmallA", "tree_pineSmallB", "tree_pineSmallC", "tree_pineSmallD", "tree_pineGroundA",
                    "tree_pineGroundB"],
    # Shrubs: fern-like leaf clumps and low pines (the kit's plant_bush models are spiky, agave-like: a desert look)
    "bushes": ["grass_leafsLarge", "grass_leafs", "tree_pineGroundA", "tree_pineGroundB"],
    "grass": ["grass", "grass_large"],
    "rocks": ["rock_smallA", "rock_smallB", "rock_smallC", "rock_smallD", "rock_largeA", "rock_largeB"],
    "extras": ["stump_old", "stump_round", "mushroom_redGroup", "mushroom_tanGroup"],
    "logs": ["log", "log_large"],
    "log_stacks": ["log_stack", "log_stackLarge"],
}


def load_kit(folder: Path) -> dict | None:
    # Each model is imported once and kept as a mesh standing on z = 0; the forest uses linked copies of these
    # ~45 meshes, so it stays cheap to render however many trees there are
    if not folder.is_dir():
        print("Kenney kit not found, using simple shapes:", folder)
        return None
    kit = {}
    for names in KIT.values():
        for name in names:
            before = set(bpy.data.objects)
            bpy.ops.import_scene.gltf(filepath=str(folder / f"{name}.glb"))
            new = [obj for obj in bpy.data.objects if obj not in before]
            meshes = [obj for obj in new if obj.type == "MESH"]
            mesh = meshes[0].data
            mesh.transform(meshes[0].matrix_world)  # glTF is y-up: bake the importer's rotation into the mesh
            low = min(v.co.z for v in mesh.vertices)
            for v in mesh.vertices:
                v.co.z -= low
            kit[name] = (mesh, max(v.co.z for v in mesh.vertices))
            for obj in new:
                bpy.data.objects.remove(obj)
    # Kenney's own palette is cartoon-bright (turquoise leaves, pink bark); recolour to the forest's colours
    palette = {"leafsDark": (0.045, 0.11, 0.045), "leafsGreen": (0.09, 0.19, 0.05), "woodBarkDark": (0.08, 0.055, 0.035),
               "woodBark": (0.13, 0.085, 0.05), "woodInner": (0.36, 0.26, 0.15), "grass": (0.1, 0.19, 0.05),
               "dirt": (0.14, 0.095, 0.05), "_defaultMat": (0.22, 0.21, 0.2)}
    for material_ in {slot for mesh, _ in kit.values() for slot in mesh.materials if slot}:
        colour = palette.get(material_.name.split(".")[0])
        bsdf = material_.node_tree.nodes.get("Principled BSDF") if material_.node_tree else None
        if colour and bsdf and not bsdf.inputs["Base Color"].is_linked:
            bsdf.inputs["Base Color"].default_value = (*colour, 1)
            bsdf.inputs["Roughness"].default_value = 0.85
    return kit


def curved_track(path, mat):
    # Stage road: the track as a strip along the logged route (x, y, heading every 0.5 m), UV = (along, across) in
    # metres, at the same height as the straight track's top
    half = ROAD_HALF + TRACK_FADE
    along = [0.0]
    for k in range(1, len(path)):
        along.append(along[-1] + (Vector(path[k][0:2]) - Vector(path[k - 1][0:2])).length)
    vertices, faces = [], []
    for i, (x, y, heading) in enumerate(path):
        left = Vector((-math.sin(heading), math.cos(heading), 0))
        centre = Vector((x, y, GROUND - 0.0015))
        vertices += [centre + left * half, centre - left * half]
        if i:
            faces.append((2 * i - 2, 2 * i - 1, 2 * i + 1, 2 * i))
    mesh = bpy.data.meshes.new("road")
    mesh.from_pydata(vertices, [], faces)
    uv = mesh.uv_layers.new(name="UVMap")
    for loop in mesh.loops:
        index = loop.vertex_index
        uv.data[loop.index].uv = (along[index // 2], half if index % 2 == 0 else -half)
    mesh.materials.append(mat)
    obj = bpy.data.objects.new("road", mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj, along


def build_world(m, start, heading, seed, kit=None, path=None):
    # A dirt track through a forest, sized for the RC truck (track ~1.6 m wide), with real-size trees around it.
    # The track follows the vehicle's line: straight in stages slow to fast, along the logged route in stage road.
    forward = Vector((math.cos(heading), math.sin(heading), 0))
    left = Vector((-math.sin(heading), math.cos(heading), 0))
    centre = Vector((start[0], start[1], GROUND))  # the truck drives in the middle of the track
    length = ROAD_BEHIND + ROAD_AHEAD
    middle = centre + forward * (ROAD_AHEAD - ROAD_BEHIND) / 2
    yaw = (0, 0, heading)
    box("ground", (length + 400, 600, 0.02), middle - Vector((0, 0, 0.012)), m["forest_floor"]).rotation_euler = yaw
    if path is None:
        # A thin plate just above the forest floor (top at -0.0015 vs the floor's -0.002): a thicker box showed its
        # dark side face as a thin line along the track
        track = box("road", (length, 2 * (ROAD_HALF + TRACK_FADE), 0.002), middle - Vector((0, 0, 0.0025)), m["track"])
        track.rotation_euler = yaw

        def station(s):
            return centre + forward * s, left
        first, last = -ROAD_BEHIND, ROAD_AHEAD

        def clear(spot, gap):
            return True
    else:
        _, cumulative = curved_track(path, m["track_uv"])
        start_index = min(range(len(path)), key=lambda k: (Vector(path[k][0:2]) - centre.xy).length)

        def station(s):
            # Point and left direction on the route s metres from the start (negative = behind), clamped to its ends
            target = cumulative[start_index] + s
            k = max(1, min(len(path) - 1, next((k for k, c in enumerate(cumulative) if c >= target), len(path) - 1)))
            x, y, h = path[k]
            return Vector((x, y, GROUND)), Vector((-math.sin(h), math.cos(h), 0))
        first, last = -cumulative[start_index], cumulative[-1] - cumulative[start_index]
        from mathutils.kdtree import KDTree
        tree = KDTree(len(path))
        for k, (x, y, _) in enumerate(path):
            tree.insert((x, y, GROUND), k)
        tree.balance()

        def clear(spot, gap):
            # In a bend, something placed beside one part of the route can land on another part: keep it off the track
            return tree.find(spot)[2] >= gap

    rng = random.Random(seed)

    def mesh_of(add, mat, **kwargs):
        add(**kwargs)
        obj = bpy.context.active_object
        mesh = obj.data
        mesh.materials.append(mat)
        bpy.data.objects.remove(obj)
        return mesh

    def place(mesh, location, scale, tilt=0.15):
        obj = bpy.data.objects.new("scenery", mesh)  # linked copies of a few meshes: cheap to render
        bpy.context.scene.collection.objects.link(obj)
        obj.location, obj.scale = location, scale
        obj.rotation_euler = (rng.uniform(-tilt, tilt), rng.uniform(-tilt, tilt), rng.uniform(0, 2 * math.pi))

    trunk = mesh_of(bpy.ops.mesh.primitive_cylinder_add, m["trunk"], radius=1.0, depth=1.0, vertices=10)
    cones = [mesh_of(bpy.ops.mesh.primitive_cone_add, green, radius1=1.0, radius2=0.0, depth=1.0, vertices=12)
             for green in m["pines"]]
    crowns = [mesh_of(bpy.ops.mesh.primitive_ico_sphere_add, green, radius=1.0, subdivisions=2) for green in m["greens"]]
    rock = mesh_of(bpy.ops.mesh.primitive_ico_sphere_add, m["rock"], radius=1.0, subdivisions=1)
    tufts = [mesh_of(bpy.ops.mesh.primitive_cone_add, green, radius1=1.0, radius2=0.0, depth=1.0, vertices=6)
             for green in m["tufts"]]

    def pine(spot):
        height = rng.uniform(6, 14)
        place(trunk, spot + Vector((0, 0, height * 0.45)), (0.12, 0.12, height * 0.9), tilt=0.03)
        width = height * rng.uniform(0.13, 0.18)
        for k, level in enumerate((0.35, 0.55, 0.74)):  # three stacked cones
            size = width * (1.0 - 0.28 * k)
            place(rng.choice(cones), spot + Vector((0, 0, height * level + size * 0.6)), (size, size, size * 1.6), tilt=0.03)

    def leafy(spot):
        height = rng.uniform(4, 8)
        place(trunk, spot + Vector((0, 0, height * 0.35)), (0.1, 0.1, height * 0.7), tilt=0.05)
        r = rng.uniform(1.5, 2.6)
        place(rng.choice(crowns), spot + Vector((0, 0, height * 0.7 + r * 0.4)), (r, r * rng.uniform(0.85, 1.1), r * 0.85))

    def sapling(spot):
        height = rng.uniform(0.8, 4.0)
        width = height * rng.uniform(0.28, 0.38)
        for k, level in enumerate((0.0, 0.3, 0.55)):  # cones from close to the ground up
            size = width * (1.0 - 0.3 * k)
            place(rng.choice(cones), spot + Vector((0, 0, height * level + size * 0.8)), (size, size, size * 1.6), tilt=0.05)

    def shrub(spot, size):
        place(rng.choice(crowns), spot + Vector((0, 0, size * 0.4)), (size, size, size * 0.75))

    def tuft(spot):
        h = rng.uniform(0.04, 0.1)
        place(rng.choice(tufts), spot + Vector((0, 0, h / 2)), (h * 0.5, h * 0.5, h))

    def stone(spot):
        r = rng.uniform(0.08, 0.3)
        place(rock, spot + Vector((0, 0, r * 0.2)), (r, r * 0.8, r * 0.5), tilt=0.4)

    if kit:
        def put(group, spot, height, tilt=0.03):
            mesh, model_height = kit[rng.choice(KIT[group])]
            scale = height / model_height
            place(mesh, spot - Vector((0, 0, 0.02 * height)), (scale, scale, scale), tilt=tilt)  # sunk in a little

        def pine(spot):
            put("tall_pines", spot, rng.uniform(5, 10))

        def leafy(spot):
            put("leafy", spot, rng.uniform(4, 9))

        def sapling(spot):
            put("small_pines", spot, rng.uniform(0.8, 3.5))

        def shrub(spot, size):
            put("bushes", spot, size * 0.9, tilt=0.1)

        def tuft(spot):
            put("grass", spot, rng.uniform(0.06, 0.14), tilt=0.1)

        def stone(spot):
            put("rocks" if rng.random() < 0.6 else "extras", spot, rng.uniform(0.08, 0.3), tilt=0.2)

        def fallen_log(spot):
            put("logs", spot, rng.uniform(0.25, 0.4), tilt=0.0)

        def log_stack(spot):
            put("log_stacks", spot, rng.uniform(0.5, 0.9), tilt=0.0)

    def beside(s, side, gap):
        point, across = station(s)
        return point + side * across * gap

    s = first
    while s < last:
        for side in (1, -1):
            for _ in range(3):  # young pines and shrubs, denser further from the track
                gap = ROAD_HALF + 1.2 + rng.expovariate(1 / 6)
                if gap > 30:
                    continue
                spot = beside(s + rng.uniform(-1.5, 1.5), side, gap)
                small = rng.random() < 0.65
                if not clear(spot, ROAD_HALF + 1.0):
                    continue
                if small:
                    sapling(spot)
                else:
                    shrub(spot, rng.uniform(0.4, 1.1))
            # Grass tufts along the edge of the track
            for _ in range(3):
                spot = beside(s + rng.uniform(-1, 1), side, rng.uniform(ROAD_HALF - 0.1, ROAD_HALF + 0.6))
                if clear(spot, ROAD_HALF - 0.15):
                    tuft(spot)
            if rng.random() < 0.35:  # undergrowth and the odd rock, stump or log
                spot = beside(s + rng.uniform(-1, 1), side, rng.uniform(ROAD_HALF + 0.4, 3.5))
                size = rng.uniform(0.2, 0.6)
                if clear(spot, ROAD_HALF + 0.3):
                    shrub(spot, size)
            if rng.random() < 0.15:
                spot = beside(s + rng.uniform(-1, 1), side, rng.uniform(ROAD_HALF + 0.2, 2.5))
                if clear(spot, ROAD_HALF + 0.2):
                    stone(spot)
            if kit and rng.random() < 0.08:  # a fallen log beside the track now and then, sometimes a stack
                spot = beside(s + rng.uniform(-1, 1), side, rng.uniform(ROAD_HALF + 0.5, 2.0))
                stack = rng.random() < 0.25
                if clear(spot, ROAD_HALF + 0.5):
                    log_stack(spot) if stack else fallen_log(spot)
            # Forest: dense near the track, pines and leafy trees mixed
            for _ in range(4):
                gap = ROAD_HALF + 3.0 + rng.expovariate(1 / 10)
                if gap > 45:
                    continue
                spot = beside(s + rng.uniform(-1.5, 1.5), side, gap)
                is_pine = rng.random() < 0.6
                if clear(spot, ROAD_HALF + 2.5):
                    (pine if is_pine else leafy)(spot)
        s += 2.5


def setup_lighting():
    # Low, warm afternoon sun from the side, so the trees throw long shadows across the track
    scene = bpy.context.scene
    world = scene.world or bpy.data.worlds.new("world")
    scene.world = world
    world.use_nodes = True
    nodes, links = world.node_tree.nodes, world.node_tree.links
    background = nodes.get("Background")
    try:  # physical sky if this Blender has it, else a plain blue
        sky = nodes.new("ShaderNodeTexSky")
        links.new(sky.outputs["Color"], background.inputs["Color"])
        background.inputs["Strength"].default_value = 0.6
    except Exception:
        background.inputs["Color"].default_value = (0.45, 0.62, 0.85, 1)
        background.inputs["Strength"].default_value = 0.8
    bpy.ops.object.light_add(type="SUN", rotation=(math.radians(48), math.radians(0), math.radians(-40)))
    sun = bpy.context.active_object
    sun.data.energy = 5.5
    sun.data.color = (1.0, 0.88, 0.72)
    sun.data.angle = math.radians(2)


def keyframe_animation(data, truck, wheels, drone, props, camera, mode):
    frames = data["frames"]
    fps = data["fps"]
    wheelbase = wheels[4].location.x - wheels[0].location.x  # front minus rear axle, in the truck's frame
    previous_heading = frames[0]["pad_heading"]
    wheel_angle = 0.0
    # For the cut: the first frame where the drone is within 0.5 m above the pad, but no earlier than 1 s in
    cut_at = next((i for i, f in enumerate(frames) if i >= fps and f["drone_pos"][2] - f["pad_pos"][2] < 0.5), len(frames))
    for i, f in enumerate(frames):
        heading = f["pad_heading"] if f["pad_speed"] > 1e-6 else previous_heading
        previous_heading = heading
        truck.location = (f["pad_pos"][0], f["pad_pos"][1], 0)
        truck.rotation_quaternion = Euler((0, 0, heading)).to_quaternion()
        truck.keyframe_insert("location", frame=i)
        truck.keyframe_insert("rotation_quaternion", frame=i)
        wheel_angle += f["pad_speed"] / fps / 0.085  # rolling wheels (radius 8.5 cm)
        # Stage road: front wheels steer with the bend (bicycle model: angle = atan(wheelbase x curvature))
        steer = math.atan(wheelbase * f.get("pad_curvature", 0.0))
        for k, wheel in enumerate(wheels):
            wheel.rotation_euler = (math.pi / 2, wheel_angle, steer if k >= 4 else 0.0)  # wheels[4:] = front axle
            wheel.keyframe_insert("rotation_euler", frame=i)
        drone.location = f["drone_pos"]
        drone.rotation_quaternion = Quaternion(f["drone_quat"])
        drone.keyframe_insert("location", frame=i)
        drone.keyframe_insert("rotation_quaternion", frame=i)

        # Camera: chase = behind and beside the truck looking between drone and pad
        drone_pos, pad_pos = Vector(f["drone_pos"]), Vector(f["pad_pos"])
        target = (drone_pos + pad_pos) / 2
        # highcut: the drone starts only ~0.4 m above the pad in stage road, so cut by time instead: the last 1.5 s close up
        shot = {"cut": "wide" if i < cut_at else "chase",
                "highcut": "high" if i < max(fps, len(frames) - int(1.5 * fps)) else "chase"}.get(mode, mode)
        camera.data.lens = {"chase": 30, "high": 24}.get(shot, 45)
        camera.data.keyframe_insert("lens", frame=i)
        if shot == "high":
            # Behind and above, looking a little ahead of the truck: the road's next bend is in the picture
            back = Vector((math.cos(heading), math.sin(heading), 0))
            target = pad_pos * 0.6 + drone_pos * 0.4 + back * 2.5
            eye = pad_pos - back * 4.5 + Vector((0, 0, 3.8))
        elif shot == "chase":
            distance = 1.6 + 1.3 * (drone_pos - pad_pos).length
            angle = heading + math.pi + math.radians(32)
            eye = target + Vector((math.cos(angle) * distance, math.sin(angle) * distance, 0.45 * distance))
        else:
            target += Vector((math.cos(heading), math.sin(heading), 0)) * 0.3
            angle = heading + math.radians(6)  # on the track ahead, looking back: beside the track the forest is dense
            eye = target + Vector((math.cos(angle) * 6.0, math.sin(angle) * 6.0, 1.3))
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


def add_haze(scene, colour=(0.62, 0.62, 0.56), strength=0.25) -> bool:
    # Cheap haze: the mist pass (0 close by, 1 far away) blends the rendered image towards a light colour in the
    # compositor, after rendering, so it costs almost nothing (real volumetric fog would make every frame 1.5-3x slower).
    # Blender 5's compositor is a node group with an output; if this Blender does it differently, render without.
    try:
        scene.view_layers[0].use_pass_mist = True
        mist = scene.world.mist_settings
        mist.start, mist.depth, mist.falloff = 3.0, 40.0, "QUADRATIC"
        tree = bpy.data.node_groups.new("haze", "CompositorNodeTree")
        tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
        layers = tree.nodes.new("CompositorNodeRLayers")
        amount = tree.nodes.new("ShaderNodeMath")
        amount.operation = "MULTIPLY"
        tree.links.new(layers.outputs["Mist"], amount.inputs[0])
        amount.inputs[1].default_value = strength
        mix = tree.nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        tree.links.new(amount.outputs[0], mix.inputs["Factor"])
        tree.links.new(layers.outputs["Image"], mix.inputs[6])  # A: the render
        mix.inputs[7].default_value = (*colour, 1)  # B: the haze colour
        output = tree.nodes.new("NodeGroupOutput")
        tree.links.new(mix.outputs[2], output.inputs[0])
        scene.compositing_node_group = tree
        scene.render.use_compositing = True
        return True
    except Exception as error:  # noqa: BLE001 - decoration only, never stop a render for it
        print("haze not available, rendering without:", error)
        return False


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
        "forest_floor": textured("forest_floor", (0.045, 0.07, 0.018), (0.12, 0.12, 0.035), scale=1.5, roughness=0.95, bump=0.3),
        "track": track_material(),
        "track_uv": track_material(uv=True),
        "olive": textured("olive", (0.1, 0.11, 0.05), (0.13, 0.145, 0.07), scale=25.0, roughness=0.75),
        "olive_dark": material("olive_dark", (0.07, 0.075, 0.04), 0.7),
        "canvas": textured("canvas", (0.12, 0.11, 0.065), (0.16, 0.15, 0.09), scale=60.0, roughness=0.95, bump=0.15),
        "dark": material("dark", (0.02, 0.02, 0.02), 0.6),
        "glass": material("glass", (0.03, 0.04, 0.045), 0.08, 0.3),
        "pad": material("pad", (0.03, 0.03, 0.035), 0.7),
        "marking": material("marking", (0.75, 0.62, 0.25), 0.6),
        "tyre": textured("tyre", (0.015, 0.015, 0.015), (0.03, 0.03, 0.028), scale=40.0, roughness=0.85, wave=True),
        "headlight": material("headlight", (1.0, 0.93, 0.75), 0.2, emission=1.5),
        "taillight": material("taillight", (0.7, 0.03, 0.02), 0.3, emission=0.6),
        "trunk": textured("trunk", (0.07, 0.045, 0.03), (0.13, 0.09, 0.06), scale=20.0, roughness=0.95, bump=0.5),
        "rock": textured("rock", (0.18, 0.18, 0.17), (0.3, 0.29, 0.27), scale=4.0, roughness=0.9, bump=0.6),
        "pcb": material("pcb", (0.02, 0.05, 0.02), 0.5),
        "prop": material("prop", (0.7, 0.7, 0.72), 0.4),
        "pines": [material(f"pine{i}", c, 0.85) for i, c in
                  enumerate([(0.015, 0.05, 0.025), (0.02, 0.07, 0.03), (0.012, 0.04, 0.02)])],
        "greens": [material(f"green{i}", c, 0.8) for i, c in
                   enumerate([(0.04, 0.11, 0.025), (0.06, 0.15, 0.03), (0.03, 0.08, 0.02), (0.08, 0.16, 0.035)])],
        "tufts": [material(f"tuft{i}", c, 0.9) for i, c in enumerate([(0.05, 0.09, 0.02), (0.09, 0.1, 0.03)])],
    }
    if args.truck_preview:
        args.frames_dir.mkdir(parents=True, exist_ok=True)
        truck_preview(m, data, args.frames_dir)
        return
    first = data["frames"][0]
    truck, wheels = build_truck(m, data["pad_size"], data["pad_height"])
    drone, props = build_drone(m)
    build_world(m, first["pad_pos"], first["pad_heading"], data["seed"], load_kit(args.kenney), data.get("road_path"))
    setup_lighting()
    camera_data = bpy.data.cameras.new("camera")
    camera_data.clip_start, camera_data.clip_end = 0.02, 500
    camera = bpy.data.objects.new("camera", camera_data)
    scene.collection.objects.link(camera)
    camera.rotation_mode = "QUATERNION"
    scene.camera = camera
    n = keyframe_animation(data, truck, wheels, drone, props, camera, args.camera)

    if args.engine == "eevee":
        scene.render.engine = "BLENDER_EEVEE"
        scene.eevee.taa_render_samples = 32
        print("render engine: EEVEE")
    else:
        scene.render.engine = "CYCLES"
        print("render device:", use_gpu())
    if not args.no_haze:
        print("haze:", add_haze(scene))
    try:  # a bit more contrast than the default view transform, which looked washed out
        scene.view_settings.view_transform = "AgX"
        scene.view_settings.look = "AgX - Punchy"
    except TypeError:
        pass
    scene.view_settings.exposure = 0.3
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    # Keep the scene's data on the GPU between frames: the forest doesn't move, only truck, drone and camera do
    scene.render.use_persistent_data = not args.no_persistent
    if hasattr(scene.cycles, "denoising_use_gpu"):  # the denoiser ran on the CPU by default
        scene.cycles.denoising_use_gpu = True
    # Outdoors in sunlight a few light bounces are enough (the default 12 is for indoor scenes)
    scene.cycles.max_bounces, scene.cycles.diffuse_bounces, scene.cycles.glossy_bounces = 6, 3, 2
    scene.cycles.transmission_bounces, scene.cycles.transparent_max_bounces = 2, 4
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
