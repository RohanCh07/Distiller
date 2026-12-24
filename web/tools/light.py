"""Bake how each set shades and lights the table, and pack the result for the page.

    pip install bpy numpy pillow scipy
    python light.py bake still 900    path-trace one set (still, rack or batch) with 900 samples
    python light.py pack              write every baked set into ../js/floorlight.js

`bake` reads set-<name>.json, written by export.mjs, and saves floor-<name>.npy: the colour of
the table with the set on it, divided by the colour of the bare table.
"""

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).parent
# The part of the table each set darkens: x0, x1, z0, z1. The sets stand where js/shapes.js puts them.
REGIONS = {
    "still": (-3.2, 8.8, -6.2, 3.0),
    "rack": (11, 31, -4.6, 2.4),
    "batch": (37, 47, -4.6, 3.0),
}
PIXELS = {"still": 50, "rack": 40, "batch": 50}  # per unit
CENTRE = {"still": 1.4, "rack": 20, "batch": 40.8}  # x of the point the light aims at
LIGHT = (-4.2, -5.2, 8.5)  # the same direction as LIGHT in js/looks.js, with z up
BRIGHTEST = 1.4  # stored as white
CURVE = 0.7  # keeps detail in the dark parts


def linear(color: str) -> list[float]:
    """An sRGB hex colour as linear RGBA."""
    values = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    return [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in values] + [1]


def bake(name: str, samples: int) -> None:
    import bpy  # comes first: it brings the other two along

    # isort: split
    import bmesh
    from mathutils import Vector

    x0, x1, z0, z1 = REGIONS[name]
    scene = bpy.context.scene
    for thing in list(bpy.data.objects):
        bpy.data.objects.remove(thing)

    def add(thing_name, data):
        thing = bpy.data.objects.new(thing_name, data)
        bpy.context.collection.objects.link(thing)
        return thing

    def material(material_name, **inputs):
        made = bpy.data.materials.new(material_name)
        made.use_nodes = True
        for key, value in inputs.items():
            surface = made.node_tree.nodes["Principled BSDF"]
            surface.inputs[key.replace("_", " ")].default_value = value
        return made

    # Colours from the first palette. Only brightness is kept, so one bake fits every palette.
    materials = {
        "copper": material("copper", Base_Color=linear("#e88b63"), Metallic=1, Roughness=0.2),
        "enamel": material("enamel", Base_Color=linear("#7a0f26"), Roughness=0.4),
        "paper": material("paper", Base_Color=linear("#fff6f4"), Roughness=0.8),
        "glass": material(
            "glass", Base_Color=(1, 1, 1, 1), Roughness=0, Transmission_Weight=1, IOR=1.45
        ),
        "routine": material("routine", Base_Color=linear("#e4102f"), Roughness=0.4),
        "hard": material("hard", Base_Color=linear("#1f3dff"), Roughness=0.4),
    }

    # the set: seen by the light, not by the camera
    parts = []
    exported = json.loads((HERE / f"set-{name}.json").read_text())
    for number, part in enumerate(exported["meshes"]):
        kind = part["kind"]
        points = np.array(part["pos"], dtype=np.float32).reshape(-1, 3)
        faces = np.array(part["idx"], dtype=np.int32).reshape(-1, 3)
        if kind == "glass-inner":  # the inner wall faces the other way
            kind, faces = "glass", faces[:, ::-1]
        mesh = bpy.data.meshes.new(f"{kind}{number}")
        upright = np.stack([points[:, 0], -points[:, 2], points[:, 1]], 1)  # y up to z up
        mesh.from_pydata(upright.tolist(), [], faces.tolist())
        clean = bmesh.new()
        clean.from_mesh(mesh)
        bmesh.ops.remove_doubles(clean, verts=clean.verts, dist=1e-4)
        bmesh.ops.dissolve_degenerate(clean, edges=clean.edges, dist=1e-5)
        if kind != "glass":
            bmesh.ops.recalc_face_normals(clean, faces=clean.faces)
        for face in clean.faces:
            face.smooth = True
        clean.to_mesh(mesh)
        clean.free()
        mesh.materials.append(materials[kind])
        parts.append(add(mesh.name, mesh))
    for kind in ("routine", "hard"):
        mesh = bpy.data.meshes.new(kind)
        ball = bmesh.new()
        bmesh.ops.create_icosphere(ball, subdivisions=3, radius=0.1)
        for face in ball.faces:
            face.smooth = True
        ball.to_mesh(mesh)
        ball.free()
        mesh.materials.append(materials[kind])
        for x, y, z in exported[kind]:
            bead = add("bead", mesh)
            bead.location = (x, -z, y)
            parts.append(bead)
    for part in parts:
        part.visible_camera = False

    # the table, a soft round light, a bright room, and a camera that looks straight down
    table = bpy.data.meshes.new("table")
    table.from_pydata(
        [(-200, -200, 0), (300, -200, 0), (300, 200, 0), (-200, 200, 0)], [], [(0, 1, 2, 3)]
    )
    table.materials.append(
        material("table", Base_Color=linear("#ffc2d4"), Roughness=1, Specular_IOR_Level=0)
    )
    add("table", table)
    toward = Vector(LIGHT).normalized()
    lamp = bpy.data.lights.new("lamp", "AREA")
    lamp.shape, lamp.size, lamp.energy = "DISK", 2.6, 5200
    key = add("lamp", lamp)
    key.location = Vector((CENTRE[name], 0, 2)) + toward * 17
    key.rotation_euler = (-toward).to_track_quat("-Z", "Y").to_euler()
    room = scene.world = bpy.data.worlds.new("room")
    room.use_nodes = True
    walls = room.node_tree.nodes["Background"]
    walls.inputs[0].default_value, walls.inputs[1].default_value = (1, 0.93, 0.95, 1), 1.05
    lens = bpy.data.cameras.new("camera")
    lens.type, lens.ortho_scale, lens.clip_end = "ORTHO", max(x1 - x0, z1 - z0), 100
    scene.camera = add("camera", lens)
    scene.camera.location = ((x0 + x1) / 2, -(z0 + z1) / 2, 40)

    render, cycles = scene.render, scene.cycles
    render.engine = "CYCLES"
    render.resolution_x, render.resolution_y = (
        round(side * PIXELS[name]) for side in (x1 - x0, z1 - z0)
    )
    render.image_settings.file_format, render.image_settings.color_depth = "OPEN_EXR", "32"
    scene.view_settings.view_transform = "Raw"
    cycles.device, cycles.samples, cycles.use_adaptive_sampling = "CPU", samples, False
    cycles.use_denoising, cycles.denoiser = True, "OPENIMAGEDENOISE"
    cycles.max_bounces = cycles.transmission_bounces = 14
    cycles.glossy_bounces, cycles.diffuse_bounces = 6, 4
    cycles.caustics_refractive = cycles.caustics_reflective = True
    cycles.sample_clamp_indirect, cycles.blur_glossy = 12, 0.6

    def shoot():
        path = HERE / f"floor-{name}.exr"
        render.filepath = str(path)
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(str(path))
        pixels = np.array(image.pixels[:], dtype=np.float32).reshape(
            image.size[1], image.size[0], 4
        )
        bpy.data.images.remove(image)
        path.unlink()
        return pixels[::-1, :, :3]

    lit = shoot()
    for part in parts:
        part.hide_render = True
    cycles.samples = 64
    bare = gaussian_filter(shoot(), (12, 12, 0), mode="nearest")
    np.save(HERE / f"floor-{name}.npy", lit / np.maximum(bare, 1e-4))


def pack() -> None:
    packed = {}
    for name, (x0, x1, z0, z1) in REGIONS.items():
        light = np.load(HERE / f"floor-{name}.npy") @ np.array([0.35, 0.4, 0.25])
        light = gaussian_filter(light, 0.8)
        height, width = light.shape
        # fade to exactly 1 at the borders, so the patch melts into the page
        y, x = np.mgrid[0:height, 0:width]
        to_border = np.minimum.reduce([x, y, width - 1 - x, height - 1 - y])
        fade = np.clip(to_border / (min(width, height) * 0.16), 0, 1)
        fade = fade * fade * (3 - 2 * fade)
        border = np.median(np.concatenate([light[2], light[-3], light[:, 2], light[:, -3]]))
        light = 1 + (light / border - 1) * fade
        grey = np.clip(light / BRIGHTEST, 0, 1) ** CURVE * 255 + 0.5
        file = io.BytesIO()
        Image.fromarray(grey.astype("uint8")).save(file, "JPEG", quality=90)
        image = "data:image/jpeg;base64," + base64.b64encode(file.getvalue()).decode()
        packed[name] = {
            "x": (x0 + x1) / 2,
            "z": (z0 + z1) / 2,
            "w": x1 - x0,
            "d": z1 - z0,
            "image": image,
        }
        print(name, f"{width}x{height}", f"{len(file.getvalue()) // 1024} KB")
    (HERE / "../js/floorlight.js").write_text(
        '"use strict";\n'
        "// How each set shades and lights the table, path-traced once in Blender (tools/light.py).\n"
        f"// Grey value v means brightness (v / 255) ^ (1 / {CURVE}) * {BRIGHTEST} of the bare table.\n"
        f"(globalThis.Distiller ??= {{}}).floorlight = {json.dumps(packed)};\n"
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["pack"]:
        pack()
    elif len(sys.argv) == 4 and sys.argv[1] == "bake" and sys.argv[2] in REGIONS:
        bake(sys.argv[2], int(sys.argv[3]))
    else:
        sys.exit(__doc__)
