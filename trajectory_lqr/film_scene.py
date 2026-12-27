"""Build the 3D street scene in Blender from scene.json. blender -b -P film_scene.py -- <runs/film folder> <metadrive models folder>

Roads, cars and motion come from the recording; buildings, trees and lamps are set dressing. Saves film.blend for film_render.py.
"""
import json
import math
import random
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

HOME, MODELS = (Path(a) for a in sys.argv[sys.argv.index("--") + 1:][:2])
SCENERY, CARS = HOME / "dl_scenery", HOME / "dl_cars"
FPS = 24
S = json.loads((HOME / "scene.json").read_text())
random.seed(4)
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps = FPS


def collection(name, hidden=False):
    c = bpy.data.collections.new(name)
    if not hidden:
        scene.collection.children.link(c)
    return c


WORLD, KIT = collection("street"), collection("kit", hidden=True)


# ---------------------------------------------------------------- materials

def material(name, color=(0.5, 0.5, 0.5), rough=0.5, metal=0.0, **more):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value, b.inputs["Roughness"].default_value, b.inputs["Metallic"].default_value = (*color, 1), rough, metal
    for k, v in more.items():
        b.inputs[k.replace("_", " ")].default_value = v
    return m


def node(m, kind, **inputs):
    n = m.node_tree.nodes.new(kind)
    for k, v in inputs.items():
        n.inputs[k].default_value = v
    return n


def noise(m, scale, detail=4, rough=0.55, coords=None):
    n = node(m, "ShaderNodeTexNoise", Scale=scale, Detail=detail, Roughness=rough)
    if coords is None:
        coords = node(m, "ShaderNodeNewGeometry").outputs["Position"]
    m.node_tree.links.new(coords, n.inputs["Vector"])
    return n.outputs["Fac"]


def ramp(m, fac, stops):
    r = m.node_tree.nodes.new("ShaderNodeValToRGB")
    e = r.color_ramp.elements
    while len(e) < len(stops):
        e.new(0.5)
    for x, (at, c) in zip(e, stops):
        x.position, x.color = at, (*c, 1) if len(c) == 3 else c
    m.node_tree.links.new(fac, r.inputs["Fac"])
    return r.outputs["Color"]


def surface(name, folder, size, tint=None, wear=None):
    """A Poly Haven ground texture laid over the world, mixed at two scales so that the repeats do not show."""
    m = material(name)
    t, b, link = m.node_tree, m.node_tree.nodes["Principled BSDF"], m.node_tree.links.new
    files = {k: next((p for p in (SCENERY / folder / "textures").iterdir() if k in p.name), None) for k in ("diff", "nor_gl", "rough")}
    pos = node(m, "ShaderNodeNewGeometry").outputs["Position"]

    def picture(key, scale, turn):
        mp = t.nodes.new("ShaderNodeMapping")
        mp.inputs["Scale"].default_value, mp.inputs["Rotation"].default_value = (1 / scale,) * 3, (0, 0, turn)
        link(pos, mp.inputs["Vector"])
        im = t.nodes.new("ShaderNodeTexImage")
        im.image = bpy.data.images.load(str(files[key]), check_existing=True)
        if key != "diff":
            im.image.colorspace_settings.name = "Non-Color"
        link(mp.outputs[0], im.inputs["Vector"])
        return im.outputs["Color"]

    def blend(a, c, fac, how="MIX"):
        x = t.nodes.new("ShaderNodeMix")
        x.data_type, x.blend_type = "RGBA", how
        link(a, x.inputs[6]), link(c, x.inputs[7])
        if isinstance(fac, float):
            x.inputs[0].default_value = fac
        else:
            link(fac, x.inputs[0])
        return x.outputs[2]

    where = ramp(m, noise(m, 0.13, 3), [(0.42, (0, 0, 0)), (0.58, (1, 1, 1))])
    color = blend(picture("diff", size, 0.0), picture("diff", size * 1.7, 0.6), where)
    if tint:
        color = blend(color, ramp(m, noise(m, 0.35, 6, 0.65), tint), 1.0, "MULTIPLY")
    link(color, b.inputs["Base Color"])
    rough = picture("rough", size, 0.0)
    if wear:
        rough = blend(rough, ramp(m, noise(m, 0.6, 5), wear), 0.5)
    link(rough, b.inputs["Roughness"])
    n = node(m, "ShaderNodeNormalMap", Strength=0.9)
    link(picture("nor_gl", size, 0.0), n.inputs["Color"])
    link(n.outputs[0], b.inputs["Normal"])
    return m


def object_value(m, name):
    n = m.node_tree.nodes.new("ShaderNodeAttribute")
    n.attribute_type, n.attribute_name = "OBJECT", name
    return n


def paint():
    m = material("car paint", rough=0.32, metal=0.35, Coat_Weight=1.0, Coat_Roughness=0.03)
    m.node_tree.links.new(m.node_tree.nodes.new("ShaderNodeObjectInfo").outputs["Color"], m.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    return m


def tinted(name, dark):
    """Car glass: sharp reflections over a dark see-through layer. No refraction, which keeps it quick and free of speckles."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.surface_render_method, m.use_transparency_overlap = "BLENDED", False  # the other method shows as grain
    t = m.node_tree
    t.nodes.clear()
    out, mix, clear, shiny = (t.nodes.new("ShaderNode" + k) for k in ("OutputMaterial", "MixShader", "BsdfTransparent", "BsdfGlossy"))
    clear.inputs[0].default_value, shiny.inputs["Roughness"].default_value = (dark, dark, dark * 1.02, 1), 0.0
    f = t.nodes.new("ShaderNodeFresnel")
    f.inputs[0].default_value = 1.52
    t.links.new(f.outputs[0], mix.inputs[0]), t.links.new(clear.outputs[0], mix.inputs[1]), t.links.new(shiny.outputs[0], mix.inputs[2]), t.links.new(mix.outputs[0], out.inputs[0])
    return m


def tail_light():
    m = material("tail light", (0.25, 0.002, 0.002), 0.12, Coat_Weight=1.0)
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Emission Color"].default_value = (1, 0.0, 0.0, 1)
    k = node(m, "ShaderNodeMath")
    k.operation = "MULTIPLY_ADD"
    k.inputs[1].default_value, k.inputs[2].default_value = 1.6, 0.06
    m.node_tree.links.new(object_value(m, "brake").outputs["Fac"], k.inputs[0])
    m.node_tree.links.new(k.outputs[0], b.inputs["Emission Strength"])
    return m


CLEAR = tinted("lamp glass", 0.92)
HOUSING = material("lamp housing", (0.05, 0.05, 0.055), 0.35, 0.6)
PAINT, GLASS, OURGLASS, TAIL = paint(), tinted("traffic glass", 0.10), tinted("our glass", 0.35), tail_light()
LAMP = material("head light", (1, 1, 1), 0.1, Emission_Color=(1, 0.95, 0.88, 1), Emission_Strength=9.0)


# ---------------------------------------------------------------- shapes

def flat(name, shapes, z, thick, mat, bevel=0.0):
    """Filled outlines with holes, as a slab whose top is at z."""
    c = bpy.data.curves.new(name, "CURVE")
    c.dimensions, c.fill_mode, c.extrude, c.bevel_depth = "2D", "BOTH", thick / 2, bevel
    for shape in shapes:
        for ring in shape:
            s = c.splines.new("POLY")
            s.points.add(len(ring) - 1)
            s.points.foreach_set("co", np.c_[np.array(ring), np.zeros(len(ring)), np.ones(len(ring))].ravel())
            s.use_cyclic_u = True
    o = bpy.data.objects.new(name, c)
    o.location.z = z - thick / 2 - bevel
    c.materials.append(mat)
    WORLD.objects.link(o)
    return o


def mesh(name, verts, faces, mats, to=None):
    m = bpy.data.meshes.new(name)
    m.from_pydata(verts, [], faces)
    for x in mats if isinstance(mats, list) else [mats]:
        m.materials.append(x)
    o = bpy.data.objects.new(name, m)
    (to or WORLD).objects.link(o)
    return o


def lines(name, paths, width, mat, z=0.004):
    verts, faces = [], []
    for p in paths:
        p = np.array(p)
        t = np.gradient(p, axis=0)
        t /= np.hypot(*t.T)[:, None]
        n = np.stack([-t[:, 1], t[:, 0]], 1) * width / 2
        k = len(verts)
        for a, b in zip(p + n, p - n):
            verts += [(*a, z), (*b, z)]
        faces += [(k + 2 * i, k + 2 * i + 1, k + 2 * i + 3, k + 2 * i + 2) for i in range(len(p) - 1)]
    return mesh(name, verts, faces, mat)


def road_paint(name, color):
    m = material(name, color, 0.55)
    t, b = m.node_tree, m.node_tree.nodes["Principled BSDF"]
    t.links.new(ramp(m, noise(m, 7, 8, 0.7), [(0.36, (0.13, 0.13, 0.13)), (0.47, color)]), b.inputs["Base Color"])
    return m


flat("road", S["road"], 0.0, 0.2, surface("asphalt", "clean_asphalt", 3.2, tint=[(0.3, (0.84, 0.84, 0.86)), (0.55, (0.97, 0.97, 0.97)), (0.75, (1.08, 1.07, 1.05))], wear=[(0.3, (0.78,) * 3), (0.75, (0.92,) * 3)]))
flat("kerb", S["kerb"], 0.14, 0.3, material("kerb", (0.42, 0.41, 0.39), 0.8), 0.012)
flat("walk", S["walk"], 0.135, 0.3, surface("pavement", "concrete_pavement_02", 2.4, tint=[(0.3, (0.8,) * 3), (0.7, (1.1,) * 3)]))
white = road_paint("white paint", (0.72, 0.72, 0.70))
lines("dashes", S["dashes"], 0.13, white)
lines("edges", S["solids"], 0.13, white)
lines("crossings", S["cross"], 0.5, white)
lines("centre", S["yellows"], 0.12, road_paint("yellow paint", (0.78, 0.47, 0.03)))
grass = material("lawn", (0.06, 0.1, 0.02), 0.95)
grass.node_tree.links.new(ramp(grass, noise(grass, 1.7, 8, 0.7), [(0.3, (0.028, 0.05, 0.011)), (0.55, (0.06, 0.095, 0.022)), (0.8, (0.11, 0.12, 0.04))]), grass.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
# one sheet with the streets and pavements cut out of it
flat("ground", [[[(-900, -900), (1200, -900), (1200, 900), (-900, 900)]], *[p[:1] for p in S["walk"]]], 0.12, 0.1, grass)


# ---------------------------------------------------------------- cars

def join(objects, name, move=Matrix(), swap=None, levels=2):
    """Evaluate objects with their modifiers and merge them into one mesh, replacing materials on the way."""
    for o in objects:
        for md in o.modifiers:
            if md.type == "SUBSURF":
                md.levels = min(md.levels if md.levels else md.render_levels, levels)
                md.show_viewport = True
    bpy.context.view_layer.update()
    dg, parts = bpy.context.evaluated_depsgraph_get(), []
    for o in objects:
        me = bpy.data.meshes.new_from_object(o.evaluated_get(dg), depsgraph=dg)
        w = move @ o.matrix_world
        me.transform(w)
        if w.determinant() < 0:
            me.flip_normals()
        for i, m in enumerate(me.materials):
            new = swap(m.name.split(".0")[0] if m else "", m) if swap else m
            if new is not None:
                me.materials[i] = new
        x = bpy.data.objects.new(name, me)
        scene.collection.objects.link(x)
        parts.append(x)
    bpy.ops.object.select_all(action="DESELECT")
    for x in parts:
        x.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.join()
    out = bpy.context.view_layer.objects.active
    me = out.data
    bpy.data.objects.remove(out)
    me.name = name
    return me


def load(path):
    before = set(bpy.data.objects)
    if path.suffix == ".blend":
        with bpy.data.libraries.load(str(path)) as (a, b):
            b.objects = a.objects
        for o in b.objects:
            scene.collection.objects.link(o)
    else:
        bpy.ops.import_scene.gltf(filepath=str(path))
    bpy.context.view_layer.update()
    return [o for o in bpy.data.objects if o not in before]


def drop(objects):
    for o in objects:
        bpy.data.objects.remove(o)


def extent(me):
    c = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", c)
    c = c.reshape(-1, 3)
    return c.min(0), c.max(0)


TYPES = {}  # body mesh, wheels as (mesh, x, y, z, front, spin sign), wheel radius. Every car faces +x with its middle at the origin.


def bmw():
    new = load(CARS / "bmw/bmw27/bmw27_gpu.blend")
    by = {o.name: o for o in new}
    k = 2.66 / 3.62
    turn = Matrix.Scale(k, 4) @ Matrix.Rotation(math.pi, 4, "Z") @ Matrix.Translation((-0.43, 0, 0))
    body = [o for o in new if o.type == "MESH" and o.parent and o.parent.name == "carShell" or o.name == "carShell"]
    for ours in (False, True):
        def swap(n, m):
            if n == "CarShellNew":
                return PAINT
            if n == "Glass":
                return OURGLASS if ours else GLASS
            if n == "Tailight":
                return TAIL
            if n == "HeadLightAngelEye":
                return LAMP
            if n.lower() == "headlightglass":
                return CLEAR
            if n == "HeadlightMatte":
                return HOUSING
        TYPES["ours" if ours else "bmw"] = dict(body=join(body, "bmw body", turn, swap, 2 if ours else 1))
    w = [by[n] for n in ("brakeAssembly", "TireRim", "TireRubber", "TireBolts", "TireRoundel")]
    centre = by["TireRim"].matrix_world.translation
    wheel = join(w, "bmw wheel", Matrix.Scale(k, 4) @ Matrix.Translation(-Vector((centre.x, by["TireRubber"].matrix_world.translation.y, centre.z))), None, 1)
    lo, hi = extent(wheel)
    r = (hi[2] - lo[2]) / 2
    print("BMW wheel", lo.round(2), hi.round(2), "body", *[e.round(2) for e in extent(TYPES["ours"]["body"])])
    for t in ("bmw", "ours"):
        TYPES[t].update(radius=r, wheels=[(wheel, (0.43 + 1.38) * k, 0.76, True, 1), (wheel, (0.43 + 1.38) * k, -0.76, True, 0), (wheel, (0.43 - 2.24) * k, 0.74, False, 1), (wheel, (0.43 - 2.24) * k, -0.74, False, 0)])
    drop(new)


def simulator(name, folder, front, rear, lateral, radius, scale, off, swap):
    face = Matrix.Rotation(-math.pi / 2, 4, "Z")
    new = load(MODELS / folder / "vehicle.gltf")
    body = join([o for o in new if o.type == "MESH"], name + " body", face @ Matrix.Translation(off) @ Matrix.Scale(scale, 4), swap)
    drop(new)
    wheels = []
    for file, x in (("right_tire_front", front), ("right_tire_back", -rear)):
        new = load(MODELS / folder / f"{file}.gltf")
        w = join([o for o in new if o.type == "MESH"], f"{name} {file}", face)
        drop(new)
        wheels += [(w, x, -lateral, file.endswith("front"), 0), (w, x, lateral, file.endswith("front"), 1)]
    lo, hi = extent(wheels[0][0])
    print(name, "body", *[e.round(2) for e in extent(body)], "wheel", lo.round(2), hi.round(2), "materials", [m.name for m in body.materials])
    TYPES[name] = dict(body=body, wheels=wheels, radius=radius)


def shift_colour(m):
    """Let each car vary the colour painted into its texture."""
    b = next((n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if b and b.inputs["Base Color"].links and not m.node_tree.nodes.get("shift"):
        src = b.inputs["Base Color"].links[0].from_socket
        h = m.node_tree.nodes.new("ShaderNodeHueSaturation")
        h.name = "shift"
        for name, key in (("hue", "Hue"), ("sat", "Saturation"), ("val", "Value")):
            m.node_tree.links.new(object_value(m, name).outputs["Fac"], h.inputs[key])
        m.node_tree.links.new(src, h.inputs["Color"])
        m.node_tree.links.new(h.outputs[0], b.inputs["Base Color"])
        b.inputs["Coat Weight"].default_value, b.inputs["Coat Roughness"].default_value = 0.8, 0.05
    return None


def concept():
    new = load(CARS / "concept/CarConcept.glb")
    parts = [o for o in new if o.type == "MESH"]
    k = 0.93

    def swap(n, m):
        if n.startswith("Paint 1"):
            return PAINT
        if n == "Glass":
            return GLASS
        if n == "Brakelight":
            return TAIL
    turn = Matrix.Scale(k, 4) @ Matrix.Rotation(math.pi / 2, 4, "Z")
    turning = lambda o: o.name.startswith("Wheel") and "Pad" not in o.name
    wheels = []
    for end in ("FrontL", "FrontR", "RearL", "RearR"):
        group = [o for o in parts if o.name.startswith("Wheel" + end) and turning(o)]
        c = turn @ next(o for o in group if o.name.endswith("Rim")).matrix_world.translation
        wheels.append((join(group, "concept wheel " + end, Matrix.Translation(-c) @ turn), c.x, c.y, end.startswith("Front"), 0))
        radius = c.z
    TYPES["concept"] = dict(body=join([o for o in parts if not turning(o) and "logo" not in o.name.lower()], "concept body", turn, swap), wheels=wheels, radius=radius)
    print("concept body", *[e.round(2) for e in extent(TYPES["concept"]["body"])])
    drop(new)


bmw()
simulator("coupe", "130", 1.285, 1.203, 0.803, 0.39, 1.0, (0, -0.05, 0.1), lambda n, m: PAINT if n in ("body", "body.004") else GLASS if n.startswith("glass") else None)
simulator("beetle", "beetle", 1.385, 1.11, 0.7, 0.376, 1.0, (0, -0.2, 0.03), lambda n, m: shift_colour(m) if m else None)
simulator("pickup", "lada", 1.5301, 1.218, 0.75, 0.429, 1.1, (0, -0.27, 0.07), lambda n, m: shift_colour(m) if m else None)
simulator("truck", "truck", 1.726, 1.075, 0.931, 0.37, 1.0, (0, 0.25, 0.04), lambda n, m: GLASS if n.startswith("glass") else PAINT if n == "body" else None)
concept()


def keys(o, path, index, t, values, hold=False):
    ad = o.animation_data or o.animation_data_create()
    if ad.action is None:
        ad.action = bpy.data.actions.new(o.name)
        ad.action_slot = ad.action.slots.new("OBJECT", o.name)
        ad.action.layers.new("motion").strips.new(type="KEYFRAME")
    bag = ad.action.layers[0].strips[0].channelbag(ad.action_slot, ensure=True)
    c = bag.fcurves.new(path, index=index)
    n = len(t)
    c.keyframe_points.add(n)
    c.keyframe_points.foreach_set("co", np.c_[1 + np.array(t) * FPS / 10, np.array(values, float)].ravel())
    for kp in c.keyframe_points:
        kp.interpolation = "CONSTANT" if hold else "BEZIER"
        kp.handle_left_type = kp.handle_right_type = "AUTO"
    c.update()


TRAFFIC = collection("cars")


def add_car(name, type_, tr, color=(0.5, 0.5, 0.5), hue=0.5, sat=1.0, val=1.0):
    T = TYPES[type_]
    root, body = bpy.data.objects.new(name, None), bpy.data.objects.new(name + " body", T["body"])
    TRAFFIC.objects.link(root), TRAFFIC.objects.link(body)
    body.parent, body.color = root, (*color, 1)
    for k, v in (("hue", hue), ("sat", sat), ("val", val), ("brake", 0.0)):
        body[k] = v
    root.rotation_mode = "XYZ"
    t = tr["t"]
    keys(root, "location", 0, t, tr["x"]), keys(root, "location", 1, t, tr["y"]), keys(root, "rotation_euler", 2, t, tr["h"])
    keys(body, "rotation_euler", 0, t, tr["lean"]), keys(body, "rotation_euler", 1, t, [-p for p in tr["pitch"]])
    keys(body, '["brake"]', 0, t, tr["brake"])
    parts = [body]
    for i, (me, x, y, front, left) in enumerate(T["wheels"]):
        hub, w = bpy.data.objects.new(f"{name} hub {i}", None), bpy.data.objects.new(f"{name} wheel {i}", me)
        TRAFFIC.objects.link(hub), TRAFFIC.objects.link(w)
        hub.parent, w.parent, hub.location = root, hub, (x, y, T["radius"])
        base = math.pi if left else 0.0
        if front:
            keys(hub, "rotation_euler", 2, t, [base + s for s in tr["steer"]])
        else:
            hub.rotation_euler.z = base
        keys(w, "rotation_euler", 1, t, [(-1 if left else 1) * d / T["radius"] for d in tr["roll"]])
        parts.append(w)
    first, last = t[0], t[-1]
    if "first" in tr:
        for o in parts:
            keys(o, "hide_render", 0, [-10, first, last + 0.99], [1, 0, 1], hold=True)
    return root


add_car("our car", "ours", S["me"], (0.012, 0.075, 0.36))
KINDS = {"MVehicle": [("bmw", (0.16, 0.17, 0.18)), ("coupe", (0.75, 0.75, 0.73)), ("concept", (0.42, 0.43, 0.45)), ("bmw", (0.72, 0.72, 0.70)), ("coupe", (0.30, 0.012, 0.012)), ("bmw", (0.012, 0.012, 0.014)),
                      ("coupe", (0.05, 0.06, 0.07)), ("bmw", (0.33, 0.015, 0.012)), ("concept", (0.5, 0.16, 0.02))],
         "SVehicle": [("beetle", (0.5, 1.0, 1.0)), ("beetle", (0.0, 0.7, 0.9)), ("beetle", (0.62, 0.8, 0.8)), ("beetle", (0.5, 0.1, 1.1))],
         "LVehicle": [("pickup", (0.5, 1.0, 1.0)), ("pickup", (0.5, 0.3, 0.55)), ("pickup", (0.53, 1.6, 0.8))], "XLVehicle": [("truck", (0.8, 0.8, 0.78)), ("truck", (0.12, 0.2, 0.32))]}
seen = {}
for i, c in enumerate(S["cars"]):
    n = seen[c["kind"]] = seen.get(c["kind"], -1) + 1
    type_, look = KINDS[c["kind"]][n % len(KINDS[c["kind"]])]
    extra = dict(zip(("hue", "sat", "val"), look)) if type_ in ("beetle", "pickup") else dict(color=look)
    add_car(f"{type_} {i}", type_, c, **extra)


# ---------------------------------------------------------------- buildings

def take(folder, names):
    """Load named pieces of a building kit, flattened to plain meshes that share their materials."""
    with bpy.data.libraries.load(str(SCENERY / folder / f"{folder}.blend")) as (a, b):
        b.objects = [n for n in a.objects if n in names]
    got = {}
    for o in b.objects:
        o.location = (0, 0, 0)
        scene.collection.objects.link(o)
    bpy.context.view_layer.update()
    dg = bpy.context.evaluated_depsgraph_get()
    for o in b.objects:
        got[o.name] = bpy.data.meshes.new_from_object(o.evaluated_get(dg), depsgraph=dg)
    missing = set(names) - set(got)
    if missing:
        print("missing pieces", missing)
    drop(b.objects)
    return got


def block(name, folder, wide, deep, floors, door, low, mid, top, base="base_standard_standard_01"):
    """A building from kit pieces: front along +x facing -y, corner at the origin. Each floor row is (wall, window)."""
    out = bpy.data.collections.new(name)
    pieces = {p for pair in (door, *low, *mid, *top) for p in pair} | {base, "wall_standard_standard_01", "cornice_standard_standard_01", "cornice01_standard_standard_01", "crown_standard_standard_01"}
    got = take(folder, pieces)
    cornice = got.get("cornice_standard_standard_01") or got.get("cornice01_standard_standard_01")
    n, k = wide // 3, deep // 3
    h0 = 0.75
    H = h0 + 3 * floors
    for turn, count, at in ((0, n, (0, 0)), (math.pi / 2, k, (wide, 0)), (-math.pi / 2, k, (0, deep))):
        R = Matrix.Translation((*at, 0)) @ Matrix.Rotation(turn, 4, "Z")
        for i in range(count):
            def put(me, z):
                if me:
                    o = bpy.data.objects.new(name, me)
                    o.matrix_world = R @ Matrix.Translation((3 * (i + 1), 0, z))
                    out.objects.link(o)
            put(got.get(base), 0)
            for f in range(floors):
                row = low if f == 0 else top if f == floors - 1 else mid
                pair = door if f == 0 and turn == 0 and i % 5 == 2 else row[i % len(row)]
                for p in pair:
                    put(got.get(p), h0 + 3 * f)
            if floors > 2:
                put(cornice, h0 + 3)
            put(got.get("crown_standard_standard_01"), H)
    e = 0.45
    box = [(e, e, 0), (wide - e, e, 0), (wide - e, deep, 0), (e, deep, 0)]
    mesh(name + " inside", box + [(x, y, H + 0.1) for x, y, _ in box], [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)], INSIDE, out)
    r = [(0, 0, H + 0.12), (wide, 0, H + 0.12), (wide, deep, H + 0.12), (0, deep, H + 0.12)]
    mesh(name + " roof", r + [(0, deep, 0), (wide, deep, 0)], [(0, 1, 2, 3), (3, 2, 5, 4)], ROOF, out)
    return out


INSIDE, ROOF = material("rooms", (0.03, 0.028, 0.025), 0.9), material("roof", (0.16, 0.15, 0.14), 0.9)
w = lambda kind, i: (f"wall_window_{kind}_0{i}", f"window_{kind}_0{i}")
A, F_ = "modular_urban_apartments_facade", "modular_factory_facade"
BLOCKS = [
    (block("flats wide", A, 24, 15, 5, ("wall_door_centered_large_01", "door_centered_large_01"), [w("centered_large", 1), w("centered_small", 1)], [w("centered_large", 2), w("centered_double", 2), w("centered_small", 2)], [w("centered_large", 3), w("centered_double", 3), w("centered_small", 3)], "base_standard_01"), 24, 15),
    (block("flats tall", A, 18, 15, 8, ("wall_door_centered_small_01", "door_centered_small_01"), [w("centered_double", 1)], [w("centered_double", 2), w("centered_large", 2)], [w("centered_double", 3), w("centered_large", 3)], "base_standard_01"), 18, 15),
    (block("works wide", F_, 30, 18, 4, ("wall_door_centered_large_01", "door_centered_large_01"), [w("centered_large", 1)], [w("centered_large", 2), w("centered_large", 2), w("centered_medium", 2)], [w("centered_large", 5), w("centered_medium", 5)]), 30, 18),
    (block("works tall", F_, 21, 18, 6, ("wall_door_centered_small_01", "door_centered_small_01"), [w("centered_medium", 1)], [w("centered_large", 3), w("centered_double", 3)], [w("centered_large", 4), w("centered_double", 4)]), 21, 18),
]


def place(c, matrix, to=WORLD):
    o = bpy.data.objects.new(c.name + " copy", None)
    o.instance_type, o.instance_collection, o.matrix_world = "COLLECTION", c, matrix
    to.objects.link(o)
    return o


streets_south, streets_north = S["streets"]["south"], S["streets"]["north"]
EAST = S["map"][1][0] + 150  # how far along the avenue the dressing goes
MAIN = (-1.75, 19.25)  # edges of the avenue
CLEAR = 10.5 + 5.0 + 4.0  # half a side street, its pavement, and a strip of green


def gaps(crossings, start=-150, stop=EAST):
    edges = [start, *[x for c in crossings for x in (c - CLEAR, c + CLEAR)], stop]
    return list(zip(edges[::2], edges[1::2]))


order = [0, 2, 1, 3, 0, 1, 2, 0, 3, 1]
i = 0
for crossings, y, turn in ((streets_south, MAIN[0] - 10.5, math.pi), (streets_north, MAIN[1] + 10.5, 0.0)):
    for a, b in gaps(crossings):
        x = a
        while True:
            fit = [j for j in (order[(i + q) % len(order)] for q in range(4)) if BLOCKS[j][1] <= b - x + 0.1]
            if not fit:
                break
            c, wide, _ = BLOCKS[fit[0]]
            # facing the avenue: north side looks south (-y) as built, south side is turned round
            place(c, Matrix.Translation((x + (wide if turn else 0), y, 0.1)) @ Matrix.Rotation(turn, 4, "Z"))
            x += wide
            i += 1
# along the side streets
for crossings, sign, y0 in ((streets_south, -1, MAIN[0] - 10.5 - 22), (streets_north, 1, MAIN[1] + 10.5 + 22)):
    for c0 in crossings:
        for s in (-1, 1):
            y = y0
            for q in range(7):
                c, wide, _ = BLOCKS[(i + q) % 4]
                # s = 1: east side of the street, facing west
                turn = -math.pi / 2 if s == 1 else math.pi / 2
                start = y if (sign > 0) == (s == -1) else y + sign * wide
                start = min(y, y + sign * wide) if s == -1 else max(y, y + sign * wide)
                place(c, Matrix.Translation((c0 + s * CLEAR, start, 0.1)) @ Matrix.Rotation(turn, 4, "Z"))
                y += sign * (wide + 3)
            i += 1

# houses across the far end of every street, so that no street runs out into nothing
ends = np.array([q for shape in S["road"] for ring in shape for q in ring])
(x0, y0_), (x1, y1_) = ends.min(0), ends.max(0)
print("streets reach", x0, x1, y0_, y1_)
for px, py, turn in [(x0 - 12, 8.75, math.pi / 2), (x1 + 12, 8.75, -math.pi / 2)] + [(c, y0_ - 12, math.pi) for c in streets_south] + [(c, y1_ + 12, 0.0) for c in streets_north]:
    for q in (-1, 0, 1):
        c, wide, _ = BLOCKS[(i + q) % 4]
        i += 1
        place(c, Matrix.Translation((px, py, 0.1)) @ Matrix.Rotation(turn, 4, "Z") @ Matrix.Translation((q * 27 - wide / 2, 0, 0)))

# glass towers further back, for the skyline
tower = material("tower", (0.05, 0.07, 0.09), 0.08, 0.0)
br = node(tower, "ShaderNodeTexBrick", Scale=1.0)
br.offset, br.inputs["Mortar Size"].default_value, br.inputs["Brick Width"].default_value, br.inputs["Row Height"].default_value = 0.0, 0.09, 1.6, 3.4
br.inputs["Color1"].default_value, br.inputs["Color2"].default_value, br.inputs["Mortar"].default_value = (0.035, 0.055, 0.075, 1), (0.06, 0.085, 0.11, 1), (0.42, 0.43, 0.44, 1)
uv = tower.node_tree.nodes.new("ShaderNodeUVMap")
tower.node_tree.links.new(uv.outputs[0], br.inputs["Vector"])
tower.node_tree.links.new(br.outputs["Color"], tower.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
rr = tower.node_tree.nodes.new("ShaderNodeMapRange")
rr.inputs["To Min"].default_value, rr.inputs["To Max"].default_value = 0.06, 0.6
tower.node_tree.links.new(br.outputs["Fac"], rr.inputs["Value"]), tower.node_tree.links.new(rr.outputs[0], tower.node_tree.nodes["Principled BSDF"].inputs["Roughness"])
for _ in range(int((EAST + 360) / 17)):
    x, y = random.uniform(-230, EAST + 130), random.choice((-1, 1)) * random.uniform(75, 260) + 9
    if any(abs(x - c) < 40 for c in streets_south + streets_north):
        continue
    a, b, h = random.uniform(20, 34), random.uniform(20, 34), random.uniform(28, 95)
    v = [(0, 0, 0), (a, 0, 0), (a, b, 0), (0, b, 0), (0, 0, h), (a, 0, h), (a, b, h), (0, b, h)]
    o = mesh("tower", v, [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)], [tower, ROOF])
    o.location = (x, y, 0)
    layer = o.data.uv_layers.new()
    for f, span in zip(o.data.polygons, (a, b, a, b, 0)):
        f.material_index = int(span == 0)
        for li, q in zip(f.loop_indices, ((0, 0), (span, 0), (span, h), (0, h))):
            layer.data[li].uv = q


# ---------------------------------------------------------------- trees, shrubs, lamps

def plant(folder, name):
    file = folder if isinstance(folder, Path) else SCENERY / folder / f"{folder}.blend"
    with bpy.data.libraries.load(str(file)) as (a, b):
        b.objects = [name]
    o = b.objects[0]
    c = bpy.data.collections.new(name)
    o.location = (0, 0, 0)
    c.objects.link(o)
    print("plant", name, len(o.data.polygons), [round(x, 1) for x in o.dimensions])
    return c


small = plant(HOME / "tree_light.blend", "tree_light")  # made by film_tree.py
shrubs = [plant("shrub_02", f"shrub_02_{k}_LOD1") for k in "abcd"]


def stand(c, x, y, size, z=0.12):
    place(c, Matrix.Translation((x, y, z)) @ Matrix.Rotation(random.uniform(0, 6.28), 4, "Z") @ Matrix.Scale(size * random.uniform(0.88, 1.12), 4))


soil = material("soil", (0.035, 0.024, 0.016), 1.0)
pole = material("pole", (0.09, 0.095, 0.1), 0.4, 0.8)
bpy.ops.mesh.primitive_cylinder_add(radius=0.075, depth=8, location=(0, 0, 4))
post = bpy.context.object
bpy.ops.mesh.primitive_cylinder_add(radius=0.05, depth=2.4, location=(0, 1.1, 8.05), rotation=(math.pi / 2 - 0.12, 0, 0))
arm = bpy.context.object
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 2.45, 8.2))
head = bpy.context.object
head.scale = (0.28, 0.75, 0.09)
lamp = bpy.data.collections.new("lamp")
me = join([post, arm, head], "lamp", Matrix(), None)
me.materials.append(pole)
lamp.objects.link(bpy.data.objects.new("lamp", me))
drop([post, arm, head])


def free(x, crossings):
    return all(abs(x - c) > 19 for c in crossings)


for crossings, edge, out in ((streets_south, MAIN[0], -1), (streets_north, MAIN[1], 1)):
    n = 0
    for x in np.arange(-140, EAST - 10, 9.0):
        if free(x, crossings):
            y = edge + out * 1.6
            if n % 3 == 1:
                place(lamp, Matrix.Translation((x, edge + out * 0.8, 0.13)) @ Matrix.Rotation(math.pi if out == 1 else 0, 4, "Z"))
            else:
                stand(small, x, y, 1.75)
                mesh("pit", [(x - 0.7, y - 0.7, 0.139), (x + 0.7, y - 0.7, 0.139), (x + 0.7, y + 0.7, 0.139), (x - 0.7, y + 0.7, 0.139)], [(0, 1, 2, 3)], soil)
        n += 1
    for x in np.arange(-140, EAST - 10, 0.75):  # greenery between pavement and houses
        if free(x, crossings):
            stand(random.choice(shrubs), x + random.uniform(-0.3, 0.3), edge + out * random.uniform(8.3, 9.4), 0.9)
for c0, sign in [(c, -1) for c in streets_south] + [(c, 1) for c in streets_north]:
    for s in (-1, 1):
        for q in range(17):
            y = (MAIN[0] - 17 - 11 * q) if sign < 0 else (MAIN[1] + 17 + 11 * q)
            stand(small, c0 + s * 12.1, y, 1.75)
for x, y in [(c + k * 20, -9.7) for c in streets_south for k in (-1, 1)] + [(c + k * 21, 28.2) for c in streets_north for k in (-1, 1)]:
    stand(small, x, y, 2.7)


# ---------------------------------------------------------------- light and settings

world = bpy.data.worlds.new("sky")
scene.world, world.use_nodes = world, True
t = world.node_tree
env = t.nodes.new("ShaderNodeTexEnvironment")
env.image = bpy.data.images.load(str(SCENERY / "kloofendal_48d_partly_cloudy_puresky.hdr"))
mp, tc = t.nodes.new("ShaderNodeMapping"), t.nodes.new("ShaderNodeTexCoord")
mp.name = "sky turn"
t.links.new(tc.outputs["Generated"], mp.inputs["Vector"]), t.links.new(mp.outputs[0], env.inputs["Vector"]), t.links.new(env.outputs[0], t.nodes["Background"].inputs[0])
# sun from behind our car and to its right: the view ahead is lit, and houses do not shade our lane
w_, h_ = env.image.size
px = np.empty(w_ * h_ * 4, np.float32)
env.image.pixels.foreach_get(px)
v, u = np.unravel_index(px.reshape(h_, w_, 4)[..., :3].sum(-1).argmax(), (h_, w_))
theta = ((u + 0.5) / w_ - 0.5) * 2 * math.pi
az = -theta  # Blender puts +x in the middle of the picture and turns clockwise from there
print("sun height", round((v / h_ - 0.5) * 180), "degrees, bearing in the picture", round(math.degrees(az)))
mp.inputs["Rotation"].default_value = (0, 0, az - math.radians(-145))
t.nodes["Background"].inputs[1].default_value = 0.75
scene.render.engine = "CYCLES"
scene.frame_start, scene.frame_end = 1, int(S["seconds"] * FPS)
c = scene.cycles
c.device, c.use_adaptive_sampling, c.adaptive_threshold, c.use_denoising, c.denoiser = "GPU", True, 0.03, True, "OPENIMAGEDENOISE"
c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces, c.transparent_max_bounces = 4, 2, 2, 2, 8
c.sample_clamp_indirect, c.blur_glossy, c.caustics_reflective, c.caustics_refractive = 4, 1.0, False, False
scene.view_settings.view_transform, scene.view_settings.look = "AgX", "AgX - Medium High Contrast"
scene.view_settings.exposure = 0.45
for o in bpy.data.objects:
    if o.type == "MESH":
        o.cycles.use_deform_motion = False  # nothing here changes shape, only place
bpy.data.orphans_purge(do_recursive=True)
for im in bpy.data.images:  # details nobody can see at this size only fill the memory
    big = max(im.size) if im.size[0] else 0
    if big > 1024 and not im.name.startswith(("kloof", "clean_asphalt_diff", "concrete_pavement_02_diff")):
        im.scale(im.size[0] * 1024 // big, im.size[1] * 1024 // big)
        im.pack()
print("objects", len(bpy.data.objects), "materials", len(bpy.data.materials), "faces", sum(len(m.polygons) for m in bpy.data.meshes), "largest", sorted(((len(m.polygons), m.name) for m in bpy.data.meshes), reverse=True)[:6])
bpy.ops.wm.save_as_mainfile(filepath=str(HOME / "film.blend"))
