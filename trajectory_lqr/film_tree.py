"""Make a light copy of the Poly Haven tree: one flat textured card per leaf, and thinner bark meshes. blender -b -P film_tree.py -- <runs/film folder>

The original has 376,000 faces, and with 150 trees that took four fifths of the time of every picture.
"""
import sys
from pathlib import Path

import bpy
import numpy as np

HOME = Path(sys.argv[sys.argv.index("--") + 1])
bpy.ops.wm.read_factory_settings(use_empty=True)
with bpy.data.libraries.load(str(HOME / "dl_scenery/tree_small_02/tree_small_02.blend")) as (a, b):
    b.objects = ["tree_small_02_LOD1"]
o = b.objects[0]
o.location = (0, 0, 0)
bpy.context.scene.collection.objects.link(o)
me = o.data
nv, nl, nf = len(me.vertices), len(me.loops), len(me.polygons)
co, lv, uv, mat, st, ct = np.empty(nv * 3), np.empty(nl, int), np.empty(nl * 2), np.empty(nf, int), np.empty(nf, int), np.empty(nf, int)
me.vertices.foreach_get("co", co), me.loops.foreach_get("vertex_index", lv), me.uv_layers.active.data.foreach_get("uv", uv)
me.polygons.foreach_get("material_index", mat), me.polygons.foreach_get("loop_start", st), me.polygons.foreach_get("loop_total", ct)
co, uv = co.reshape(-1, 3), uv.reshape(-1, 2)
e = np.empty(len(me.edges) * 2, int)
me.edges.foreach_get("vertices", e)
e = e.reshape(-1, 2)
label = np.arange(nv)
while True:  # give every connected piece the lowest vertex number in it
    low = label.copy()
    np.minimum.at(low, e[:, 0], label[e[:, 1]]), np.minimum.at(low, e[:, 1], label[e[:, 0]])
    low = low[low]
    if (low == label).all():
        break
    label = low
leaf = next(i for i, m in enumerate(me.materials) if "leaves" in m.name)
loops = np.repeat(mat == leaf, ct)
order = np.argsort(st)
assert (st[order] == np.r_[0, np.cumsum(ct[order])[:-1]]).all() and (order == np.arange(nf)).all()
L = np.flatnonzero(loops)
piece = label[lv[L]]
sort = np.argsort(piece, kind="stable")
L, piece = L[sort], piece[sort]
cuts = np.flatnonzero(np.r_[True, piece[1:] != piece[:-1], True])
verts, uvs = [], []
for i, j in zip(cuts[:-1], cuts[1:]):
    u, p = uv[L[i:j]], co[lv[L[i:j]]]
    A = np.c_[u, np.ones(len(u))]
    if np.linalg.matrix_rank(A, 1e-6) < 3:
        continue
    fit = np.linalg.lstsq(A, p, rcond=None)[0]
    (a0, b0), (a1, b1) = u.min(0), u.max(0)
    corner = np.array([(a0, b0), (a1, b0), (a1, b1), (a0, b1)])
    verts.append(np.c_[corner, np.ones(4)] @ fit)
    uvs.append(corner)
print("LEAVES", len(verts), "median size", np.median([np.linalg.norm(v[0] - v[2]) for v in verts]).round(3))
rng = np.random.default_rng(0)
keep = rng.random(len(verts)) < min(1, 16000 / len(verts))
grow = min(1.7, keep.mean() ** -0.5)
V = np.array(verts)[keep]
V = (V - V.mean(1, keepdims=True)) * grow + V.mean(1, keepdims=True)
cards = bpy.data.meshes.new("leaves")
cards.from_pydata(V.reshape(-1, 3), [], np.arange(len(V) * 4).reshape(-1, 4).tolist())
cards.uv_layers.new(name=me.uv_layers.active.name).data.foreach_set("uv", np.array(uvs)[keep].ravel())
cards.materials.append(me.materials[leaf])
c = bpy.data.objects.new("leaves", cards)
bpy.context.scene.collection.objects.link(c)
# bark: delete the leaves from the original and thin the rest
bpy.context.view_layer.objects.active = o
o.select_set(True)
me.polygons.foreach_set("select", mat == leaf)
me.vertices.foreach_set("select", np.zeros(nv, bool)), me.edges.foreach_set("select", np.zeros(len(me.edges), bool))
bpy.ops.object.mode_set(mode="EDIT")
bpy.context.tool_settings.mesh_select_mode = (False, False, True)
bpy.ops.mesh.delete(type="FACE")
bpy.ops.object.mode_set(mode="OBJECT")
d = o.modifiers.new("thin", "DECIMATE")
d.ratio = 0.16
bpy.ops.object.modifier_apply(modifier="thin")
c.select_set(True)
bpy.ops.object.join()
o.name = "tree_light"
print("LIGHT tree faces", len(o.data.polygons), "kept", keep.mean().round(2), "grown", round(grow, 2), [m.name for m in o.data.materials])
for m in o.data.materials:
    print("MAT", m.name, m.surface_render_method, [n.type for n in m.node_tree.nodes], [n.image.name for n in m.node_tree.nodes if n.type == "TEX_IMAGE"])
bpy.data.libraries.write(str(HOME / "tree_light.blend"), {o}, path_remap="ABSOLUTE")
