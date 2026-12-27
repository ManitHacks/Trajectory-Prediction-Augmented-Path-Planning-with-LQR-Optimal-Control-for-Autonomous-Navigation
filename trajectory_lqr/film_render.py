"""Film the street scene from nine camera angles, or with --behind in one take from behind our car. blender -b film.blend -P film_render.py -- <runs/film folder> <out folder> [options]

--stills            one picture from the middle of every shot
--shots 1 3         only these shots
--size 1920 1080 --samples 48 --step 1
Frames already on disk are skipped, so an interrupted render carries on where it stopped.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

p = argparse.ArgumentParser()
p.add_argument("home", type=Path)
p.add_argument("out", type=Path)
p.add_argument("--stills", action="store_true")
p.add_argument("--shots", type=int, nargs="*")
p.add_argument("--at", type=float, nargs="*", help="exact moments (s) for stills")
p.add_argument("--size", type=int, nargs=2, default=(1920, 1080))
p.add_argument("--samples", type=int, default=48)
p.add_argument("--step", type=int, default=1)
p.add_argument("--range", type=int, nargs=2, help="only frames from here to here")
p.add_argument("--engine", choices=("eevee", "cycles"), default="eevee", help="cycles is a full ray tracer: a little more real, but about 4 GB and 30 s a frame")
p.add_argument("--behind", action="store_true", help="one unbroken shot from behind our car")
a = p.parse_args(sys.argv[sys.argv.index("--") + 1:])

S = json.loads((a.home / "scene.json").read_text())
scene, FPS = bpy.context.scene, bpy.context.scene.render.fps
act = bpy.data.objects["our car"].animation_data
CURVES = act.action.layers[0].strips[0].channelbag(act.action_slot).fcurves
X, Y, H = (next(c for c in CURVES if (c.data_path, c.array_index) == k) for k in (("location", 0), ("location", 1), ("rotation_euler", 2)))


def ours(t):
    f = 1 + t * FPS  # read from the car's own animation, so that a camera riding along moves exactly with it
    return np.array([X.evaluate(f), Y.evaluate(f)]), H.evaluate(f)


def ride(t, forward, left, up):
    """A point that moves with our car."""
    (x, y), h = ours(t)
    c, s = math.cos(h), math.sin(h)
    return Vector((x + forward * c - left * s, y + forward * s + left * c, up))


def ease(t, a, b):
    k = min(max((t - a) / (b - a), 0), 1)
    return k * k * (3 - 2 * k)


mix = lambda a, b, k: a + (b - a) * k


def orbit(t, t0, t1):
    k = ease(t, t0, t1)
    ang, r, z = math.radians(mix(28, 158, k)), mix(8.5, 9.5, k), mix(1.3, 3.4, k)
    return ride(t, r * math.cos(ang), r * math.sin(ang), z), ride(t, 0.2, 0, 0.75)


# name, start, end, lens (mm), aperture or None, camera and target at time t
SHOTS = [
    ("setting off", 0.0, 3.6, 35, 4.0, lambda t: (Vector((mix(12.6, 13.6, t / 3.6), -0.3, mix(0.55, 0.8, t / 3.6))), ride(t, 1.0, 0.1, 0.65))),
    ("chase", 3.6, 8.0, 30, None, lambda t: (ride(t, mix(-7.4, -8.6, ease(t, 3.6, 8)), mix(-0.8, 0.9, ease(t, 3.6, 8)), mix(1.7, 2.9, ease(t, 3.6, 8))), ride(t, 6, 0.6, 0.9))),
    ("drone, with predictions", 8.0, 12.6, 32, None, lambda t: (ride(t, mix(-17, -9, ease(t, 8, 12.6)), mix(-7, -4, ease(t, 8, 12.6)), mix(20, 27, ease(t, 8, 12.6))), ride(t, mix(5, 7, ease(t, 8, 12.6)), 3.5, 0))),
    ("alongside", 12.6, 16.0, 32, 4.0, lambda t: (ride(t, mix(3.6, 1.2, ease(t, 12.6, 16)), -3.3, 0.75), ride(t, mix(0.7, 0.2, ease(t, 12.6, 16)), 0.2, 0.68))),
    ("from the pavement", 16.0, 19.6, 62, 5.0, lambda t: (Vector((131.5, -4.3, 1.55)), ride(t, 0.3, 0, 0.75))),
    ("roof camera", 19.6, 23.0, 22, None, lambda t: (ride(t, -0.35, 0, 1.72), ride(t, 12, 0.9, 0.75))),
    ("orbit", 23.0, 27.4, 32, None, lambda t: orbit(t, 23.0, 27.4)),
    ("low rear wheel", 27.4, 30.4, 26, 5.6, lambda t: (ride(t, mix(-4.9, -4.1, ease(t, 27.4, 30.4)), 2.2, 0.45), ride(t, 2.2, 0.0, 0.8))),
    ("pull away", 30.4, 34.7, 30, None, lambda t: (ride(t, mix(-6.5, -24, ease(t, 30.4, 34.7)), mix(1.0, 3.5, ease(t, 30.4, 34.7)), mix(1.8, 15, ease(t, 30.4, 34.7))), ride(t, 7, 1.5, 0.8))),
]


def behind(t):
    """Follow our car on a boom that swings round gently, so lane changes and turns are easy to see."""
    u = np.linspace(-1.5, 1.2, 28)
    w = np.exp(-0.5 * ((u + 0.15) / 0.55) ** 2)
    h = float((w * [ours(t + q)[1] for q in u]).sum() / w.sum())
    (x, y), c, s = ours(t)[0], math.cos(h), math.sin(h)
    return Vector((x - 8.4 * c, y - 8.4 * s, 3.1)), Vector((x + 9 * c, y + 9 * s, 0.75))


if a.behind:
    scene.view_settings.exposure += 0.35  # this street is mostly in the shade of its houses
    SHOTS = [("behind", 0.0, S["seconds"], 27, None, behind)]
cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
scene.collection.objects.link(cam)
scene.camera = cam
focus = bpy.data.objects.new("focus", None)
scene.collection.objects.link(focus)
cam.data.clip_start, cam.data.clip_end, cam.data.dof.focus_object = 0.05, 2000, focus

glow = bpy.data.materials.new("prediction")
glow.use_nodes = True
b = glow.node_tree.nodes["Principled BSDF"]
b.inputs["Base Color"].default_value, b.inputs["Emission Color"].default_value, b.inputs["Emission Strength"].default_value = (1, 0.2, 0.0, 1), (1, 0.16, 0.0, 1), 0.9
b.inputs["Alpha"].default_value = 0.8


def predictions(t):
    """Draw what the LSTM expects each nearby car to do at this moment, as a ribbon on the road."""
    old = bpy.data.objects.get("predictions")
    if old:
        me = old.data
        bpy.data.objects.remove(old)
        bpy.data.meshes.remove(me)
    if t is None:
        return
    paths, verts, faces = S["paths"][min(int(t * 10), len(S["paths"]) - 1)], [], []
    for q in paths:
        q = np.array(q)
        if len(q) < 3 or np.hypot(*(q[-1] - q[0])) < 1.5:
            continue
        k = np.arange(len(q))
        fine = np.linspace(0, len(q) - 1, 6 * len(q))
        q = np.stack([np.interp(fine, k, q[:, i]) for i in (0, 1)], 1)
        q[1:-1] = np.array([np.average(q[max(i - 5, 0):i + 6], 0) if 5 <= i < len(q) - 5 else q[i] for i in range(1, len(q) - 1)])  # round off the corners between forecast points
        d = np.gradient(q, axis=0)
        d /= np.maximum(np.hypot(*d.T), 1e-6)[:, None]
        n, k = np.stack([-d[:, 1], d[:, 0]], 1), len(verts)
        w = np.linspace(0.32, 0.12, len(q))[:, None]
        verts += [(*v, 0.03) for pair in zip(q + n * w, q - n * w) for v in pair]
        faces += [(k + 2 * i, k + 2 * i + 1, k + 2 * i + 3, k + 2 * i + 2) for i in range(len(q) - 1)]
    me = bpy.data.meshes.new("predictions")
    me.from_pydata(verts, [], faces)
    me.materials.append(glow)
    scene.collection.objects.link(bpy.data.objects.new("predictions", me))


def aim(shot, t):
    _, t0, t1, lens, f, where = shot
    pos, target = where(t)
    if f is None and "drone" not in shot[0]:  # a little life, as if a person or a crane held the camera
        pos = pos + Vector((0, 0.012 * math.sin(5.1 * t), 0.012 * math.sin(6.7 * t + 1)))
    cam.location, cam.rotation_mode = pos, "QUATERNION"
    cam.rotation_quaternion = (target - pos).to_track_quat("-Z", "Y")
    cam.data.lens, cam.data.dof.use_dof = lens, f is not None
    if f:
        cam.data.dof.aperture_fstop, focus.location = f, target


def key(shot, n):
    """Pin the camera just before, at and after a frame so that motion blur follows its real path."""
    if cam.animation_data:
        cam.animation_data_clear()
    for q in (n - 1, n, n + 1):
        aim(shot, (q - 1) / FPS)
        cam.keyframe_insert("location", frame=q), cam.keyframe_insert("rotation_quaternion", frame=q)
    for c in cam.animation_data.action.layers[0].strips[0].channelbag(cam.animation_data.action_slot).fcurves:
        for k in c.keyframe_points:
            k.interpolation = "LINEAR"  # the default eases in and out within the frame, which smears whatever the camera follows
    aim(shot, (n - 1) / FPS)


prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "METAL"
prefs.get_devices()
for d in prefs.devices:
    d.use = d.type == "METAL"
r = scene.render
r.resolution_x, r.resolution_y, r.resolution_percentage = *a.size, 100
scene.cycles.samples, r.use_persistent_data = a.samples, True
if a.engine == "eevee":
    r.engine = "BLENDER_EEVEE_NEXT"
    e = scene.eevee
    e.taa_render_samples, e.use_raytracing, e.ray_tracing_method = a.samples, True, "SCREEN"
    e.ray_tracing_options.resolution_scale, e.ray_tracing_options.screen_trace_quality, e.ray_tracing_options.trace_max_roughness = "2", 0.5, 0.5
    e.use_shadows, e.shadow_ray_count, e.shadow_step_count, e.shadow_resolution_scale = True, 2, 6, 1.0
    e.shadow_pool_size, e.gi_diffuse_bounces = "256", 2
    e.use_fast_gi, e.fast_gi_method, e.fast_gi_distance = True, "GLOBAL_ILLUMINATION", 0
    e.motion_blur_steps = 1
    scene.world.use_sun_shadow, scene.world.sun_threshold, scene.world.sun_angle = True, 10, math.radians(0.6)
    r.use_simplify = False
r.use_motion_blur, r.motion_blur_shutter = True, 0.45
r.image_settings.file_format, r.image_settings.color_mode = ("PNG", "RGB")
a.out.mkdir(parents=True, exist_ok=True)

jobs = []
for i, shot in enumerate(SHOTS, 1):
    if a.shots and i not in a.shots:
        continue
    first, last = int(round(shot[1] * FPS)) + 1, int(round(shot[2] * FPS))
    if a.stills:
        moments = [int(t * FPS) + 1 for t in a.at if shot[1] <= t < shot[2]] if a.at else [(first + last) // 2]
        jobs += [(i, shot, n) for n in moments]
    else:
        jobs += [(i, shot, n) for n in range(first, last + 1, a.step) if not a.range or a.range[0] <= n <= a.range[1]]
jobs.sort(key=lambda j: 0 if a.stills else j[2] % 2)  # every other frame first, so that a stopped render still gives a whole film
start, done = time.time(), 0
for i, shot, n in jobs:
    f = a.out / (f"shot{i}_{n:04d}.png" if a.stills else f"{n:04d}.png")
    if f.exists() and not a.stills:
        continue
    predictions((n - 1) / FPS if "predictions" in shot[0] else None)
    key(shot, n)
    scene.frame_set(n)
    r.filepath = str(f.with_suffix(".part.png"))
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    Path(r.filepath).rename(f)
    done += 1
    print(f"FRAME {n} shot {i} {shot[0]}: {time.time() - t0:.1f} s, average {(time.time() - start) / done:.1f}", flush=True)
    if done >= 120 and not a.stills:
        break  # Blender's memory grows as it goes, so stop here and let render.sh start a fresh one
sys.stdout.flush()
import os
os._exit(0)  # Blender's graphics threads can abort while closing; every frame is already saved
