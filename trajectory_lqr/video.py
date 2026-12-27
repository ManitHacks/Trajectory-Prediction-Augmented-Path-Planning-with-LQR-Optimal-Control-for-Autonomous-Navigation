"""Side-by-side replay of two drivers on the same road, seen from above, with the predicted paths of other cars."""
import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

DRIVERS = {"rules": ("planner", "Today's planner"), "filter_first": ("lqr_filter", "Kalman filter + LSTM + LQR")}


def record(job):
    name, kind, seed = job
    from cmdrive.eval_city import blur, clear_start
    from cmdrive.planner import Params
    from trajectory_lqr.drive import ALL, TUNED, make
    from trajectory_lqr.learned import Learned
    from trajectory_lqr.steering import STEERING, with_steering
    env = make(kind, "final")
    planner = ALL[name](env, Params(), **(dict(noisy=True) if issubclass(ALL[name], Learned) else {}))
    rng = np.random.default_rng(seed)
    steering = DRIVERS[name][0]
    if steering != "planner":
        with_steering(planner, STEERING[steering](**json.loads(TUNED.read_text())["lqr"], trust=0.2), lambda: rng.normal(0, 0.05))
    env.reset(seed=seed)
    clear_start(env)
    planner.reset()
    if steering != "planner":
        planner.steering.reset()
    blur(planner, seed)
    asked, original = [], planner.predict

    def predict(thing):
        out = original(thing)
        if thing.lane is not None and thing.speed > 0.5:
            asked.extend(f[0][:20:3] for f in out)
        return out

    planner.predict = predict
    roads = [lane.get_polyline(2, side) for ends in planner.graph.values() for lanes in ends.values() for lane in lanes
             for side in (-lane.width / 2, lane.width / 2)]
    box, frames, done = lambda c: (*map(float, c.position), float(c.heading_theta), float(c.LENGTH), float(c.WIDTH)), [], False
    while not done and len(frames) < 1500:
        asked.clear()
        action, me = planner.act(), env.agent
        frames.append(dict(me=box(me), kmh=me.speed * 3.6, cars=[box(c) for c in env.engine.traffic_manager.vehicles if c is not me], paths=[p.copy() for p in asked]))
        _, _, term, trunc, info = env.step(action)
        done = term or trunc
    end = "Arrived" if info["arrive_dest"] else "Crashed" if info["crash"] else "Did not finish"
    env.close()
    return dict(roads=[np.array(r)[:, :2] for r in roads], frames=frames, end=end)


def corners(x, y, h, length, width):
    c, s = math.cos(h), math.sin(h)
    return [(x + a * length / 2 * c - b * width / 2 * s, y + a * length / 2 * s + b * width / 2 * c) for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.collections import LineCollection, PolyCollection
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenario", default="junctions")
    p.add_argument("--road", type=int, default=2000)
    p.add_argument("--out", type=Path, default=Path("trajectory_lqr/results/replay.mp4"))
    a = p.parse_args()
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as pool:
        runs = list(pool.map(record, [(n, a.scenario, a.road) for n in DRIVERS]))
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 7.2), dpi=100, facecolor="white")
    fig.subplots_adjust(0.01, 0.06, 0.99, 0.9, 0.02)
    art = []
    for ax, run, (_, title) in zip(axes, runs, DRIVERS.values()):
        ax.set_title(title, fontsize=15)
        ax.set_aspect("equal")
        ax.set_xticks([]), ax.set_yticks([])
        ax.add_collection(LineCollection(run["roads"], colors="#b8bcc4", linewidths=0.8))
        paths = ax.add_collection(LineCollection([], colors="#e07b00", linewidths=1.6, alpha=0.6))
        cars = ax.add_collection(PolyCollection([], facecolors="#5a6270"))
        me = ax.add_collection(PolyCollection([], facecolors="#1668d9", zorder=5))
        art.append((ax, run, paths, cars, me, ax.text(0.02, 0.02, "", transform=ax.transAxes, fontsize=13, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85))))
    fig.text(0.5, 0.02, "Blue: our car.  Grey: other cars.  Orange: where each driver expects them to go in the next 5 s.  Twice real speed.", ha="center", fontsize=11)
    writer = FFMpegWriter(fps=10, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "24"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with writer.saving(fig, str(a.out), 100):
        for k in range(0, max(len(r["frames"]) for r in runs) + 20, 2):
            for ax, run, paths, cars, me, text in art:
                over = k >= len(run["frames"])
                f = run["frames"][min(k, len(run["frames"]) - 1)]
                x, y = f["me"][:2]
                ax.set_xlim(x - 42, x + 42), ax.set_ylim(y - 42, y + 42)
                paths.set_segments(f["paths"])
                cars.set_verts([corners(*c) for c in f["cars"]])
                me.set_verts([corners(*f["me"])])
                text.set_text(f"{run['end']} after {len(run['frames']) / 10:.0f} s" if over else f"{k / 10:.0f} s   {f['kmh']:.0f} km/h")
            writer.grab_frame()
    print([(r["end"], len(r["frames"]) / 10) for r in runs], a.out)


if __name__ == "__main__":
    main()
