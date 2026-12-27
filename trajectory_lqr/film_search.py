"""Drive many roads with the full system and keep recordings that show overtakes on both sides and turns at junctions.

python -m trajectory_lqr.film_search --maps XTX SXSX --roads 24 --kmh 45
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from trajectory_lqr.film_record import run

OUT = Path("runs/film2/search")


def story(d):
    """What happens in a drive: lane changes, cars overtaken on each side, and turns, with their times (s)."""
    F = d["frames"]
    h = np.unwrap([f["me"]["h"] for f in F])
    v = np.array([f["me"]["v"] for f in F])
    turns, i = [], 0
    while i < len(h) - 60:
        j = i + int(np.argmax(np.abs(h[i:i + 80] - h[i])))
        if abs(h[j] - h[i]) > np.radians(70):
            turns.append(("left" if h[j] > h[i] else "right", round((i + j) / 20, 1)))
            i = j + 10
        else:
            i += 5
    passed, last = [], {}
    for k, f in enumerate(F):
        me, c, s = f["me"], np.cos(f["me"]["h"]), np.sin(f["me"]["h"])
        for o in f["cars"]:
            dx, dy = o["x"] - me["x"], o["y"] - me["y"]
            along, left = dx * c + dy * s, dy * c - dx * s
            if np.cos(o["h"] - me["h"]) < 0.9 or abs(left) > 5.5 or abs(along) > 30:
                last.pop(o["id"], None)
                continue
            if along > 6:
                last[o["id"]] = "ahead"
            elif along < -6 and last.get(o["id"]) == "ahead":
                passed.append((("on its left" if left < 0 else "on its right"), round(k / 10, 1), round(o["v"] * 3.6)))
                last[o["id"]] = "behind"
    # lane changes: sideways movement of about a lane while heading along the street
    lanes, moves = [], []
    ends = np.array([[*l["middle"][0], *l["middle"][-1]] for l in d["lanes"] if l["length"] > 15 and l["lines"][0] != "UNKNOWN_LINE"])
    for f in F:
        p, u = np.array([f["me"]["x"], f["me"]["y"]]), np.array([np.cos(f["me"]["h"]), np.sin(f["me"]["h"])])
        a, e = ends[:, :2], ends[:, 2:]
        w = (e - a) / np.linalg.norm(e - a, axis=1)[:, None]
        t = ((p - a) * w).sum(1)
        off = np.abs((p - a)[:, 0] * w[:, 1] - (p - a)[:, 1] * w[:, 0])
        ok = (t > -1) & (t < np.linalg.norm(e - a, axis=1) + 1) & (w @ u > 0.8) & (off < 1.0)
        lanes.append(int(np.flatnonzero(ok)[0]) if ok.any() else None)
    prev = None
    for k, l in enumerate(lanes):
        if l is None:
            continue
        if prev is not None and l != prev[0] and k - prev[1] < 45:
            a, b = ends[prev[0]], ends[l]
            w = (a[2:] - a[:2]) / np.linalg.norm(a[2:] - a[:2])
            q = b[:2] - a[:2]
            side = w[0] * q[1] - w[1] * q[0]
            if abs((b[2:] - b[:2]) @ w) > 0.95 * np.linalg.norm(b[2:] - b[:2]) and 2.5 < abs(side) < 4.5 and abs(q @ w) < 5:
                moves.append(("left" if side > 0 else "right", round(k / 10, 1)))
        prev = (l, k)
    return dict(seconds=len(F) / 10, arrived=d["arrived"], turns=turns, lane_changes=moves, overtaken=passed, stopped=round(float((v < 0.5).mean() * len(v) / 10), 1), mean_kmh=round(float(v.mean() * 3.6)))


def job(a):
    map_, seeds, kmh, density, slow = a
    from metadrive.policy.idm_policy import IDMPolicy

    from cmdrive.envs import make_env
    IDMPolicy.NORMAL_SPEED = slow
    env, rows = make_env("train", map=map_, traffic_density=density, traffic_mode="respawn", horizon=1500, start_seed=2000, num_scenarios=100), []
    try:
        for seed in seeds:
            d = run(env, map_, seed, kmh)
            s = story(d)
            (OUT / f"{map_}_{seed}_{kmh:g}_{density}_{slow:g}.json").write_text(json.dumps(d))
            rows.append((map_, seed, f'density {density} traffic {slow:g}', density, s))
    finally:
        env.close()
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--maps", nargs="+", default=["XTX", "SXSX"])
    p.add_argument("--roads", type=int, default=24)
    p.add_argument("--first", type=int, default=2000)
    p.add_argument("--kmh", type=float, default=45)
    p.add_argument("--density", type=float, nargs="+", default=[0.2])
    p.add_argument("--traffic-kmh", type=float, nargs="+", default=[30], help="how fast the other cars like to drive")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--parts", type=int, default=6)
    a = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    seeds, n = list(range(a.first, a.first + a.roads)), a.parts
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
        rows = [r for f in as_completed([pool.submit(job, (m, seeds[i::n], a.kmh, q, t)) for m in a.maps for q in a.density for t in a.traffic_kmh for i in range(n)]) for r in f.result()]
    score = lambda s: (s["arrived"], min(len(s["turns"]), 2) * 2 + min(len(s["overtaken"]), 5) + 2 * len({o[0] for o in s["overtaken"]}) + 2 * len({m[0] for m in s["lane_changes"]}) + min(len(s["lane_changes"]), 4))
    rows.sort(key=lambda r: score(r[4]), reverse=True)
    print("arrived", sum(r[4]["arrived"] for r in rows), "of", len(rows), "; with a turn", sum(bool(r[4]["turns"]) for r in rows))
    for m, seed, kmh, dens, s in rows[:12]:
        print(m, seed, kmh, json.dumps(s))
