"""Turn tracked cars into what the LSTM sees: each car's last 3 s, measured along every lane path it could follow.

The same code builds the training set and feeds the network while driving, so the two cannot drift apart.
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path as File

import numpy as np

from cmdrive.planner import Params, Path
from trajectory_lqr.kalman import Kalman

PAST, GAP = 15, 2  # history points, simulator steps (0.1 s) between them: 3 s at 5 Hz
AHEAD = np.arange(1, 19) * 0.5  # s, 9 s ahead because the planner looks that far at junctions
WAYS = 5
NOISE, MISSED = 0.15, 0.05  # m, share of sightings lost: the same as the planner's imperfect sensing
FILTER = dict(order=3, q=2.0, r=NOISE)  # chosen by kalman_test
SCALE = np.array([10.0, 2.0, 8.0, 3.0])  # along, across, speed along, speed across


def ways(planner, lane, room=75):
    """Paths a car on this lane could take, long enough for 9 s of driving."""
    if not hasattr(planner, "way_cache") or planner.way_graph is not planner.graph:
        planner.way_cache, planner.way_graph = {}, planner.graph
    if lane.index not in planner.way_cache:
        def follow(lane, room):
            end, out = lane.position(lane.length, 0), []
            if room > 0:
                for lanes in planner.graph.get(lane.index[1], {}).values():
                    for nxt in lanes:
                        if np.hypot(*(nxt.position(0, 0) - end)) < 0.7:
                            out += [[lane] + way for way in follow(nxt, room - nxt.length)]
            return out or [[lane]]
        planner.way_cache[lane.index] = [Path(w) for w in follow(lane, room)[:WAYS]]
    return planner.way_cache[lane.index]


def project(path, xy, near=None, back=60.0, on=60.0):
    """Distance along the path and offset to the left for many points at once.

    Always give `near` when following one car over time: roads can loop, and a point must not jump to another stretch.
    """
    xy = np.asarray(xy, float)
    lo, hi = 0, len(path.s)
    if near is not None:
        lo, hi = np.searchsorted(path.s, [near - back, near + on])
        lo, hi = min(lo, len(path.s) - 2), max(hi, 2)
    d2 = ((path.xy[lo:hi][None] - xy[:, None]) ** 2).sum(-1)
    i = lo + d2.argmin(1)
    dx, dy = (xy - path.xy[i]).T
    c, s = np.cos(path.heading[i]), np.sin(path.heading[i])
    return path.s[i] + dx * c + dy * s, dy * c - dx * s, path.heading[i]


def describe(path, past, speed, length, others, other_speed):
    """Features of one car on one path. past: (PAST, 2) positions, speed: (PAST, 2) velocity or None if not measured."""
    s0 = project(path, past[-1:])[0][0]
    s, d, h = project(path, past, s0, 30, 10)
    if speed is None:
        vs, vd = np.gradient(s, GAP / 10), np.gradient(d, GAP / 10)
    else:
        vs = speed[:, 0] * np.cos(h) + speed[:, 1] * np.sin(h)
        vd = speed[:, 1] * np.cos(h) - speed[:, 0] * np.sin(h)
    seq = np.stack([s - s0, d, vs, vd], -1) / SCALE
    # the two nearest cars ahead on this path, and the nearest behind
    ahead = [1.0, 0.0, 1.0, 0.0]
    behind = [1.0, 0.0]
    if len(others):
        so, do, ho = project(path, others, s0)
        on = (np.abs(do) < 1.9) & (np.abs(so - s0) < 50)
        vo = other_speed[:, 0] * np.cos(ho) + other_speed[:, 1] * np.sin(ho)
        gap = so - s0
        front = np.flatnonzero(on & (gap > 0.5))
        front = front[np.argsort(gap[front])][:2]
        for k, j in enumerate(front):
            ahead[2 * k:2 * k + 2] = [gap[j] / 50, vo[j] / 8]
        back = np.flatnonzero(on & (gap < -0.5))
        if len(back):
            j = back[np.argmax(gap[back])]
            behind = [-gap[j] / 50, vo[j] / 8]
    bend = np.interp(s0 + np.array([0, 5, 10, 20, 30, 45, 60.0]), path.s, path.curvature) * 10
    return seq.astype(np.float32), np.array([*ahead, *behind, length / 5, *bend], np.float32), s0


def where(path, s0, along, across):
    """Back from path distances to positions and headings on the ground."""
    xy, h = path.at(np.minimum(s0 + along, path.length))
    return xy + np.stack([-np.sin(h), np.cos(h)], -1) * across[..., None], h


def sense(tracks, rng, noisy):
    """What a sensor would report for one car's true positions: (T, 2), with lost sightings as NaN."""
    seen = np.array(tracks, float)
    if noisy:
        seen = seen + rng.normal(0, NOISE, seen.shape)
        lost = rng.random(len(seen)) < MISSED
        lost[0] = False
        seen[lost] = np.nan
    return seen


def fill(seen):
    """Without a filter, a lost sighting repeats the last one."""
    out = seen.copy()
    for i in range(1, len(out)):
        if np.isnan(out[i, 0]):
            out[i] = out[i - 1]
    return out


def rough_speed(raw):
    """Speed without a filter: how far the car moved in the last 0.5 s."""
    before = np.maximum(np.arange(len(raw)) - 5, 0)
    took = np.maximum(np.arange(len(raw)) - before, 1) / 10
    return (raw - raw[before]) / took[:, None]


def smooth(seen):
    """Kalman filter over one car's sightings. Returns positions, velocities and accelerations (T, 2) each."""
    kf = Kalman(**FILTER)
    x, P = kf.start(seen[0])
    out = [x]
    for z in seen[1:]:
        x, P = kf.predict(x, P)
        if not np.isnan(z[0]):
            x, P, _ = kf.update(x, P, z)
        out.append(x)
    out = np.array(out)
    return out[..., 0], out[..., 1], out[..., 2]


def collect(job):
    """Drive roads with the rule-based planner and turn all nearby traffic into training examples."""
    kind, seeds, noise_seed = job
    from cmdrive.eval_city import clear_start, scenario
    from trajectory_lqr.predictors import SeeingPlanner
    env, rng, out = scenario(kind, "train"), np.random.default_rng(noise_seed), []
    planner = SeeingPlanner(env, Params())
    try:
        for seed in seeds:
            env.reset(seed=seed)
            clear_start(env)
            planner.reset()
            tracks, info, k, done, still = {}, {}, 0, False, 0
            while not done and k < 700 and still < 150:
                me = env.agent
                for c in [*env.engine.traffic_manager.vehicles]:
                    if c is me or np.hypot(*(c.position - me.position)) < 90:
                        tracks.setdefault(c.id, {})[k] = np.array(c.position, float)
                        info.setdefault(c.id, {})[k] = (c.lane, float(c.LENGTH), c is me, np.hypot(*(c.position - me.position)))
                _, _, term, trunc, _ = env.step(planner.act())
                still = still + 1 if me.speed < 0.3 else 0
                done, k = term or trunc, k + 1
            out.append(examples(planner, tracks, info, k, rng, seed))
    finally:
        env.close()
    return {key: np.concatenate([o[key] for o in out if o]) for key in next(o for o in out if o)}


def examples(planner, tracks, info, steps, rng, seed):
    views, spans = {}, {}
    for cid, t in tracks.items():  # the longest unbroken stretch in view
        ks = np.array(sorted(t))
        runs = np.split(ks, np.flatnonzero(np.diff(ks) > 1) + 1)
        ks = max(runs, key=len)
        if len(ks) < 12:
            continue
        true = np.array([t[k] for k in ks])
        spans[cid] = (ks[0], true)
        for noisy in (False, True):
            seen = sense(true, rng, noisy)
            raw = fill(seen)
            views[cid, noisy] = (raw, *smooth(seen), rough_speed(raw))
    keep = {k: [] for k in ("raw_clean", "raw_noisy", "kf_clean", "kf_noisy", "extra_raw_clean", "extra_raw_noisy", "extra_kf_clean", "extra_kf_noisy", "mask", "along", "across", "valid",
                            "right", "origin", "straight", "true", "road", "accel")}
    back = -np.arange(PAST)[::-1] * GAP
    for k0 in range(10, steps - 10, 5):
        here = [c for c in spans if spans[c][0] <= k0 < spans[c][0] + len(spans[c][1])]
        for cid in here:
            lane, length, ours, dist = info[cid][k0]
            first, true = spans[cid]
            i, n = k0 - first, len(true)
            if ours or dist > 50 or i < 5 or i + 10 >= n:
                continue
            past = np.clip(i + back, 0, None)
            if np.hypot(*(true[i] - true[max(i - 5, 0)])) < 0.1 and rng.random() < 0.7:
                continue  # most standing cars add nothing new
            paths = ways(planner, lane)
            future = i + (AHEAD * 10).astype(int)
            valid = future < n
            goal = true[np.minimum(future, n - 1)]
            row = {key: [] for key in ("raw_clean", "raw_noisy", "kf_clean", "kf_noisy", "extra_raw_clean", "extra_raw_noisy", "extra_kf_clean", "extra_kf_noisy", "along", "across", "origin", "accel")}
            for path in paths:
                for noisy, tag in ((False, "clean"), (True, "noisy")):
                    others = [c for c in here if c != cid]
                    at = [k0 - spans[c][0] for c in others]
                    raw, pos, vel, _, _ = views[cid, noisy]
                    if others:
                        opos, ovel, oraw, orough = (np.array([views[c, noisy][m][j] for c, j in zip(others, at)]) for m in (1, 2, 0, 4))
                    else:
                        opos = ovel = oraw = orough = np.zeros((0, 2))
                    seq, extra, s_raw = describe(path, raw[past], None, length, oraw, orough)
                    row[f"raw_{tag}"].append(seq)
                    row[f"extra_raw_{tag}"].append(extra)
                    seq, extra, s_kf = describe(path, pos[past], vel[past], length, opos, ovel)
                    row[f"kf_{tag}"].append(seq)
                    row[f"extra_kf_{tag}"].append(extra)
                s_now = project(path, true[i][None])[0][0]
                s_true, d_true, _ = project(path, goal, s_now, 10, 90)
                row["along"].append(s_true)
                row["across"].append(d_true)
                row["origin"].append([s_raw, s_kf])  # measured under noise; clean ones follow from `along0`
                h = float(np.interp(s_kf, path.s, path.heading))
                a = views[cid, True][3][i]
                row["accel"].append([a[0] * np.cos(h) + a[1] * np.sin(h), s_now])
            m = len(paths)
            across = np.abs(np.array(row["across"]))
            right = int((np.where(valid, np.minimum(across, 20), 0)).sum(1).argmin())
            for key, vals in row.items():
                vals = np.array(vals, np.float32)
                keep[key].append(np.concatenate([vals, np.zeros((WAYS - m, *vals.shape[1:]), np.float32)]))
            keep["mask"].append(np.arange(WAYS) < m)
            keep["valid"].append(valid)
            keep["right"].append(right)
            kf_pos, kf_vel = views[cid, True][1][i], views[cid, True][2][i]
            keep["straight"].append(np.concatenate([kf_pos, kf_vel, views[cid, True][0][i], true[i], (true[i] - true[max(i - 1, 0)]) * 10]).astype(np.float32))
            keep["true"].append(goal.astype(np.float32))
            keep["road"].append(seed)
    return {k: np.array(v) for k, v in keep.items()} if keep["road"] else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--roads", type=int, nargs=2, default=(1000, 1200))
    p.add_argument("--per-scenario", type=int, default=0, help="use only this many roads of each scenario")
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--out", type=File, required=True)
    a = p.parse_args()
    kinds, start = ("heavy", "flow", "two_lanes", "long", "accidents"), time.time()
    seeds = np.arange(*a.roads)
    jobs = []
    for j, kind in enumerate(kinds):
        mine = seeds[j::len(kinds)] if not a.per_scenario else np.random.default_rng(j).permutation(seeds)[: a.per_scenario]
        jobs += [(kind, [int(x) for x in part], 100 * j + i) for i, part in enumerate(np.array_split(mine, 4)) if len(part)]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
        parts = list(pool.map(collect, jobs))
    data = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **data)
    print(f"{len(data['road'])} examples from {len(set(data['road']))} roads in {time.time() - start:.0f} s, ways per car {data['mask'].sum(1).mean():.2f}")


if __name__ == "__main__":
    main()
