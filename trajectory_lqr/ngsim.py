"""Real motorway traffic (NGSIM US-101 and I-80), turned into the same examples the LSTMs use in the simulator.

Data: U.S. Department of Transportation Federal Highway Administration (2016), Next Generation Simulation (NGSIM)
Vehicle Trajectories and Supporting Data, http://doi.org/10.21949/1504477, CC BY-SA 3.0.

Split as in most published work: within each of the six 15-minute recordings, the first 70% of cars by number train, the
next 10% are for choices, the last 20% test. A car needs 3 s of history; the 5 s ahead are scored as far as it stays in view.

Steps: pack (csv to one file per recording), kalman (choose and score the filter), examples (LSTM training and test sets), then
trajectory_lqr.lstm on them, then score.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from trajectory_lqr.kalman import Kalman
from trajectory_lqr.tracks import AHEAD, FILTER, GAP, MISSED, NOISE, PAST, SCALE

HOME, RESULTS = Path("runs/ngsim"), Path("trajectory_lqr/results/ngsim")
FOOT = 0.3048
WAYS = 3  # stay, one lane left, one lane right
SEE = 100.0  # m, how far neighbours are noticed
ROWS = {"us-101": 4802933, "i-80": 4566387}  # what the publisher's own count gives, to prove the download is complete


# ---------------------------------------------------------------- pack

def pack():
    summary = []
    for site, expected in ROWS.items():
        parts = []
        for f in sorted((HOME / "raw").glob(f"{site}_*.csv")):
            with open(f) as h:
                head = next(csv.reader(h))
                if sum(1 for _ in h) == 0:
                    continue
            parts.append(np.loadtxt(f, delimiter=",", skiprows=1, quotechar='"', usecols=[head.index(c) for c in ("vehicle_id", "frame_id", "global_time", "local_x", "local_y", "v_length", "v_class", "lane_id")], ndmin=2))
        a = np.concatenate(parts)
        assert len(a) == expected, f"{site}: {len(a)} rows, expected {expected}"
        unique = np.unique(a, axis=0)
        # video time minus frame number is fixed within a recording, and car numbers start again in the next one
        began = np.round((unique[:, 2] - unique[:, 1] * 100) / 60000)
        for j, b in enumerate(np.unique(began)):
            r = unique[began == b]
            r = r[np.lexsort((r[:, 1], r[:, 0]))]
            same = (np.diff(r[:, 0]) == 0) & (np.diff(r[:, 1]) == 0)
            cut = np.flatnonzero((np.diff(r[:, 0]) != 0) | (np.diff(r[:, 1]) > 1)) + 1  # a new car, or a gap in one
            start = np.r_[0, cut]
            np.savez(HOME / f"{site}_{j}.npz", car=r[start, 0].astype(int), first=r[start, 1].astype(int), size=np.diff(np.r_[start, len(r)]),
                     xy=(r[:, [4, 3]] * FOOT).astype(np.float32), length=(r[start, 5] * FOOT).astype(np.float32), truck=(r[start, 6] == 3), lane=r[:, 7].astype(np.int8))
            step = np.hypot(*np.diff(r[:, [4, 3]] * FOOT, axis=0).T)[np.diff(r[:, 0]) == 0]
            summary.append(dict(recording=f"{site}_{j}", rows=len(r), cars=len(np.unique(r[:, 0])), pieces=len(start), repeated_frames=int(same.sum()),
                                minutes=round(float(np.ptp(r[:, 1])) / 600, 1), mean_kmh=round(float(step.mean()) * 36, 1), jumps_over_5m=int((step > 5).sum())))
            print(summary[-1])
        print(site, "rows", len(a), "exact repeats dropped", len(a) - len(unique))
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "data.json").write_text(json.dumps(summary, indent=1) + "\n")


def recordings():
    return sorted(HOME.glob("us-101_*.npz")) + sorted(HOME.glob("i-80_*.npz"))


class Recording:
    """All cars of one recording as (cars, steps) tables; steps count from each car's first frame."""

    def __init__(self, f):
        d = np.load(f)
        self.name, self.size, self.first, self.length, self.truck = f.stem, d["size"], d["first"], d["length"], d["truck"]
        n, start = len(self.size), np.r_[0, np.cumsum(d["size"])[:-1]]
        self.xy = np.full((n, self.size.max(), 2), np.nan, np.float32)  # along the road, across to the right
        self.lane = np.zeros(self.xy.shape[:2], np.int8)
        xy, lane = d["xy"], d["lane"]
        for i, (s, m) in enumerate(zip(start, self.size)):
            self.xy[i, :m], self.lane[i, :m] = xy[s:s + m], lane[s:s + m]
        # by order of number, not by its size: a few vehicles have numbers far above the rest
        cars, order = np.unique(d["car"], return_inverse=True)
        self.part = np.digitize(order / len(cars), (0.7, 0.8))  # train, choose, test
        # lane centres: the middle car position in every 20 m of every lane
        self.grid = np.arange(0, np.nanmax(self.xy[..., 0]) + 20, 20)
        count = np.zeros((10, len(self.grid)), int)
        self.centre = np.full((10, len(self.grid)), np.nan)
        cell = (xy[:, 0] / 20).astype(int).clip(0)
        for l in range(1, 9):
            for g in range(len(self.grid)):
                x = xy[(lane == l) & (cell == g), 1]
                count[l, g] = len(x)
                if len(x) > 50:
                    self.centre[l, g] = np.median(x)
        self.mid = self.grid + 10
        known = ~np.isnan(self.centre)
        for l in range(1, 9):
            if known[l].any():
                self.centre[l] = np.interp(self.mid, self.mid[known[l]], self.centre[l, known[l]])
        # a lane can be taken if it exists here or within the next 60 m, and ends where it is last seen
        self.exists = np.array([[known[l, g:g + 4].any() for g in range(len(self.grid))] for l in range(10)])
        self.end = np.array([self.mid[k].max() + 10 if k.any() else 0 for k in known])

    def across(self, lane, xy):
        """Offset to the left of a lane's centre."""
        g = np.clip(xy[..., 0] / 20 - 0.5, 0, len(self.grid) - 1.001)
        i, lane = np.nan_to_num(g).astype(int), np.broadcast_to(lane, g.shape)
        f = g - i
        return self.centre[lane, i] * (1 - f) + self.centre[lane, i + 1] * f - xy[..., 1]


# ---------------------------------------------------------------- Kalman filter

def smooth(seen, kf):
    """Filter many cars at once. seen: (cars, steps, 2), NaN where lost. Returns the states (cars, steps, 2, order) and surprise."""
    x, P0 = kf.start(np.nan_to_num(seen[:, 0]).astype(float))
    P = np.repeat(P0[None], len(seen), 0)
    out = np.zeros((*seen.shape, kf.order), np.float32)
    out[:, 0] = x
    total = np.zeros(2)
    for k in range(1, seen.shape[1]):
        x, P = x @ kf.A.T, kf.A @ P @ kf.A.T + kf.Q
        ok = ~np.isnan(seen[:, k, 0])
        S = P[:, 0, 0] + kf.r2
        K = P[:, :, 0] / S[:, None]
        miss = np.where(ok[:, None], np.nan_to_num(seen[:, k]) - x[..., 0], 0)
        if k > 20 and ok.any():
            total += (miss[ok] ** 2 / S[ok, None]).sum(), 2 * ok.sum()
        x = x + miss[..., None] * K[:, None]
        P = np.where(ok[:, None, None], P - K[:, :, None] * P[:, None, 0], P)
        out[:, k] = x
    return out, float(total[0] / total[1])


def forecast_errors(rec, part, kf, seen=None):
    """Straight-line forecasts from the filter at 1..5 s, once a second per car, plus its speed error.

    The reference speed is the distance covered from half a second before to half a second after, which the filter cannot see."""
    who = np.flatnonzero(rec.part == part)
    true = rec.xy[who]
    x, surprise = smooth(true if seen is None else seen[who], kf)
    F = np.linalg.matrix_power
    e, v = [], []
    for k in range(30, true.shape[1] - 5, 10):
        live = rec.size[who] > k + 5
        if not live.any():
            continue
        now = x[live, k]
        v.append(now[..., 1] - (true[live, k + 5] - true[live, k - 5]))
        row = []
        for t in range(1, 6):
            goal = true[live, k + 10 * t] if k + 10 * t < true.shape[1] else np.full((live.sum(), 2), np.nan)
            row.append(np.hypot(*((now @ F(kf.A, 10 * t).T)[..., 0] - goal).T))
        e.append(np.array(row).T)
    return np.concatenate(e), np.concatenate(v), surprise


def summarise(e):
    return dict(rmse=[round(float(np.sqrt(np.nanmean(e[:, i] ** 2))), 2) for i in range(5)], median=[round(float(np.nanmedian(e[:, i])), 2) for i in range(5)])


def kalman():
    recs, rows = [Recording(f) for f in recordings()], []

    noisy = [sensor(r, np.random.default_rng(100 + i)) for i, r in enumerate(recs)]

    def run(part, kf, seen=None):
        got = [forecast_errors(r, part, kf, seen and seen[i]) for i, r in enumerate(recs)]
        v = np.concatenate([g[1] for g in got])
        return dict(**summarise(np.concatenate([g[0] for g in got])), speed_error=round(float(np.sqrt((v**2).sum(-1).mean())), 3), surprise=round(float(np.mean([g[2] for g in got])), 2))

    for order, qs in ((2, (0.25, 0.5, 1, 2, 4)), (3, (0.5, 1, 2, 4, 8))):
        for q in qs:
            for r in (0.05, 0.15, 0.4):
                rows.append(dict(order=order, q=q, r=r, **run(1, Kalman(order, q=q, r=r))))
                print(rows[-1], flush=True)
    faulty = []
    for order, qs in ((2, (0.5, 1, 1.5, 2, 3)), (3, (0.5, 1, 2, 4))):
        for q in qs:
            faulty.append(dict(order=order, q=q, r=NOISE, **run(1, Kalman(order, q=q, r=NOISE), noisy)))
            print("with noise", faulty[-1], flush=True)
    speed = min(rows, key=lambda r: r["speed_error"])
    ahead = min(rows, key=lambda r: r["rmse"][4])
    out = dict(choosing=rows, chosen_for_speed={k: speed[k] for k in ("order", "q", "r")}, chosen_for_forecast={k: ahead[k] for k in ("order", "q", "r")},
               choosing_with_noise=faulty, chosen_with_noise={k: min(faulty, key=lambda r: r["speed_error"])[k] for k in ("order", "q", "r")}, test={})
    for name in ("chosen_for_speed", "chosen_for_forecast"):
        out["test"][name] = run(2, Kalman(**out[name]))
        print("TEST", name, out[name], out["test"][name])
    out["test"]["with_noise"] = run(2, Kalman(**out["chosen_with_noise"]), noisy)
    print("TEST with noise", out["chosen_with_noise"], out["test"]["with_noise"])
    out["test"]["simulator_filter"] = run(2, Kalman(**FILTER))
    print("TEST the simulator's filter", FILTER, out["test"]["simulator_filter"])
    (RESULTS / "kalman.json").write_text(json.dumps(out, indent=1) + "\n")


# ---------------------------------------------------------------- examples for the LSTMs

def sensor(rec, rng):
    """The recorded positions with the simulator's sensing faults added: 0.15 m of noise and 5% of sightings lost."""
    seen = rec.xy + rng.normal(0, NOISE, rec.xy.shape).astype(np.float32)
    lost = rng.random(seen.shape[:2]) < MISSED
    lost[:, 0] = False
    seen[lost] = np.nan
    return seen


def views(rec, rng, noisy):
    """What is known about every car at every step: raw positions and speeds, filtered positions, speeds and accelerations."""
    seen = sensor(rec, rng) if noisy else rec.xy
    kf = Kalman(**json.loads((RESULTS / "kalman.json").read_text())["chosen_with_noise" if noisy else "chosen_for_speed"])
    raw = seen.copy()
    for k in range(1, raw.shape[1]):  # a lost sighting repeats the last one
        gone = np.isnan(raw[:, k, 0])
        raw[gone, k] = raw[gone, k - 1]
    x, _ = smooth(seen, kf)
    rough = np.zeros_like(raw)
    rough[:, 5:] = (raw[:, 5:] - raw[:, :-5]) * 2
    if kf.order == 3:
        accel = x[..., 0, 2]
    else:  # change of speed over the last half second
        accel = np.zeros(x.shape[:2], np.float32)
        accel[:, 5:] = (x[:, 5:, 0, 1] - x[:, :-5, 0, 1]) * 2
    return dict(raw=(raw, rough), kf=(x[..., 0], x[..., 1]), accel=accel)


def features(rec, at, past, speed, own_speed, now, lanes, who, exists):
    """Same layout as tracks.describe, for all cars in one frame. past (C, PAST, 2), now and speed (C, 2) for every car present."""
    C = len(who)
    seq, extra = np.zeros((C, WAYS, PAST, 4), np.float32), np.zeros((C, WAYS, 14), np.float32)
    gap = now[None, :, 0] - now[:, None, 0]
    beside = np.stack([np.abs(rec.across(l, now)) < 1.9 for l in range(10)])  # (lane, other)
    if own_speed is None:
        own_speed = np.gradient(past, GAP / 10, axis=1)
    for w in range(WAYS):
        l = lanes[:, w]
        d = rec.across(l[:, None], past)
        seq[:, w] = np.stack([past[..., 0] - now[:, None, 0], d, own_speed[..., 0], -own_speed[..., 1]], -1) / SCALE
        on = beside[l]
        front = np.where(on & (gap > 0.5) & (gap < SEE), gap, np.inf)
        order = np.argsort(front, 1)[:, :2]
        for k in range(min(2, C)):
            j = order[:, k]
            g = front[np.arange(C), j]
            some = np.isfinite(g)
            extra[:, w, 2 * k] = np.where(some, g, SEE) / 50
            extra[:, w, 2 * k + 1] = np.where(some, speed[j, 0], speed[:, 0]) / 8
        rear = np.where(on & (gap < -0.5) & (gap > -SEE), -gap, np.inf)
        j = rear.argmin(1)
        g = rear[np.arange(C), j]
        extra[:, w, 4] = np.where(np.isfinite(g), g, SEE) / 50
        extra[:, w, 5] = np.where(np.isfinite(g), speed[j, 0], speed[:, 0]) / 8
        extra[:, w, 6] = rec.length[who] / 5
        # the simulator's seven slots for bends are free here, because these roads are straight
        flow = on & (gap > 0) & (gap < SEE)
        extra[:, w, 7] = np.where(flow.any(1), (flow * speed[None, :, 0]).sum(1) / np.maximum(flow.sum(1), 1), speed[:, 0]) / 8
        extra[:, w, 8] = flow.sum(1) / 5
        extra[:, w, 9] = rec.truck[who]
        extra[:, w, 10] = w == 0
        extra[:, w, 11] = np.minimum(rec.end[l] - now[:, 0], 200) / 100
        extra[:, w, 12] = l >= 6
    return np.where(exists[..., None, None], np.nan_to_num(seq), 0), np.where(exists[..., None], np.nan_to_num(extra), 0)


def examples(rec, seed, every=3):
    """One example per car per second for choosing and testing; one every `every` seconds for training."""
    rng = np.random.default_rng(seed)
    seen = {tag: views(rec, rng, tag == "noisy") for tag in ("clean", "noisy")}
    back, ahead = -np.arange(PAST)[::-1] * GAP, (AHEAD * 10).astype(int)
    keep = {}
    for frame in range(int(rec.first.min()), int((rec.first + rec.size).max()), 10):
        who = np.flatnonzero((rec.first <= frame) & (frame < rec.first + rec.size))
        if not len(who):
            continue
        i = frame - rec.first[who]
        use = (i >= 30) & (i + 5 < rec.size[who]) & ((rec.part[who] > 0) | ((frame // 10 + who) % every == 0))
        if not use.any():
            continue
        lane = rec.lane[who, i].astype(int)
        lanes = np.stack([lane, lane - 1, lane + 1], 1)
        true = rec.xy[who, i]
        cell = np.clip(true[:, 0] / 20, 0, len(rec.grid) - 1).astype(int)
        exists = rec.exists[np.clip(lanes, 0, 9), cell[:, None]] & (lanes > 0)
        exists[:, 0] = True
        lanes = np.where(exists, lanes, lane[:, None])
        steps = i[:, None] + ahead
        valid = (steps < rec.size[who][:, None]) & (AHEAD <= 5)
        goal = rec.xy[who[:, None], np.minimum(steps, rec.size[who][:, None] - 1)]
        across = np.stack([rec.across(lanes[:, [w]], goal) for w in range(WAYS)], 1)
        last = np.maximum(valid.sum(1) - 1, 0)
        final = np.where(exists, np.abs(across[np.arange(len(who)), :, last]), np.inf)
        past = np.clip(i[:, None] + back, 0, None)
        row = dict(mask=exists, valid=valid, right=final.argmin(1), across=across.astype(np.float32),
                   along=np.repeat((goal[..., 0] - true[:, None, 0])[:, None], WAYS, 1).astype(np.float32),
                   part=rec.part[who], road=np.full(len(who), seed), now=true, goal=goal)
        origin, accel = np.zeros((len(who), WAYS, 2), np.float32), np.zeros((len(who), WAYS, 2), np.float32)
        for tag, s in seen.items():
            for h in ("raw", "kf"):
                pos, vel = s[h]
                here, v = pos[who, i], vel[who, i]
                own = None if h == "raw" else vel[who[:, None], past]
                row[f"{h}_{tag}"], row[f"extra_{h}_{tag}"] = features(rec, i, pos[who[:, None], past], v, own, here, lanes, who, exists)
                if tag == "noisy":
                    origin[..., int(h == "kf")] = (here[:, 0] - true[:, 0])[:, None]
        accel[..., 0] = seen["noisy"]["accel"][who, i][:, None]
        row["origin"], row["accel"] = origin, accel
        for k, x in row.items():
            keep.setdefault(k, []).append(x[use])
    return {k: np.concatenate(x) for k, x in keep.items()}


def build(job):
    f, seed = job
    d = examples(Recording(f), seed)
    for p, name in enumerate(("train", "choose", "test")):
        np.savez(HOME / f"part_{name}_{seed}.npz", **{k: v[d["part"] == p] for k, v in d.items()})
    return f.stem, len(d["part"])


def make_examples():
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    jobs = [(f, s) for s, f in enumerate(recordings())]
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as pool:
        for r in pool.map(build, jobs):
            print(*r, flush=True)
    for name in ("train", "choose", "test"):
        files = [HOME / f"part_{name}_{s}.npz" for _, s in jobs]
        parts = [np.load(f) for f in files]
        data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files}
        np.savez(HOME / f"{name}.npz", **data)
        several = data["mask"].sum(1) > 1
        print(name, len(data["part"]), "examples; end up in another lane", round(float((data["right"] != 0).mean()), 3), "; 5 s in view", round(float(data["valid"][:, 9].mean()), 3), "; with a choice of lane", round(float(several.mean()), 3))
        for f in files:
            f.unlink()


# ---------------------------------------------------------------- scores

def kalman_errors(d, tag, on=None):
    """The filter's constant-speed forecast on exactly the LSTMs' test examples, straight on or staying in lane."""
    from trajectory_lqr.lstm import AT
    t, now = AHEAD[AT], d[f"kf_{tag}"][:, 0, -1] * SCALE
    start = d["origin"][:, 0, 1] if tag == "noisy" else np.zeros(len(now))
    ok, out = d["valid"][:, AT], {}
    for name, across in (("straight on", now[:, 1:2] + now[:, 3:4] * t), ("stay in lane", now[:, 1:2] * np.exp(-t / 1.5))):
        e = np.hypot(d["along"][:, 0, AT] - start[:, None] - now[:, 2:3] * t, d["across"][:, 0, AT] - across)
        use = ok if on is None else ok & on[:, None]
        out[name] = dict(rmse=[round(float(np.sqrt((e[use[:, i], i] ** 2).mean())), 2) for i in range(3)], median=[round(float(np.median(e[use[:, i], i])), 2) for i in range(3)])
    return out


def score():
    """Kalman-only forecasts, every trained LSTM recording by recording, and training on one motorway to test on the other."""
    from trajectory_lqr.lstm import MODELS, fit, load, restore, scores
    out, f = {}, HOME / "test.npz"
    z = np.load(f)
    d = {k: z[k] for k in ("valid", "along", "across", "origin", "road", "kf_clean", "kf_noisy")}
    out["kalman"] = {tag: kalman_errors(d, tag) for tag in ("clean", "noisy")}
    print(json.dumps(out["kalman"], indent=1), flush=True)
    names = [r.stem for r in recordings()]
    out["by_recording"] = []
    for tag in ("clean", "noisy"):
        for m, (history, _) in MODELS.items():
            data = load(f, history, tag == "noisy")
            for s in range(3):
                model, _ = restore(HOME / f"{m}_{tag}_s{s}.pt")
                model = model.to("mps")
                row = [scores(model, {k: v[d["road"] == j] for k, v in data.items()})["rmse"] for j in range(6)]
                out["by_recording"].append(dict(model=m, input=tag, seed=s, rmse=dict(zip(names, row))))
            print(tag, m, "5 s RMSE by recording, last run", [r[2] for r in row], flush=True)
    out["other_motorway"] = []
    for train, test, site in (((0, 3), (3, 6), "i-80"), ((3, 6), (0, 3), "us-101")):
        on = (d["road"] >= test[0]) & (d["road"] < test[1])
        out["other_motorway"].append(dict(tested_on=site, kalman=kalman_errors(d, "clean", on)["straight on"],
                                          **{m: fit(m, False, 0, HOME / "train.npz", f, 15, HOME / f"unseen_{site}", roads=(train, test)) for m in ("lstm", "filter_first")}))
    (RESULTS / "scores.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("step", choices=("pack", "kalman", "examples", "score"))
    dict(pack=pack, kalman=kalman, examples=make_examples, score=score)[p.parse_args().step]()
