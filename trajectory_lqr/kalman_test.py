"""Phase 1: choose the Kalman filter on some training roads, then score it on others."""
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from cmdrive.planner import Params
from trajectory_lqr.kalman import Kalman
from trajectory_lqr.tracks import MISSED, NOISE, fill, rough_speed, sense


def record(job):
    kind, seeds = job
    from cmdrive.eval_city import clear_start, scenario
    from trajectory_lqr.predictors import SeeingPlanner
    env, out = scenario(kind, "train"), []
    planner = SeeingPlanner(env, Params())
    for seed in seeds:
        env.reset(seed=seed)
        clear_start(env)
        planner.reset()
        tracks, done, k = {}, False, 0
        while not done and k < 400:
            for c in env.engine.traffic_manager.traffic_vehicles:
                tracks.setdefault(c.id, []).append((k, *c.position, *c.velocity))
            _, _, a, b, _ = env.step(planner.act())
            done, k = a or b, k + 1
        out += [np.array(t, float) for t in tracks.values() if len(t) >= 90]
    env.close()
    return out


def windows(tracks):
    """Pieces of 90 steps: 40 to settle, 50 (5 s) to forecast. Cars standing still throughout are left out."""
    cut = [t[i:i + 90] for t in tracks for i in range(0, len(t) - 89, 30)]
    cut = [w for w in cut if np.ptp(w[:, 0]) == 89 and np.hypot(*w[39, 3:5]) > 0.5]
    return np.array([w[:, 1:3] for w in cut]), np.array([w[:, 3:5] for w in cut])


def score(kf, xy, v, rng):
    seen = np.array([sense(t[:40], rng, True) for t in xy])
    x, _ = kf.start(seen[:, 0])
    P = np.repeat(kf.start(np.zeros(2))[1][None], len(xy), 0)
    surprise = []
    for k in range(1, 40):  # each car has its own covariance, because each misses different sightings
        x, P = x @ kf.A.T, kf.A @ P @ kf.A.T + kf.Q
        ok = ~np.isnan(seen[:, k, 0])
        S = P[:, 0, 0] + kf.r2
        K = P[:, :, 0] / S[:, None]
        miss = np.where(ok[:, None], np.nan_to_num(seen[:, k]) - x[..., 0], 0)
        if k >= 15:
            surprise.append((miss[ok] ** 2 / S[ok, None]).mean())
        x = x + miss[..., None] * K[:, None]
        P = np.where(ok[:, None, None], P - K[:, :, None] * P[:, None, 0], P)
    raw = np.array([fill(s) for s in seen])
    rough, one = np.array([rough_speed(r)[-1] for r in raw]), (raw[:, -1] - raw[:, -2]) * 10
    ahead, _ = kf.forecast(x, P[0], [1, 3, 5])
    e = np.hypot(*(ahead - xy[:, [49, 69, 89]]).transpose(2, 0, 1))
    rms = lambda d: round(float(np.sqrt((d ** 2).sum(-1).mean())), 3)
    return dict(speed_error=rms(x[..., 1] - v[:, 39]), speed_error_differences_over_half_second=rms(rough - v[:, 39]), speed_error_last_two_sightings=rms(one - v[:, 39]),
                position_error=rms(x[..., 0] - xy[:, 39]), position_error_raw=rms(raw[:, -1] - xy[:, 39]), surprise=round(float(np.mean(surprise)), 2),
                forecast_rmse=[round(float(np.sqrt((e[:, i] ** 2).mean())), 2) for i in range(3)], forecast_median=[round(float(np.median(e[:, i])), 2) for i in range(3)])


def main():
    kinds = ("heavy", "flow", "two_lanes")
    with ProcessPoolExecutor(3, mp_context=get_context("spawn")) as pool:
        tune = [t for p in pool.map(record, [(k, range(1000 + 5 * i, 1005 + 5 * i)) for i, k in enumerate(kinds)]) for t in p]
        test = [t for p in pool.map(record, [(k, range(1100 + 5 * i, 1105 + 5 * i)) for i, k in enumerate(kinds)]) for t in p]
    a, b, best, rows = windows(tune), windows(test), {}, []
    for order, qs in ((2, (0.5, 1, 1.5, 2, 3, 4)), (3, (1, 2, 4, 6, 9, 14))):
        for q in qs:
            r = score(Kalman(order, q=q, r=NOISE), *a, np.random.default_rng(0))
            rows.append(dict(order=order, q=q, **r))
            print("constant speed       " if order == 2 else "constant acceleration", "q", q, "speed error", r["speed_error"], "surprise", r["surprise"], "forecast", r["forecast_rmse"])
            if order not in best or r["speed_error"] < best[order][0]:
                best[order] = r["speed_error"], q
    out = dict(noise_m=NOISE, missed=MISSED, tuning_windows=len(a[0]), test_windows=len(b[0]), tuning=rows, test={})
    for order, (_, q) in best.items():
        out["test"][f"order{order}_q{q}"] = r = score(Kalman(order, q=q, r=NOISE), *b, np.random.default_rng(1))
        print("TEST order", order, "q", q, json.dumps(r))
    f = Path("trajectory_lqr/results/phase1/kalman.json")
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
