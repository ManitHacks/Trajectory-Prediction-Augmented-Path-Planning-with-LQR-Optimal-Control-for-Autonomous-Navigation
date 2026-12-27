"""Score every predictor on the same traffic, while the rule-based planner drives. Training roads only."""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from cmdrive.eval_city import clear_start, scenario
from cmdrive.planner import Params
from trajectory_lqr.predictors import PREDICTORS

AT = np.array([3, 11, 19])  # 1, 3 and 5 s


def run(job):
    kind, seeds, seconds = job
    env, rows, start = scenario(kind, "train"), [], time.time()
    for seed in seeds:
        if time.time() - start > seconds:
            break
        env.reset(seed=seed)
        clear_start(env)
        planners = {k: cls(env, Params()) for k, cls in PREDICTORS.items()}
        for p in planners.values():
            p.reset()
        driver, tracks, asked, k, done = planners["rules"], {}, [], 0, False
        while not done and k < 600:
            for c in env.engine.traffic_manager.vehicles:
                tracks.setdefault(c.id, {})[k] = np.array(c.position, float)
            action = driver.act()
            if k % 10 == 0:
                for name, p in planners.items():
                    p.m = driver.m
                    for t in p.things():
                        if t.lane is not None and t.speed > 0.5:
                            asked.append((name, t.car.id, k, [f[0][AT] for f in p.predict(t)]))
            _, _, term, trunc, _ = env.step(action)
            done, k = term or trunc, k + 1
        for name, cid, k0, futures in asked:
            if all(k0 + n in tracks[cid] for n in (10, 30, 50)):
                true = np.array([tracks[cid][k0 + n] for n in (10, 30, 50)])
                e = np.array([np.hypot(*(f - true).T) for f in futures])
                rows.append((name, *e[0], *e.min(0)))
    env.close()
    return rows


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--seconds", type=float, default=35)
    a = a.parse_args()
    jobs = [(k, list(range(1100 + 10 * i, 1110 + 10 * i)), a.seconds) for i, k in enumerate(("heavy", "flow", "two_lanes", "long"))]
    with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as pool:
        rows = [r for part in pool.map(run, jobs) for r in part]
    for name in PREDICTORS:
        e = np.array([r[1:] for r in rows if r[0] == name])
        print(f"{name:13s} n={len(e)}  median 1/3/5 s {np.round(np.median(e[:, :3], 0), 2)}  RMSE {np.round(np.sqrt((e[:, :3] ** 2).mean(0)), 2)}"
              f"  best guess: median {np.round(np.median(e[:, 3:], 0), 2)}")
