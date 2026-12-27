"""Compare steering methods on empty roads, at three speeds, with a normal and a disturbed car."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from cmdrive.envs import make_env
from cmdrive.planner import Params, Planner
from trajectory_lqr.steering import STEERING, with_steering

CARS = {"normal": {}, "heavy": dict(mass=1.5), "slippery": dict(grip=0.5), "late": dict(late=2), "noisy": dict(noise=True)}
# offset and heading error, and how fast the steering wheel angle moves
TUNING = {
    "rule": [dict(gain=g) for g in (0.4, 0.6, 0.8, 1.1, 1.5)],
    "pure_pursuit": [dict(seconds=t, least=m) for t in (0.3, 0.5, 0.8) for m in (2.5, 4.0)],
    "lqr": [dict(side=q, turn=t, effort=r) for q in (0.3, 1.0) for t in (0.3, 3.0) for r in (3.0, 20.0)],
}


def drive(job):
    name, options, kmh, car, seeds = job
    env, rows, change = make_env("train", traffic_density=0.0, horizon=1500), [], CARS[car]
    try:
        for seed in seeds:
            env.reset(seed=seed)
            me, rng = env.agent, np.random.default_rng(seed)
            me.body.setMass(1100.0 * change.get("mass", 1.0))
            for i in range(4):  # me.wheels must not be used: those handles go stale and writing to them corrupts memory
                me.system.getWheel(i).setFrictionSlip(change.get("grip", 0.9))
            error = (lambda: rng.normal(0, 0.05)) if change.get("noise") else None  # a good positioning system
            planner = with_steering(Planner(env, Params(max_kmh=kmh, lateral_accel=1.8 if kmh <= 30 else 4.0)), STEERING[name](**options), error)
            planner.reset()
            planner.steering.reset()
            waiting, off, angle, speed, done = [0.0] * change.get("late", 0), [], [], [], False
            while not done:
                action = planner.act()
                waiting.append(action[0])
                action[0] = waiting.pop(0)
                _, _, term, trunc, info = env.step(action)
                path = planner.paths[planner.m.lane]  # planned lane changes move the target, so they are not errors
                off.append(path.locate(me.position, planner.m.s[planner.m.lane])[1] - planner.m.offset)
                angle.append(action[0] * me.max_steering)
                speed.append(me.speed)
                done = term or trunc
            off, angle, speed = np.array(off[10:]), np.array(angle[10:]), np.array(speed[10:])
            rate = np.diff(angle) / 0.1
            rows.append(dict(seed=seed, steering=name, kmh=kmh, car=car, offset_rms=float(np.sqrt((off**2).mean())), offset_max=float(np.abs(off).max()),
                             wheel_rate=float(np.sqrt((rate**2).mean())), sideways_jerk=float(np.sqrt(((speed[1:] ** 2 * np.radians(rate) / 2.469) ** 2).mean())),
                             speed_kmh=float(speed.mean() * 3.6), arrived=bool(info["arrive_dest"])))
    finally:
        env.close()
    return rows


def table(rows, keys):
    out = {}
    for r in rows:
        out.setdefault(tuple(r[k] for k in keys), []).append(r)
    return {k: {m: float(np.mean([r[m] for r in v])) for m in ("offset_rms", "offset_max", "wheel_rate", "sideways_jerk", "speed_kmh", "arrived")} for k, v in out.items()}


def cost(r):
    """One number for tuning, the same for every method: 10 cm of offset counts as much as 1 m/s^3 of sideways jerk."""
    return r["offset_rms"] / 0.1 + r["sideways_jerk"] / 1.0 + 20 * (1 - r["arrived"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("what", choices=("tune", "compare"))
    p.add_argument("--roads", type=int, default=20)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--out", type=Path, default=Path("trajectory_lqr/results/phase3"))
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
        if a.what == "tune":
            jobs = [(n, o, kmh, "normal", range(1000, 1000 + a.roads)) for n, os in TUNING.items() for o in os for kmh in (30, 60, 80)]
            best = {}
            for (n, o, *_), rows in zip(jobs, pool.map(drive, jobs)):
                best.setdefault((n, json.dumps(o)), []).extend(rows)
            chosen = {}
            for (n, o), rows in best.items():
                c = float(np.mean([cost(r) for r in rows]))
                t = table(rows, ("steering",))[(n,)]
                print(f"{n:13s} {o:45s} cost {c:.2f}  offset {t['offset_rms']:.3f}  jerk {t['sideways_jerk']:.2f}  arrived {t['arrived']:.2f}")
                if n not in chosen or c < chosen[n][0]:
                    chosen[n] = (c, json.loads(o))
            (a.out / "tuned.json").write_text(json.dumps({n: o for n, (_, o) in chosen.items()}, indent=1) + "\n")
            print("chosen", chosen)
        else:
            tuned = json.loads((a.out / "tuned.json").read_text())
            tuned["lqr_filter"] = dict(tuned["lqr"], trust=0.2)  # Kalman gain for 5 cm position error and small model error
            jobs = [(n, o, kmh, car, range(1150, 1150 + a.roads)) for car in CARS for kmh in (30, 60) for n, o in tuned.items()]
            rows = [r for part in pool.map(drive, jobs) for r in part]
            (a.out / "steering.json").write_text(json.dumps(dict(tuned=tuned, drives=rows), indent=1) + "\n")
            for k, t in table(rows, ("car", "kmh", "steering")).items():
                print(f"{k[0]:9s} {k[1]:3d} km/h {k[2]:13s} offset {t['offset_rms']:.3f} m (max {t['offset_max']:.2f})  sideways jerk {t['sideways_jerk']:.2f}  arrived {t['arrived']:.0%}  mean speed {t['speed_kmh']:.0f}")


if __name__ == "__main__":
    main()
