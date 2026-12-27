"""Drive the same roads with different predictors and compare safety, comfort and progress."""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from cmdrive.envs import OUTCOMES, make_env
from cmdrive.eval_city import SCENARIOS, blur, clear_start, describe_crash, scenario
from cmdrive.evaluate import wilson
from cmdrive.planner import Params, circles
from trajectory_lqr.learned import LEARNED, Learned
from trajectory_lqr.predictors import PREDICTORS
from trajectory_lqr.steering import STEERING, with_steering

ALL = PREDICTORS | LEARNED
TUNED = Path("trajectory_lqr/results/phase3/tuned.json")

HARD = ("heavy", "accidents", "two_lanes", "long")  # light and flowing traffic are already at 96-98%


HARDER = {  # traffic that never stops coming, added because better prediction made no difference in the scenarios above
    "junctions": dict(traffic_density=0.25, traffic_mode="respawn", map="XTX"),
    "dense_flow": dict(traffic_density=0.4, traffic_mode="respawn"),
    "fast_junctions": dict(traffic_density=0.2, traffic_mode="respawn", map="XTX"),  # other cars drive at 50 km/h instead of 30
}


def make(kind, split):
    """Training roads, or `final`: roads 2000-2099, which nothing in this project was tuned on."""
    from metadrive.policy.idm_policy import IDMPolicy
    IDMPolicy.NORMAL_SPEED = 50 if kind.startswith("fast") else 30
    roads = dict(start_seed=2000, num_scenarios=100) if split == "final" else {}
    if kind in HARDER:
        return make_env("train", **dict(horizon=1500) | HARDER[kind] | roads)
    return scenario(kind, "train" if split == "final" else split, **roads)


def closest(me, things):
    """Rough bumper-to-bumper distance (m) to the nearest thing, treating each as three circles."""
    best, mine = np.inf, circles(np.array(me.position, float), np.float64(me.heading_theta), me.LENGTH)
    for t in things:
        theirs = circles(np.array(t.car.position, float), np.float64(t.car.heading_theta), t.length)
        best = min(best, np.sqrt(((mine[:, None] - theirs[None]) ** 2).sum(-1)).min() - (me.WIDTH + t.width) / 2)
    return best


def drive(job):
    name, steering, kind, split, seeds, max_kmh, noise, model_seed = job
    env, rows = make(kind, split), []
    extra = dict(seed=model_seed, noisy=noise) if issubclass(ALL[name], Learned) else {}
    planner = ALL[name](env, Params(max_kmh=max_kmh), **extra)
    rng = np.random.default_rng(0)
    if steering != "planner":  # "planner" leaves the original steering untouched
        options = json.loads(TUNED.read_text())["lqr" if steering == "lqr_filter" else steering] | (dict(trust=0.2) if steering == "lqr_filter" else {})
        with_steering(planner, STEERING[steering](**options), (lambda: rng.normal(0, 0.05)) if noise else None)
    try:
        for seed in seeds:
            env.reset(seed=seed)
            clear_start(env)
            planner.__dict__.pop("things", None)
            planner.reset()
            rng = np.random.default_rng(seed)
            if steering != "planner":
                planner.steering.reset()
            if noise:
                blur(planner, seed)
            me, v, off, gaps, history, done, jam = env.agent, [env.agent.speed], [], [], [], False, False
            while not done:
                speed, action = me.speed, planner.act()
                history.append((speed, planner.why.get(planner.m.lane)))
                if len(v) % 2 == 0 and speed > 1.0:
                    gaps.append(closest(me, planner.last_things))
                _, _, term, trunc, info = env.step(action)
                v.append(me.speed)
                off.append(abs(me.lane.local_coordinates(me.position)[1]))
                jam = not (term or trunc) and len(v) > 600 and max(v[-600:]) < 0.5
                done = term or trunc or jam
            v = np.array(v[:-1])
            accel = np.convolve(np.diff(v) / 0.1, np.ones(3) / 3, "valid") if len(v) > 4 else np.zeros(1)
            crash = describe_crash(env, history) if info["crash"] else None
            rows.append(dict(
                scenario=kind, seed=seed, seconds=len(off) / 10, speed_kmh=float(v.mean() * 3.6), route=float(info["route_completion"]),
                hard_brakes=int((np.diff((accel < -3.5).astype(int)) == 1).sum()), closest_m=float(min(gaps, default=50.0)),
                close_calls=int((np.diff((np.array(gaps + [50]) < 0.5).astype(int)) == 1).sum()),
                lane_offset_m=float(np.mean(off)), jam=jam, crash_details=crash,
                hit_while_waiting=bool(crash and crash.get("waiting")), **{k: bool(info[k]) for k in OUTCOMES}))
    finally:
        env.close()
    return rows


def summary(rows):
    mean = lambda k: round(float(np.mean([r[k] for r in rows])), 3)
    n = len(rows)
    return dict(drives=n, arrived=mean("arrive_dest"), arrived_95ci=wilson(sum(r["arrive_dest"] for r in rows), n), crash=mean("crash"),
                crash_95ci=wilson(sum(r["crash"] for r in rows), n), hit_while_waiting=mean("hit_while_waiting"), jam=mean("jam"),
                timeout=mean("max_step"), out_of_road=mean("out_of_road"), route=mean("route"), speed_kmh=mean("speed_kmh"),
                hard_brakes=mean("hard_brakes"), close_calls=mean("close_calls"), lane_offset_m=mean("lane_offset_m"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictors", nargs="+", choices=ALL)
    p.add_argument("--steering", choices=["planner", *STEERING], default="planner")
    p.add_argument("--model-seed", type=int, default=0)
    p.add_argument("--scenarios", nargs="+", choices=[*SCENARIOS, *HARDER], default=list(HARD))
    p.add_argument("--split", default="train")
    p.add_argument("--first", type=int, default=1100)
    p.add_argument("--roads", type=int, default=50)
    p.add_argument("--workers", type=int, default=5)
    p.add_argument("--max-kmh", type=float, default=30)
    p.add_argument("--noise", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    seeds = list(range(a.first, a.first + a.roads))
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
        waiting = {n: [pool.submit(drive, (n, a.steering, k, a.split, seeds[i::4], a.max_kmh, a.noise, a.model_seed)) for k in a.scenarios for i in range(4)]
                   for n in a.predictors}
        for name, parts in waiting.items():
            rows = [r for part in parts for r in part.result()]
            (a.out / f"{name}{'' if a.steering == 'planner' else '_' + a.steering}{f'_m{a.model_seed}' if a.model_seed else ''}{'_noise' if a.noise else ''}.json").write_text(json.dumps(
                dict(predictor=name, steering=a.steering, split=a.split, model_seed=a.model_seed, max_kmh=a.max_kmh, noise=a.noise, summary=summary(rows), episodes=rows), indent=1) + "\n")
            print(name, json.dumps(summary(rows)), flush=True)


if __name__ == "__main__":
    main()
