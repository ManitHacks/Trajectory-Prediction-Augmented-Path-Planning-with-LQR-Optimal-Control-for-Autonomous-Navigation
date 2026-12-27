"""Score drivers on generated roads with chosen traffic, and record safety and comfort."""
import argparse
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from cmdrive.envs import OUTCOMES, SPLITS, limit_speed, make_env
from cmdrive.evaluate import wilson

# Traffic levels. "respawn" cars drive all the time; the default "trigger" cars wait until we come near.
SCENARIOS = {
    "light": dict(traffic_density=0.1),
    "heavy": dict(traffic_density=0.3),
    "flow": dict(traffic_density=0.2, traffic_mode="respawn"),
    "accidents": dict(traffic_density=0.15, accident_prob=0.6),
    "two_lanes": dict(traffic_density=0.2, map=None, map_config=dict(type="block_num", config=3, lane_num=2)),
    "long": dict(traffic_density=0.2, map=6, horizon=2500),
}


def scenario(name, split, **more):
    return make_env(split, **dict(horizon=1500) | SCENARIOS[name] | more)


def clear_start(env, metres=12):
    """Remove cars the simulator placed on top of our start position. The same for every driver."""
    traffic, me = env.engine.traffic_manager, env.agent
    waiting = [c for block in getattr(traffic, "block_triggered_vehicles", []) for c in block.vehicles]
    for car in list(traffic._traffic_vehicles):
        if car.id not in waiting and np.hypot(*(car.position - me.position)) < metres:
            traffic._traffic_vehicles.remove(car)
            traffic.clear_objects([car.id])


def blur(planner, seed):
    """Make the planner's view of other cars imperfect: 0.2 s late, 5% missed, with position, heading and speed errors."""
    rng, true, past = np.random.default_rng(seed), planner.things, []

    def things():
        past.append(true())
        seen = []
        for t in past[-3] if len(past) > 2 else past[0]:
            if rng.random() > 0.05:
                seen.append(replace(t, xy=t.xy + rng.normal(0, 0.15, 2), heading=t.heading + rng.normal(0, 0.035),
                                    speed=max(0.0, t.speed + rng.normal(0, 0.3)) if t.speed > 0.1 else 0.0))
        return seen

    planner.things = things


def make_driver(name, env, max_kmh):
    if name == "planner":
        from cmdrive.planner import Params, Planner
        planner = Planner(env, Params(max_kmh=max_kmh))
        return planner.reset, lambda obs: planner.act(), planner
    if name == "pure_pursuit":
        from cmdrive.pure_pursuit import act
        return (lambda: None), lambda obs: limit_speed(act(env, obs), env.agent.speed_km_h, max_kmh)
    raise ValueError(f"unknown driver {name}")


def outline(car):
    """Points along the edge of a car."""
    d = np.array([math.cos(car.heading_theta), math.sin(car.heading_theta)])
    side = np.array([-d[1], d[0]])
    grid = [(a, b) for a in np.linspace(-0.5, 0.5, 11) for b in (-0.5, 0, 0.5)]
    return np.array([car.position + a * car.LENGTH * d + b * car.WIDTH * side for a, b in grid])


def describe_crash(env, history):
    """Who hit whom. `waiting` means our car had been standing still for a second, outside a junction."""
    me = env.agent
    mine = outline(me)
    others = [c for c in env.engine.traffic_manager.traffic_vehicles if c is not me and np.hypot(*(c.position - me.position)) < 12]
    if not others:
        return dict(kind="object")
    gap = lambda c: np.hypot(*(mine[:, None] - outline(c)[None]).transpose(2, 0, 1)).min()
    car = min(others, key=gap)
    c, s = math.cos(me.heading_theta), math.sin(me.heading_theta)
    dx, dy = car.position - me.position
    angle = round(math.degrees(math.remainder(car.heading_theta - me.heading_theta, 2 * math.pi)))
    ahead, left = float(dx * c + dy * s), float(dy * c - dx * s)
    still = max(h[0] for h in history[-10:]) < 0.5
    node = me.navigation.current_road.end_node
    kind = ("crossing" if 50 < abs(angle) < 130 else "oncoming" if abs(angle) >= 130 else
            "rear-ended" if ahead < -2.5 and abs(left) < 1.8 else "ran into car ahead" if ahead > 2.5 and abs(left) < 1.6 else "sideswipe")
    return dict(kind=kind, waiting=bool(still), our_kmh=round(me.speed_km_h), their_kmh=round(car.speed_km_h), angle=angle,
                ahead=round(ahead, 1), left=round(left, 1), length=round(float(car.LENGTH), 1), node=node,
                before=[(round(float(v), 1), why) for v, why in history[-30::5]])


def drive(job):
    name, kind, split, seeds, max_kmh, noise = job
    import torch
    torch.set_num_threads(1)
    env = scenario(kind, split)
    reset, act, *planner = make_driver(name, env, max_kmh)
    rows = []
    try:
        for seed in seeds:
            obs, _ = env.reset(seed=seed)
            clear_start(env)
            reset()
            if noise and planner:
                planner[0].__dict__.pop("things", None)
                blur(planner[0], seed)
            v, off, history, done = [env.agent.speed], [], [], False
            while not done:
                speed, action = env.agent.speed, act(obs)
                history.append((speed, planner[0].why.get(planner[0].m.lane) if planner else None))
                obs, _, term, trunc, info = env.step(action)
                done = term or trunc
                me = env.agent
                v.append(me.speed)
                off.append(abs(me.lane.local_coordinates(me.position)[1]))
                # Standing still for 60 s: traffic has locked up. Stop here and count the drive as not finished.
                jam = not done and len(v) > 600 and max(v[-600:]) < 0.5
                done = done or jam
            v = np.array(v[:-1])
            accel = np.convolve(np.diff(v) / 0.1, np.ones(3) / 3, "valid") if len(v) > 4 else np.zeros(1)
            jerk = np.diff(accel) / 0.1 if len(accel) > 1 else np.zeros(1)
            rows.append(dict(
                scenario=kind, seed=seed, seconds=len(off) / 10, speed_kmh=float(v.mean() * 3.6),
                hard_brakes=int((np.diff((accel < -3.5).astype(int)) == 1).sum()),
                jerk=float(np.sqrt((jerk ** 2).mean())), accel_rms=float(np.sqrt((accel ** 2).mean())),
                lane_offset_m=float(np.mean(off)), route=float(info["route_completion"]),
                crash_details=describe_crash(env, history) if info["crash"] else None,
                jam=jam,
                end=str(me.navigation.current_road.end_node), **{k: bool(info[k]) for k in OUTCOMES},
            ))
    finally:
        env.close()
    return rows


def summarise(rows):
    n = len(rows)
    mean = lambda k: round(float(np.mean([r[k] for r in rows])), 3)
    return dict(
        drives=n, success=mean("arrive_dest"), success_95ci=wilson(sum(r["arrive_dest"] for r in rows), n),
        crash=mean("crash"), crash_95ci=wilson(sum(r["crash"] for r in rows), n),
        out_of_road=mean("out_of_road"), timeout=mean("max_step"), jam=mean("jam"), speed_kmh=mean("speed_kmh"),
        crashed_while_waiting=sum(bool(r["crash"] and r["crash_details"].get("waiting")) for r in rows),
        lane_offset_m=mean("lane_offset_m"), jerk=mean("jerk"), hard_brakes=mean("hard_brakes"),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("driver", choices=("planner", "pure_pursuit"))
    p.add_argument("--scenarios", nargs="+", choices=SCENARIOS, default=list(SCENARIOS))
    p.add_argument("--split", choices=SPLITS, default="test")
    p.add_argument("--roads", type=int, default=50)
    p.add_argument("--skip", type=int, default=0, help="leave out this many roads at the start")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--max-kmh", type=float, default=30)
    p.add_argument("--noise", action="store_true", help="imperfect sensing for the planner: late, noisy, some cars missed")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    first, count = SPLITS[a.split]
    seeds = list(range(first, first + count))[a.skip:a.skip + a.roads]
    parts = 4
    jobs = [(a.driver, k, a.split, seeds[i::parts], a.max_kmh, a.noise) for k in a.scenarios for i in range(parts) if seeds[i::parts]]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
        rows = [r for part in pool.map(drive, jobs) for r in part]
    result = {k: summarise([r for r in rows if r["scenario"] == k]) for k in a.scenarios} | {"all": summarise(rows)}
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(dict(driver=a.driver, split=a.split, max_kmh=a.max_kmh, noise=a.noise, summary=result, episodes=rows), indent=1) + "\n")
    for k, r in result.items():
        print(k, json.dumps(r))
    for r in rows:
        if r["crash"]:
            print("crash", r["scenario"], r["seed"], json.dumps(r["crash_details"]))
    print("not finished:", [(r["scenario"], r["seed"], "off road" if r["out_of_road"] else "jam" if r["jam"] else "time", r["end"])
                            for r in rows if not r["arrive_dest"] and not r["crash"]])


if __name__ == "__main__":
    main()
