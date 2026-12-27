"""Record one drive of the full system (Kalman filter + LSTM + LQR) with everything a 3D scene needs: road, cars, predictions."""
import argparse
import json
from pathlib import Path

import numpy as np


def record(kind, seed, split="final"):
    from trajectory_lqr.drive import make
    env = make(kind, split)
    try:
        return run(env, kind, seed)
    finally:
        env.close()


def run(env, kind, seed, max_kmh=30):
    """One drive in an open simulator."""
    from cmdrive.eval_city import blur, clear_start
    from cmdrive.planner import Params
    from trajectory_lqr.drive import ALL, TUNED
    from trajectory_lqr.steering import STEERING, with_steering
    planner = ALL["filter_first"](env, Params(max_kmh=max_kmh), noisy=True)
    rng = np.random.default_rng(seed)
    with_steering(planner, STEERING["lqr_filter"](**json.loads(TUNED.read_text())["lqr"], trust=0.2), lambda: rng.normal(0, 0.05))
    env.reset(seed=seed)
    clear_start(env)
    planner.reset()
    planner.steering.reset()
    blur(planner, seed)
    asked, original = [], planner.predict

    def predict(thing):
        out = original(thing)
        if thing.lane is not None and thing.speed > 0.5:
            asked.extend(np.round(f[0][:20:2], 2).tolist() for f in out)
        return out

    planner.predict = predict
    lanes = []
    for start, ends in env.current_map.road_network.graph.items():
        for end, group in ends.items():
            for i, lane in enumerate(group):
                lanes.append(dict(road=[start, end], index=i, count=len(group), width=float(lane.width), length=float(lane.length),
                                  lines=[str(t) for t in lane.line_types], colors=[[float(x) for x in c] for c in lane.line_colors],
                                  middle=np.round(np.array([lane.position(s, 0) for s in np.linspace(0, lane.length, max(int(lane.length / 0.75), 2) + 1)]), 3).tolist()))
    frames, done = [], False
    while not done and len(frames) < 1500:
        asked.clear()
        action, me = planner.act(), env.agent
        car = lambda c: dict(id=c.id, kind=type(c).__name__, x=float(c.position[0]), y=float(c.position[1]), h=float(c.heading_theta), v=float(c.speed),
                             steer=float(np.radians(c.steering * c.max_steering)), length=float(c.LENGTH), width=float(c.WIDTH), brake=float(min(c.throttle_brake, 0)))
        cars = [car(c) for c in env.engine.traffic_manager.vehicles if c is not me]
        _, _, term, trunc, info = env.step(action)
        frames.append(dict(me=car(me) | dict(brake=float(min(action[1], 0))), cars=cars, paths=list(asked)))
        done = term or trunc
    return dict(kind=kind, seed=seed, max_kmh=max_kmh, arrived=bool(info["arrive_dest"]), lanes=lanes, frames=frames)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scenario", default="junctions")
    p.add_argument("--road", type=int, default=2031)
    p.add_argument("--out", type=Path, default=Path("runs/film/drive.json"))
    a = p.parse_args()
    d = record(a.scenario, a.road)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(d))
    f, me = d["frames"], np.array([[x["me"]["x"], x["me"]["y"]] for x in d["frames"]])
    near = [sum(np.hypot(c["x"] - x["me"]["x"], c["y"] - x["me"]["y"]) < 40 for c in x["cars"]) for x in f]
    print("arrived", d["arrived"], len(f) / 10, "s; cars within 40 m, average", np.mean(near).round(1), "max", max(near), "; kinds", {c["kind"] for x in f for c in x["cars"]})
    print("cars nearby each second", near[::10])
    print("our car: x", me[:, 0].min().round(), me[:, 0].max().round(), "y", me[:, 1].min().round(), me[:, 1].max().round(), "speed each 2 s", [round(x["me"]["v"] * 3.6) for x in f[::20]])
    print(len(d["lanes"]), "lanes; line types", {t for l in d["lanes"] for t in l["lines"]}, a.out.stat().st_size / 1e6, "MB")
