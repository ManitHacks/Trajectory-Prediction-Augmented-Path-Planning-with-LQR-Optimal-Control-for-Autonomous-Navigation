"""Turn a recorded drive into what the 3D scene needs: road, kerb and pavement outlines, painted lines, and smooth motion for every car.

Everything that moves comes from the recording. Streets are only made longer beyond the edges of the simulated map, so the camera never sees them end.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, MultiPolygon, box
from shapely.ops import unary_union

REACH = 170.0  # m of extra street past each end of the map


def rings(shape):
    parts = shape.geoms if isinstance(shape, MultiPolygon) else [shape]
    return [[np.round(np.array(r.coords)[:-1], 3).tolist() for r in (p.exterior, *p.interiors)] for p in parts if p.area > 0.05]


def side(middle, off):
    """A lane's edge: its middle line moved to the left by `off`."""
    p = np.array(middle)
    t = np.gradient(p, axis=0)
    t /= np.hypot(*t.T)[:, None]
    return p + np.stack([-t[:, 1], t[:, 0]], 1) * off


def smooth(x, sigma=1.5):
    k = np.exp(-0.5 * (np.arange(-6, 7) / sigma) ** 2)
    return np.convolve(np.pad(x, 6, mode="reflect", reflect_type="odd"), k / k.sum(), "valid")


def motion(rows, frames_at):
    """One car's path at 10 Hz, lightly smoothed, with the lean and pitch a real body would show."""
    t = np.array(frames_at)
    x, y, v = (np.array([r[k] for r in rows]) for k in "xyv")
    h = np.unwrap([r["h"] for r in rows])
    if len(t) > 13:
        x, y, h, v = x[0] + smooth(x - x[0]), y[0] + smooth(y - y[0]), smooth(h), smooth(v)
    a = smooth(np.gradient(v, 0.1), 2.5) if len(t) > 13 else np.zeros(len(t))
    turn = smooth(np.gradient(h, 0.1), 2.5) if len(t) > 13 else np.zeros(len(t))
    return dict(t=t.tolist(), x=np.round(x, 4).tolist(), y=np.round(y, 4).tolist(), h=np.round(h, 5).tolist(), roll=np.round(np.cumsum(v) * 0.1, 3).tolist(),
                pitch=np.round(np.clip(a, -5, 3) * 0.0055, 5).tolist(), lean=np.round(np.clip(v * turn, -5, 5) * 0.007, 5).tolist(),
                steer=np.round(smooth(np.array([r["steer"] for r in rows]), 1.5) if len(t) > 13 else [r["steer"] for r in rows], 4).tolist(),
                brake=[round(float(np.clip(-r["brake"] * 4, 0, 1)), 2) for r in rows], speed=np.round(v * 3.6, 1).tolist())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--drive", type=Path, default=Path("runs/film/drive_2031.json"))
    p.add_argument("--out", type=Path, default=Path("runs/film/scene.json"))
    a = p.parse_args()
    d = json.loads(a.drive.read_text())
    lanes, dashes, solids, yellows = d["lanes"], [], [], []
    road = [LineString(l["middle"]).buffer(l["width"] / 2 + 0.3, cap_style=2) for l in lanes]
    lo, hi = np.min([np.min(l["middle"], 0) for l in lanes], 0), np.max([np.max(l["middle"], 0) for l in lanes], 0)
    for l in lanes:
        m, w = np.array(l["middle"]), l["width"] / 2
        straight = [m]
        # carry a street on where the simulated map stops
        for tip, inner in ((m[0], m[1]), (m[-1], m[-2])):
            if min(abs(tip[0] - lo[0]), abs(tip[0] - hi[0]), abs(tip[1] - lo[1]), abs(tip[1] - hi[1])) < 0.6 and l["lines"] != ["UNKNOWN_LINE"] * 2:
                u = (tip - inner) / np.hypot(*(tip - inner))
                far = tip + u * REACH
                road.append(LineString([tip, far]).buffer(w + 0.3, cap_style=2))
                straight.append(np.array([tip, tip + u * REACH / 2, far]) if tip is m[-1] or np.allclose(tip, m[-1]) else np.array([far, tip + u * REACH / 2, tip]))
        for m in straight:
            for kind, off in zip(l["lines"], (w, -w)):
                e = side(m, off)
                if "BROKEN" in kind and off > 0:  # shared with the lane to the left, so paint it once
                    line = LineString(e)
                    dashes += [np.array(LineString([line.interpolate(s), line.interpolate(min(s + 3, line.length))]).coords).round(3).tolist() for s in np.arange(2, line.length - 1, 9)]
                elif "SOLID" in kind:
                    yellows.append(side(m, off - 0.13).round(3).tolist())
                elif "BOUNDARY" in kind:
                    solids.append(side(m, off + 0.18).round(3).tolist())
    road = unary_union(road).buffer(1.2).buffer(-1.2)
    # crossings where each street meets a junction
    cross = []
    for l in lanes:
        if l["lines"] == ["UNKNOWN_LINE"] * 2:
            continue
        m = np.array(l["middle"])
        for tip, inner, entering in ((m[0], m[1], False), (m[-1], m[-2], True)):
            touches = any(np.hypot(*(np.array(o["middle"][0 if entering else -1]) - tip)) < 0.1 for o in lanes if o["lines"][0] == "UNKNOWN_LINE")
            if touches and l["length"] > 20:
                u = (inner - tip) / np.hypot(*(inner - tip))
                n = np.array([-u[1], u[0]])
                for k in np.arange(-1.4, 1.5, 0.93):
                    cross.append([(tip + u * 0.8 + n * k).round(3).tolist(), (tip + u * 3.6 + n * k).round(3).tolist()])
    kerb, walk = road.buffer(0.18, join_style=1), road.buffer(5.0, join_style=1)
    tracks = {}
    for i, f in enumerate(d["frames"]):
        for c in f["cars"]:
            tracks.setdefault(c["id"], []).append((i, c))
    cars = [dict(kind=rows[0][1]["kind"], first=rows[0][0], last=rows[-1][0], **motion([r for _, r in rows], [i for i, _ in rows])) for rows in tracks.values() if len(rows) > 3]
    # The simulator removes a car that reaches the edge of its map. The one ahead of us does so in full view, so let it
    # drive straight on, at its last speed, down the added stretch of street until the film ends.
    for c in cars:
        if c["last"] < len(d["frames"]) - 1 and c["x"][-1] > hi[0] - 25 and abs(c["h"][-1]) < 0.1:
            print("carried on past the map:", c["kind"], "from", c["last"] / 10, "s at", c["speed"][-1], "km/h")
            step = c["speed"][-1] / 3.6 * 0.1
            while c["last"] < len(d["frames"]) - 1:
                c["last"] += 1
                for k in ("y", "speed"):
                    c[k].append(c[k][-1])
                for k in ("h", "pitch", "lean", "steer", "brake"):
                    c[k].append(0.0)
                c["t"].append(c["last"]), c["x"].append(round(c["x"][-1] + step, 4)), c["roll"].append(round(c["roll"][-1] + step, 3))
    # It also removes a car that touches the kerb. Let one of those steer back to the middle of its lane and drive on.
    middles = {round(float(l["middle"][0][1]), 2) for l in lanes if abs(l["middle"][0][1] - l["middle"][-1][1]) < 0.1 and l["length"] > 15}
    for c in cars:
        x, y, h = c["x"][-1], c["y"][-1], c["h"][-1]
        along = round(h / np.pi) * np.pi  # east or west
        inside = lo[0] + 15 < x < hi[0] - 15 and lo[1] + 15 < y < hi[1] - 15
        if c["last"] == len(d["frames"]) - 1 or not inside or abs(h - along) > 0.6:
            continue
        lane, v, way = min(middles, key=lambda q: abs(q - y)), max(c["speed"][-1], 8) / 3.6, np.cos(along)
        slope, start = np.tan(h - along) * way, c["last"]  # sideways metres for every metre along
        reach = 9.0  # m to get back in line
        print("steered back from the kerb:", c["kind"], "from", start / 10, "s at", round(x), round(y, 1), "to lane", lane)
        while c["last"] < len(d["frames"]) - 1:
            c["last"] += 1
            go = v * 0.1 * (c["last"] - start)
            k = min(go / reach, 1)  # a cubic that leaves with the car's own heading and arrives straight
            h00, h10 = 2 * k ** 3 - 3 * k ** 2 + 1, k ** 3 - 2 * k ** 2 + k
            d00, d10 = (6 * k ** 2 - 6 * k) / reach, 3 * k ** 2 - 4 * k + 1
            m = slope * way * way  # dy per metre travelled
            c["x"].append(round(x + way * go, 4)), c["y"].append(round(lane + (y - lane) * h00 + m * reach * h10, 4))
            c["h"].append(round(along + np.arctan(((y - lane) * d00 + m * d10) * way), 5))
            c["t"].append(c["last"]), c["roll"].append(round(c["roll"][-1] + v * 0.1, 3)), c["speed"].append(round(v * 3.6, 1))
            for q in ("pitch", "lean", "steer", "brake"):
                c[q].append(0.0)
    # New cars start from standstill at the edge of the map. Have each one waiting there for as long as its spot is free.
    for c in cars:
        first = c["first"]
        while c["first"] > 0:
            t = c["first"] - 1
            if any(o is not c and o["first"] <= t <= o["last"] and np.hypot(o["x"][t - o["first"]] - c["x"][0], o["y"][t - o["first"]] - c["y"][0]) < 9 for o in cars):
                break
            c["first"] = t
            for q in ("x", "y", "h", "roll", "speed", "pitch", "lean", "steer", "brake"):
                c[q].insert(0, c[q][0] if q in ("x", "y", "h", "roll") else 0.0)
            c["t"].insert(0, t)
        if c["first"] < first:
            print("waiting from", c["first"] / 10, "instead of", first / 10, "s:", c["kind"], "at", round(c["x"][0]), round(c["y"][0]))
    # side streets, by the middle of their carriageway, for whoever places the houses
    ends = {-1: set(), 1: set()}
    for l in lanes:
        m = np.array(l["middle"])
        for tip in (m[0], m[-1]):
            for sign, edge in ((-1, lo[1]), (1, hi[1])):
                if abs(tip[1] - edge) < 0.6 and abs(m[0, 0] - m[-1, 0]) < 0.1 and l["length"] > 15:
                    ends[sign].add(round(float(tip[0]), 2))
    streets = {}
    for sign, xs in ends.items():
        groups = []
        for x in sorted(xs):
            if groups and x - groups[-1][-1] < 6:
                groups[-1].append(x)
            else:
                groups.append([x])
        streets["south" if sign < 0 else "north"] = [round((g[0] + g[-1]) / 2, 2) for g in groups]
    print("side streets", streets)
    out = dict(streets=streets, source=f"{d['kind']} road {d['seed']}", seconds=len(d["frames"]) / 10, map=[lo.tolist(), hi.tolist()],
               road=rings(road), kerb=rings(kerb.difference(road)), walk=rings(walk.difference(kerb)), dashes=dashes, solids=solids, yellows=yellows, cross=cross,
               me=motion([f["me"] for f in d["frames"]], range(len(d["frames"]))), cars=cars, paths=[f["paths"] for f in d["frames"]])
    a.out.write_text(json.dumps(out))
    print(len(cars), "cars,", len(dashes), "dashes,", len(cross), "crossing stripes, road", [len(r) for r in out["road"]], "walk", len(out["walk"]), "seconds", out["seconds"])
    raw = np.array([[f["me"]["x"], f["me"]["y"]] for f in d["frames"]])
    print("largest change from smoothing our car (m)", np.hypot(np.array(out["me"]["x"]) - raw[:, 0], np.array(out["me"]["y"]) - raw[:, 1]).max().round(3))


if __name__ == "__main__":
    main()
