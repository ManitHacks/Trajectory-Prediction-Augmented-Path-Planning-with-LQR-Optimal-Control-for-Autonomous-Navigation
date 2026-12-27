"""Kalman-filter forecasts scored on the same cars as the LSTMs, on roads no model was trained on."""
import argparse
import json
from pathlib import Path

import numpy as np

from trajectory_lqr.lstm import AT, load
from trajectory_lqr.tracks import AHEAD, SCALE


def errors(e, ok):
    return dict(rmse=[round(float(np.sqrt((e[ok[:, i], i] ** 2).mean())), 2) for i in range(3)],
                median=[round(float(np.median(e[ok[:, i], i])), 2) for i in range(3)])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", type=Path, default=Path("runs/trajectory_lqr/check.npz"))
    p.add_argument("--out", type=Path, default=Path("trajectory_lqr/results/phase2/baselines.json"))
    a = p.parse_args()
    d, t, out = np.load(a.check), AHEAD[AT], {}
    ok = d["valid"][:, AT]
    s = d["straight"]
    straight = s[:, None, :2] + s[:, None, 2:4] * t[:, None]
    out["kalman, straight on"] = errors(np.hypot(*(straight - d["true"][:, AT]).transpose(2, 0, 1)), ok)
    b = {k: v.numpy() for k, v in load(a.check, "kf", True).items()}
    now = b["seq"][:, :, -1]
    v, off = np.maximum(now[..., 2] * SCALE[2], 0), now[..., 1] * SCALE[1]
    e = np.hypot(b["along"][:, :, AT] - v[..., None] * t, b["across"][:, :, AT] - off[..., None] * np.exp(-t / 1.5))
    rows = np.arange(len(e))
    out["kalman, along the first lane"] = errors(e[rows, 0], ok)
    out["kalman, along the lane really taken"] = errors(e[rows, b["right"]], ok)
    several = b["mask"].sum(1) > 1
    out["cars"], out["share with several ways"], out["first lane is right there"] = len(e), round(float(several.mean()), 3), round(float((b["right"] == 0)[several].mean()), 3)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
