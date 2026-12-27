"""Planners that predict with a tracker (Kalman filter) or a trained LSTM while driving."""
import os
from pathlib import Path as File

import numpy as np

from cmdrive.planner import STEPS, TIMES
from trajectory_lqr.kalman import Kalman
from trajectory_lqr.predictors import SeeingPlanner, slide_to_lane
from trajectory_lqr.tracks import AHEAD, FILTER, GAP, PAST, WAYS, describe, ways, where

MODELS = File(os.environ.get("TRAJECTORY_MODELS", "models"))
LEAST = 0.1  # ignore paths the network thinks are less likely than this


class Tracker:
    """Position history of every car in view, raw and filtered. A lost sighting is bridged for up to 1 s."""

    def __init__(self):
        self.kf, self.cars = Kalman(**FILTER), {}

    def see(self, now, sightings):
        for cid, xy in sightings.items():
            c = self.cars.get(cid)
            if c is None or now - c["last"] > 10:
                x, P = self.kf.start(xy)
                self.cars[cid] = dict(x=x, P=P, raw=[xy], pos=[xy], vel=[x[:, 1]], last=now)
        for cid, c in list(self.cars.items()):
            if len(c["raw"]) > 1 or c["last"] < now:
                c["x"], c["P"] = self.kf.predict(c["x"], c["P"])
                if cid in sightings:
                    c["x"], c["P"], _ = self.kf.update(c["x"], c["P"], sightings[cid])
                for key, val in (("raw", sightings.get(cid, c["raw"][-1])), ("pos", c["x"][:, 0]), ("vel", c["x"][:, 1])):
                    c[key] = (c[key] + [val])[-PAST * GAP:]
            if cid in sightings:
                c["last"] = now
            elif now - c["last"] > 10:
                del self.cars[cid]

    @staticmethod
    def past(track):
        """The last 3 s at 5 Hz; a car seen for less repeats its first position."""
        i = len(track) - 1 - np.arange(PAST)[::-1] * GAP
        return np.array(track)[np.maximum(i, 0)]

    @staticmethod
    def rough(raw):
        k = min(5, len(raw) - 1)
        return (raw[-1] - raw[-1 - k]) / (max(k, 1) / 10)


class Tracking(SeeingPlanner):
    """Keeps tracks of what the planner sees, including its imperfect sensing when that is switched on."""

    def reset(self):
        super().reset()
        self.tracker, self.now = Tracker(), 0

    def plan(self):
        seen = self.things()
        me = self.env.agent
        # our own car is on the road too, and others react to it
        self.tracker.see(self.now, {t.car.id: t.xy for t in seen if t.lane is not None} | {me.id: np.array(me.position, float)})
        self.now += 1
        self.prepare(seen)
        held, had = self.__dict__.get("things"), "things" in self.__dict__
        self.things = lambda: seen
        try:
            return super().plan()
        finally:
            if had:
                self.things = held
            else:
                del self.things

    def prepare(self, seen):
        pass


class KalmanOnly(Tracking):
    """The Kalman filter's own forecast: carry on along each possible lane at the filtered speed."""

    def predict(self, thing):
        if thing.lane is None:
            return super().predict(thing)
        c, out = self.tracker.cars[thing.car.id], []
        pos, vel = c["pos"][-1], c["vel"][-1]
        for path in ways(self, thing.lane):
            s, off = path.locate(pos)
            h = path.at(s)[1]
            out.append(slide_to_lane(path, s + max(0.0, float(vel @ [np.cos(h), np.sin(h)])) * TIMES, off))
        return out


class Learned(Tracking):
    """One of the trained LSTMs. Each likely path becomes one possible future."""
    name, spread = "inside", 0.0

    def __init__(self, env, params=None, seed=0, noisy=False):
        super().__init__(env, params)
        import torch

        from trajectory_lqr.lstm import restore
        torch.set_num_threads(1)
        self.torch = torch
        self.model, self.history = restore(MODELS / f"{self.name}_{'noisy' if noisy else 'clean'}_s{seed}.pt")

    def prepare(self, seen):
        cars = [t for t in seen if t.lane is not None]
        self.futures = {}
        if not cars:
            return
        tr = self.tracker
        kf = self.history == "kf"
        ids = list(dict.fromkeys([t.car.id for t in cars] + [self.env.agent.id]))
        now = {i: tr.cars[i]["pos" if kf else "raw"][-1] for i in ids}
        moves = {i: tr.cars[i]["vel"][-1] if kf else tr.rough(tr.cars[i]["raw"]) for i in ids}
        n = len(cars)
        seq, extra = np.zeros((n, WAYS, PAST, 4), np.float32), np.zeros((n, WAYS, 14), np.float32)
        mask, accel, spots = np.zeros((n, WAYS), bool), np.zeros((n, WAYS), np.float32), {}
        for a, t in enumerate(cars):
            c = tr.cars[t.car.id]
            others = [i for i in ids if i != t.car.id]
            xy, v = np.array([now[i] for i in others]).reshape(-1, 2), np.array([moves[i] for i in others]).reshape(-1, 2)
            past = tr.past(c["pos" if kf else "raw"])
            speed = tr.past(c["vel"]) if kf else None
            for b, path in enumerate(ways(self, t.lane)):
                seq[a, b], extra[a, b], s0 = describe(path, past, speed, t.length, xy, v)
                h = float(np.interp(s0, path.s, path.heading))
                accel[a, b] = c["x"][0, 2] * np.cos(h) + c["x"][1, 2] * np.sin(h)
                mask[a, b], spots[a, b] = True, (path, s0)
        with self.torch.no_grad():
            f = self.torch.from_numpy
            logits, along, across, sd = self.model(f(seq), f(extra), f(mask), f(accel))
            chance = logits.softmax(1).numpy()
        along, across, sd = along.numpy(), across.numpy(), sd.numpy()
        for a, t in enumerate(cars):
            out = []
            for b in np.flatnonzero(mask[a] & (chance[a] >= min(LEAST, chance[a].max()))):
                path, s0 = spots[a, b]
                grow = lambda y, y0: np.interp(TIMES, np.r_[0, AHEAD], np.r_[y0, y])
                side = grow(across[a, b], seq[a, b, -1, 1] * 2.0)
                for k in ((-self.spread, self.spread) if self.spread else (0.0,)):
                    go = np.maximum.accumulate(np.maximum(grow(along[a, b] + k * sd[a, b, :, 0], 0.0), 0.0))
                    out.append(where(path, s0, go, side))
            self.futures[t.car.id] = out

    def predict(self, thing):
        return self.futures[thing.car.id] if thing.lane is not None else super().predict(thing)


class LstmOnly(Learned):
    name = "lstm"


class FilterFirst(Learned):
    name = "filter_first"


class FilterFirstCareful(FilterFirst):
    """Also keeps clear of where a car would be if it went one standard deviation faster or slower than expected."""
    spread = 1.0


LEARNED = {"kalman": KalmanOnly, "lstm": LstmOnly, "filter_first": FilterFirst, "inside": Learned, "filter_first_careful": FilterFirstCareful}
