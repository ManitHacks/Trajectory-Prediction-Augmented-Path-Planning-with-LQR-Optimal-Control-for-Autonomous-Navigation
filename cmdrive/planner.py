"""Predictive driver: follow a lane smoothly, predict nearby cars, and only do what stays clear of them.

Inputs a real car would need: a lane map with the route, its own state, and a tracked list of nearby objects
(position, heading, speed, size) within LiDAR range. Here the simulator supplies them without error.
"""
import math
from dataclasses import dataclass, field

import numpy as np

DT, STEPS = 0.25, 36  # predict 9 s ahead, for junctions
NEAR = 20  # steps (5 s) checked for every action
TIMES = np.arange(1, STEPS + 1) * DT
SENSE_M = 50.0


@dataclass
class Params:
    max_kmh: float = 30.0
    accel: float = 1.5  # m/s^2, comfortable
    brake: float = 2.0
    hard_brake: float = 8.0
    lateral_accel: float = 1.8  # in curves
    headway: float = 1.4  # s behind the car ahead
    standstill: float = 3.0  # m, bumper to bumper
    turn_out: float = 5.0  # m more behind something that is not moving, so there is room to steer around it
    margin: float = 0.35  # m of extra room around every car
    margin_growth: float = 0.08  # m more for every second of prediction
    jerk_up: float = 2.0  # m/s^3
    jerk_down: float = 4.0
    jerk_release: float = 10.0  # letting go of the brakes
    lane_gain: float = 1.0  # m/s a lane change must win
    setback: float = 5.0  # m to stay back from a junction while waiting: long vehicles swing wide
    setback_inner: float = 8.0  # the same for the lane next to oncoming traffic
    pass_kmh: float = 11.0  # how much faster than a car right beside us we may go
    inner_cost: float = 0.6  # m/s, avoid the lane next to oncoming traffic
    lane_wait: float = 3.0  # s between lane changes
    lane_seconds: float = 3.5
    track_gain: float = 0.8  # 1/m, how firmly to return to the lane centre
    preview: float = 0.1  # s, steering delay to allow for


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


class Path:
    """A lane centre line sampled every metre: position, heading, curvature."""

    def __init__(self, lanes):
        pts, seg = [], []
        for k, lane in enumerate(lanes):
            n = max(2, int(round(lane.length)) + 1)
            for s in np.linspace(0, lane.length, n)[(1 if pts else 0):]:
                pts.append(lane.position(s, 0))
                seg.append(k)
        self._measure(np.array(pts, float), np.array(seg))

    @classmethod
    def through(cls, xy, seg=None):
        """A path through given points about a metre apart."""
        path = cls.__new__(cls)
        path._measure(np.array(xy, float), np.arange(len(xy)) if seg is None else np.array(seg))
        return path

    def _measure(self, xy, seg):
        self.xy, self.seg = xy, seg
        step = np.diff(self.xy, axis=0)
        gaps = np.hypot(step[:, 0], step[:, 1])
        self.s = np.concatenate([[0], np.cumsum(gaps)])
        heading = np.unwrap(np.arctan2(step[:, 1], step[:, 0]))
        self.heading = np.concatenate([heading, heading[-1:]])
        bend = np.gradient(self.heading, self.s)
        self.curvature = np.convolve(np.pad(bend, 1, mode="edge"), [0.25, 0.5, 0.25], "valid")
        self.length = float(self.s[-1])

    def at(self, s):
        return (np.stack([np.interp(s, self.s, self.xy[:, 0]), np.interp(s, self.s, self.xy[:, 1])], -1),
                np.interp(s, self.s, self.heading))

    def locate(self, xy, near=None, reach=25):
        """Distance along the path and offset to its left. `near` avoids jumping to another part of the route."""
        lo, hi = 0, len(self.s)
        if near is not None:
            lo, hi = np.searchsorted(self.s, [near - reach, near + reach])
            lo, hi = min(lo, len(self.s) - 2), max(hi, 2)
        i = lo + int(np.argmin(((self.xy[lo:hi] - xy) ** 2).sum(1)))
        dx, dy = xy[0] - self.xy[i, 0], xy[1] - self.xy[i, 1]
        c, s = math.cos(self.heading[i]), math.sin(self.heading[i])
        return float(self.s[i] + dx * c + dy * s), float(dy * c - dx * s)


def circles(xy, heading, length):
    """Three circle centres along a car. xy: (..., 2) -> (..., 3, 2)."""
    d = np.stack([np.cos(heading), np.sin(heading)], -1)
    return xy[..., None, :] + d[..., None, :] * (np.array([-1, 0, 1.0]) * length / 3)[:, None]


@dataclass
class Thing:
    xy: np.ndarray
    heading: float
    speed: float
    length: float
    width: float
    lane: object = None  # None for obstacles and people
    held: bool = False  # waiting at a red light
    room: float = math.inf  # m it can still drive before a red light stops it


@dataclass
class Memory:
    lane: int = 0
    accel: float = 0.0
    offset: float = 0.0
    slide: float = 0.0
    since_change: float = 99.0
    changing: bool = False
    waited: float = 0.0
    blocked: float = 0.0  # s stopped behind something that is not moving
    hold: int = 0
    s: list = field(default_factory=list)


class Planner:
    keeps_lane = False  # True where we never change lane, so cars from behind must look out for us
    def __init__(self, env, params=None):
        self.env, self.p = env, params or Params()
        self.lane_choice = None  # set to an index to override the built-in lane decision
        self.pace = math.inf  # m/s, set to drive slower than the limit

    # --- map -------------------------------------------------------------------------------------------------
    def reset(self):
        nav = self.env.agent.navigation
        graph = nav.map.road_network.graph
        roads = [graph[a][b] for a, b in zip(nav.checkpoints[:-1], nav.checkpoints[1:])]
        self.junction = np.array([b.lstrip("-")[1:2] in "XTO" and b.endswith("_0_") for b in nav.checkpoints[1:]])
        self.paths = []
        for i in range(len(roads[0])):
            chain = [roads[0][i]]
            for lanes in roads[1:]:
                end = chain[-1].position(chain[-1].length, 0)
                chain.append(min(lanes, key=lambda l: np.hypot(*(l.position(0, 0) - end))))
            self.paths.append(Path(chain))
        self.graph, self.ahead_cache = graph, {}
        me = self.env.agent
        spots = [p.locate(me.position, 0) for p in self.paths]
        lane = int(np.argmin([abs(o) for _, o in spots]))
        self.m = Memory(lane=lane, offset=spots[lane][1], s=[s for s, _ in spots])
        self.limit = [self._speed_limits(p) for p in self.paths]

    def _speed_limits(self, path):
        """Highest speed at each metre that respects the limit, the curves, and braking in time for them."""
        v2 = np.minimum((self.p.max_kmh / 3.6) ** 2, self.p.lateral_accel / np.maximum(np.abs(path.curvature), 1e-4))
        for i in range(len(v2) - 2, -1, -1):
            v2[i] = min(v2[i], v2[i + 1] + 2 * 1.2 * (path.s[i + 1] - path.s[i]))
        return np.sqrt(v2)

    # --- other cars ------------------------------------------------------------------------------------------
    def things(self):
        from metadrive.component.static_object.traffic_object import TrafficObject
        from metadrive.component.vehicle.base_vehicle import BaseVehicle
        me, out = self.env.agent, []
        for o in self.env.engine.get_objects(lambda o: isinstance(o, (BaseVehicle, TrafficObject))).values():
            if o is me or np.hypot(*(o.position - me.position)) > SENSE_M:
                continue
            car = isinstance(o, BaseVehicle)
            out.append(Thing(np.array(o.position, float), float(o.heading_theta), float(o.speed) if car else 0.0,
                             float(o.LENGTH), float(o.WIDTH), o.lane if car else None))
        return out

    def _ways_on(self, lane):
        """Paths a car on this lane could follow: the lane itself, then each lane it leads into."""
        if lane.index not in self.ahead_cache:
            def follow(lane, room):
                ends, ways = lane.position(lane.length, 0), []
                if room > 0:
                    for lanes in self.graph.get(lane.index[1], {}).values():
                        for nxt in lanes:
                            if np.hypot(*(nxt.position(0, 0) - ends)) < 0.7:
                                ways += [[lane] + way for way in follow(nxt, room - nxt.length)]
                return ways or [[lane]]
            self.ahead_cache[lane.index] = [Path(way) for way in follow(lane, 45)]
        return self.ahead_cache[lane.index]

    def predict(self, thing):
        """Possible futures of one car, each as positions and headings at TIMES."""
        still = np.repeat(thing.xy[None], STEPS, 0), np.full(STEPS, thing.heading)
        direction = np.array([math.cos(thing.heading), math.sin(thing.heading)])
        if thing.lane is None and thing.speed > 0.3:  # a person walking: may stop or carry on
            return [still, (thing.xy + direction * (thing.speed * TIMES)[:, None], still[1])]
        if thing.lane is None or thing.held:
            return [still]
        futures = []
        steady = thing.speed * TIMES
        gain = 1.5
        t_top = max(0.0, (30 / 3.6 - thing.speed) / gain)
        faster = np.where(TIMES < t_top, thing.speed * TIMES + gain * TIMES ** 2 / 2,
                          thing.speed * TIMES + gain * t_top ** 2 / 2 + gain * t_top * (TIMES - t_top))
        for path in self._ways_on(thing.lane):
            s, off = path.locate(thing.xy)
            for travel in (steady, faster) if thing.speed < 7 else (steady,):
                xy, h = path.at(np.minimum(s + np.minimum(travel, thing.room), path.length))
                fade = off * np.exp(-TIMES / 1.5)
                xy = xy + np.stack([-np.sin(h), np.cos(h)], -1) * fade[:, None]
                futures.append((xy, h))
        lane_heading = path.at(s)[1] if len(futures) else thing.heading
        if abs(wrap(thing.heading - lane_heading)) > 0.04 and thing.speed > 0.5:  # leaving its lane
            t = np.minimum(TIMES, 2.0)
            futures.append((thing.xy + direction * (thing.speed * t)[:, None], np.full(STEPS, thing.heading)))
        return futures

    # --- planning --------------------------------------------------------------------------------------------
    def _leader(self, lane, s0, things):
        """Gap (bumper to bumper) and speed of the closest car ahead in a lane, and of the closest behind."""
        path, ahead, behind = self.paths[lane], (math.inf, 0.0), (math.inf, 0.0)
        half = self.env.agent.LENGTH / 2
        for t in things:
            s, off = path.locate(t.xy, s0, 60)
            h = path.at(s)[1]
            along = math.cos(wrap(t.heading - h))
            if abs(off) > (1.75 + (t.width / 2 - 0.6 if abs(math.sin(t.heading - h)) > 0.05 else 0)) or along < 0.3:
                continue
            gap = abs(s - s0) - half - t.length / 2
            if s >= s0:
                ahead = min(ahead, (gap, t.speed * along))
            else:
                behind = min(behind, (gap, t.speed * along))
        return ahead, behind

    def _beside(self, lane, s0, things):
        """Speed of the slowest car just ahead of us or alongside in a neighbouring lane going our way."""
        path, slow = self.paths[lane], None
        for t in things:
            s, off = path.locate(t.xy, s0, 60)
            if t.lane is not None and -2 < s - s0 < 12 and 1.75 < abs(off) < 5.0 and math.cos(t.heading - path.at(s)[1]) > 0.7:
                slow = t.speed if slow is None else min(slow, t.speed)
        return slow

    def _cutting_in(self, lane, s0, v, things):
        """Acceleration that lets in a car already steering towards our lane, or inf if there is none."""
        path, want, half = self.paths[lane], math.inf, self.env.agent.LENGTH / 2
        for t in things:
            s, off = path.locate(t.xy, s0, 60)
            turn = wrap(t.heading - path.at(s)[1])
            if t.lane is None or not 1.0 < abs(off) < 5.0 or turn * off >= 0 or not 0.03 < abs(turn) < 1.2:
                continue
            nose = s + t.length / 2 * math.cos(turn)
            reach = abs(off) - (t.length / 2 + max(t.speed, 1.0) * 2.0) * abs(math.sin(turn))  # its front corner in 2 s
            if nose < s0 + half - 1.5 or s - s0 > 25 or reach > 2.0:
                continue
            tail = s - t.length / 2 * math.cos(turn) - (s0 + half)
            gap = max(tail - 1.5, 0.3)
            want = min(want, max(-3.0, 1.0 * (min(t.speed, math.sqrt(2 * gap)) - v)))
        return want

    def _wanted_accel(self, lane, s0, v, ahead):
        """Comfortable acceleration towards the speed limit and behind the car ahead (IDM)."""
        p = self.p
        look = s0 + v * 0.4
        v_max = float(np.interp(look, self.paths[lane].s, self.limit[lane]))
        v_max = min(v_max, self.pace)
        a = np.clip(1.2 * (v_max - v), -3.0, p.accel)
        gap, v_lead = ahead
        if gap < 60:
            still = p.turn_out if v_lead < 0.3 and len(self.paths) > 1 else 0.0
            want = p.standstill + still + max(0.0, v * p.headway + v * (v - v_lead) / (2 * math.sqrt(p.accel * p.brake)))
            follow = p.accel * (1 - (v / max(v_max, 1.0)) ** 4 - (want / max(gap, 0.1)) ** 2)
            a = min(a, max(follow, -p.hard_brake))
        return float(a), v_max

    def _clear(self, lane, s0, offset, v, accels, futures):
        """For each acceleration, the first time (s) the drive gets too close to anything (inf if never)."""
        path, me = self.paths[lane], self.env.agent
        a = np.asarray(accels)[:, None]
        t_stop = np.where(a < 0, v / np.maximum(-a, 1e-6), np.inf)
        t = np.minimum(TIMES[None, :NEAR], t_stop)
        v_cap = max(self.p.max_kmh / 3.6, v)
        t_cap = np.where(a > 0, (v_cap - v) / np.maximum(a, 1e-6), np.inf)
        tt = np.minimum(t, t_cap)
        s = s0 + v * tt + a * tt ** 2 / 2 + v_cap * np.maximum(t - t_cap, 0) * (a > 0)
        xy, h = path.at(np.minimum(s, path.length))
        left = np.clip(1 - TIMES[:NEAR] / self.p.lane_seconds, 0, 1)
        off = offset * left ** 2 * (3 - 2 * left)
        xy = xy + np.stack([-np.sin(h), np.cos(h)], -1) * off[None, :, None]
        mine = circles(xy, h, me.LENGTH)  # (A, T, 3, 2)
        first = np.full(len(accels), np.inf)
        if not futures:
            return first
        fx, fh = np.stack([f[0][:NEAR] for f in futures]), np.stack([f[1][:NEAR] for f in futures])
        size = np.array([(f[2], f[3]) for f in futures])
        d = np.stack([np.cos(fh), np.sin(fh)], -1)
        theirs = fx[:, :, None] + d[:, :, None] * (np.array([-1, 0, 1.0])[None, :] * size[:, :1] / 3)[:, None, :, None]
        r = (me.WIDTH + size[:, 1]) / 2 * 1.08 + self.p.margin
        gap2 = ((mine[:, None, :, :, None] - theirs[None, :, :, None]) ** 2).sum(-1).min((-1, -2))  # (A, F, T)
        close = np.sqrt(gap2) < r[None, :, None] + self.p.margin_growth * TIMES[:NEAR]
        hit = close.any(1)
        some = hit.any(1)
        first[some] = TIMES[hit.argmax(1)[some]]
        return first

    def red_light(self, lane, index):
        """Whether a light forbids entering the junction that starts at this path index. MetaDrive roads have none."""
        return False

    def _edge(self, lane, s0):
        """Distance from our bumper to the next junction, or None if we are in one or none is left."""
        path, front = self.paths[lane], s0 + self.env.agent.LENGTH / 2
        inside = self.junction[path.seg]
        i = min(int(np.searchsorted(path.s, front)), len(inside) - 1)
        coming = np.flatnonzero(inside[i:])
        return None if inside[i] or not len(coming) else float(path.s[i + coming[0]] - front)

    def _moving_in(self, lane, s0, v, things):
        """Whether another car is already moving into this lane close to us."""
        path = self.paths[lane]
        for t in things:
            s, off = path.locate(t.xy, s0, 60)
            turn = wrap(t.heading - path.at(s)[1])
            if -10 - 1.5 * max(0, t.speed - v) < s - s0 < 14 and 1.0 < abs(off) < 5.5 and turn * off < 0 and 0.03 < abs(turn) < 1.0:
                return True
        return False

    def _junction_wait(self, lane, s0, v, use, ahead):
        """Distance to the edge of the next junction if we should wait there, otherwise None.

        We go only if there is time to get right through before anyone who could cross our path, and room to leave.
        """
        path, me, half = self.paths[lane], self.env.agent, self.env.agent.LENGTH / 2
        self.wait_for = None
        i = int(np.searchsorted(path.s, s0 + half))
        inside = self.junction[path.seg]
        if 0 < i < len(inside) and inside[i] and not inside[i - 1]:  # the last metre before the edge
            room = max(path.s[i] - s0 - half, 0.0)
            if v * v / (2 * max(room, 0.1)) <= 6.0 and self.red_light(lane, i):
                self.wait_for = "red light"
                return room
        if i >= len(inside) - 1 or inside[min(i, len(inside) - 1)]:
            return None  # already in: keep going, the other checks still apply
        coming = np.flatnonzero(inside[i:])
        if not len(coming):
            return None
        a = i + int(coming[0])
        out = np.flatnonzero(~inside[a:])
        b = a + int(out[0]) if len(out) else len(inside) - 1
        room = path.s[a] - s0 - half
        if room > 10 + self.p.setback_inner + v * v / (2 * 1.2) + v:
            return None  # too early to decide
        if v * v / (2 * max(room, 0.1)) <= 6.0 and self.red_light(lane, a):
            self.wait_for = "red light"
            return room
        late = v * v / (2 * max(room - 1.0, 0.1))  # braking needed to stop at the edge
        if late > 6.0:
            return None
        gap, v_lead = ahead
        if v_lead < 1.0 and s0 + half + gap < path.s[b] + me.LENGTH + 2:
            self.wait_for = "exit blocked"
            return room
        # our own drive through: speed up towards the junction's speed limit
        v_in = max(2.5, float(self.limit[lane][a:b + 1].mean()))
        t_up = max(0.0, (v_in - v) / 1.2)
        s = s0 + np.where(TIMES < t_up, v * TIMES + 0.6 * TIMES ** 2, v * t_up + 0.6 * t_up ** 2 + v_in * (TIMES - t_up))
        going = (s + half > path.s[a]) & (s - half < path.s[b])
        if not going.any() or not use:
            return None
        patient = self.m.waited > 8.0
        # Steps of 0.25 s to spare. Past the point of a gentle stop, only a close call is worth braking for.
        before, after = (2, 2) if patient or late > 2.5 else (3, 4)
        xy, h = path.at(np.minimum(s, path.length))
        mine = circles(xy[going], h[going], me.LENGTH).reshape(-1, 2)
        when = np.repeat(np.flatnonzero(going), 3)
        for fx, fh, length, width in use:
            theirs = circles(fx, fh, length)
            d = np.hypot(*(mine[:, None, None] - theirs[None]).transpose(3, 0, 1, 2)).min(-1)  # (ours, T)
            hit = d < (me.WIDTH + width) / 2 * 1.08 + self.p.margin
            if hit.any():
                k, t = np.nonzero(hit)
                lag = t - when[k]
                if ((lag >= -after) & (lag <= before)).any():
                    self.wait_for = fx[0]  # where the car or person we wait for is now
                    return room
        return None

    def plan(self):
        """Pick a lane and an acceleration. Returns (lane, acceleration, whether this is an emergency)."""
        me, m, p = self.env.agent, self.m, self.p
        v, things = float(me.speed), self.things()
        spots = [path.locate(me.position, m.s[i]) for i, path in enumerate(self.paths)]
        m.s = [s for s, _ in spots]
        m.since_change += 0.1
        futures = [[(*f, t.length, t.width) for f in self.predict(t)] for t in things]
        around = [self._leader(i, s, things) for i, (s, _) in enumerate(spots)]

        gap, v_lead = around[m.lane][0]
        m.blocked = m.blocked + 0.1 if v < 1.0 and v_lead < 0.3 and gap < 15 else 0.0
        waits, self.why = set(), {}

        def best(lane):
            s0, off = spots[lane]
            path = self.paths[lane]
            use = []
            for t, fs in zip(things, futures):
                s, side = path.locate(t.xy, s0, 60)
                same_way = math.cos(t.heading - path.at(s)[1]) > 0.7
                if same_way and s < s0 - 1.0 and abs(side) < 1.75 and abs(off) < 1.0:
                    continue  # a car following us in our lane keeps its own distance
                if self.keeps_lane and t.lane is not None and s + t.length / 2 < s0 and math.cos(t.heading - path.at(s)[1]) > 0.3:
                    continue
                use += fs
            want, v_max = self._wanted_accel(lane, s0, v, around[lane][0])
            want = min(want, self._cutting_in(lane, s0, v, things))
            beside = self._beside(lane, s0, things)
            if beside is not None:
                want = min(want, max(-2.0, 1.5 * (beside + p.pass_kmh / 3.6 - v)))
            room = self._junction_wait(lane, s0, v, use, around[lane][0])
            if lane == m.lane:
                edge = self._edge(lane, s0)
                if room is not None:
                    m.hold = 3
                elif m.hold > 0 and edge is not None and v * v < 2 * 3.0 * max(edge - 0.8, 0):
                    m.hold, room = m.hold - 1, edge  # make sure the gap is still there a moment later
            if room is not None:  # brake evenly to a stop, a few metres back if there is space to do it gently
                back = p.setback_inner if lane == 0 and len(self.paths) > 1 else p.setback
                stop = room - back if v * v < 2 * 2.5 * (room - back) else room - 0.8
                need = v * v / (2 * max(stop, 0.05))
                if v < 0.5 and room - back < 1.5:
                    want = min(want, -0.5)
                elif need > 0.8:
                    want = min(want, -min(1.1 * need, 6.0))
                else:
                    want = min(want, math.sqrt(2 * max(stop, 0.0)) - v)
                waits.add(lane)
            self.why[lane] = 'junction' if room is not None else 'leader' if around[lane][0][0] < 60 else 'curve'
            tries = [want] + [a for a in (0.8, 0.0, -0.8, -1.5, -2.5, -4.0, -6.0, -p.hard_brake) if a < want - 0.1]
            crossing = bool(self.junction[path.seg[min(np.searchsorted(path.s, s0), len(path.seg) - 1)]])
            if crossing and want > 0:
                tries.append(2.5)  # getting out quickly may be the only safe way
            tries = np.array(tries)
            hit = self._clear(lane, s0, off, v, tries, use)
            # Stopping inside a junction is dangerous, so there only a danger within 3 s counts.
            ok = np.isinf(hit) | (crossing & (hit > 3.0))
            if ok.any():
                a = float(tries[ok.argmax()])
                if a < want - 0.5:
                    self.why[lane] = "predicted"
                    if lane == m.lane and not crossing and edge is not None and edge < 20:
                        m.hold = 3  # wait back from the junction, not at its edge
            else:  # nothing is clear: brake, harder the sooner the danger
                soonest = float(hit.max())
                self.why[lane] = 'nothing clear'
                if crossing:  # keep clear for as long as possible; if speed makes no difference, go slowly
                    a = float(tries[np.flatnonzero(hit > soonest - 0.3)].min())
                else:
                    a = min(want, -p.hard_brake if soonest < 2.0 else -4.0 if soonest < 3.0 else -2.0)
            gap, v_lead = around[lane][0]
            pace = min(v_max if gap > 60 else p.max_kmh / 3.6, v_lead + max(0.0, gap - 8) / 6)
            pace -= p.inner_cost * (lane == 0 and len(self.paths) > 2)
            return a, bool(ok.any()), pace

        a, ok, pace = best(m.lane)
        if m.changing:
            old = min(range(len(spots)), key=lambda i: abs(spots[i][1]))
            if abs(spots[m.lane][1]) < 0.3:
                m.changing, m.since_change = False, 0.0
            elif old != m.lane and (not ok or a < -3.0):  # not across yet and no longer clear: go back
                back = best(old)
                if back[1] and back[0] > a:
                    m.lane, m.offset, m.slide = old, spots[old][1], m.slide
                    a, ok, pace = back
        elif self._may_change(spots, v, gap):
            choice, gain = m.lane, p.lane_gain
            own = self.lane_choice is None or m.blocked > 4.0  # stuck: look for a way round, whatever was asked for
            options = [m.lane - 1, m.lane + 1] if own else [self.lane_choice]
            for j in options:
                if not 0 <= j < len(self.paths) or j == m.lane or abs(j - m.lane) > 1:
                    continue
                if self._moving_in(j, spots[j][0], v, things):
                    continue
                (g_ahead, v_ahead), (g_behind, v_behind) = around[j]
                if g_ahead < 3 + 0.8 * max(0, v - v_ahead) + 0.3 * v or g_behind < 4 + 2.0 * max(0, v_behind - v) + 0.3 * v_behind:
                    continue
                aj, okj, pj = best(j)
                if okj and aj > -1.0 and (pj - pace > gain or not own):
                    choice, gain, new = j, pj - pace, (aj, okj, pj)
            if choice != m.lane:
                m.lane, m.changing, m.offset = choice, True, spots[choice][1]
                a, ok, pace = new
        m.waited = m.waited + 0.1 if m.lane in waits and v < 1.0 else max(0.0, m.waited - 0.05)
        self.dbg = (ok, sorted(waits), round(m.waited, 1))
        return a, ok, spots[m.lane]

    def _may_change(self, spots, v, gap):
        m, s = self.m, spots[self.m.lane][0]
        around_it = m.blocked > 2.0 and gap > 5.0  # from a stop, there must be room to steer out
        if m.since_change < self.p.lane_wait or (v < 1.5 and not around_it) or abs(spots[m.lane][1]) > 0.6:
            return False
        path = self.paths[m.lane]
        i, j = np.searchsorted(path.s, [s, s + 12 + 4 * v])
        return not self.junction[path.seg[min(i, len(path.seg) - 1):j + 1]].any() and j < len(path.s) - 3

    def act(self):
        """Steering and pedal for this step."""
        p, m, me = self.p, self.m, self.env.agent
        v = float(me.speed)
        a, ok, (s, off) = self.plan()
        if a > -3.0 and ok:  # comfortable: limit how fast the push changes
            before = max(m.accel, 0.0) if v < 0.3 else m.accel  # standing still, there is no push to release
            up = p.jerk_up if before > -0.5 else p.jerk_release
            a = float(np.clip(a, before - p.jerk_down * 0.1, before + up * 0.1))
        m.accel = a
        return np.array([self._steer(s, off, v), self._pedal(a, v)])

    def _pedal(self, a, v):
        if a < 0 and v < 0.3:
            return -0.3
        return float(np.clip((a + 0.1) / 2.9 if a > -0.3 else a / 20.7, -1, 1))

    def _steer(self, s, off, v):
        """Turn with the lane's curve, and correct any offset and heading error."""
        m, me, path = self.m, self.env.agent, self.paths[self.m.lane]
        # the reference slides from where we are to the lane centre without a jump
        speed = min(1.3, 0.35 * max(v, 0.5))
        aim = np.clip(-m.offset * 1.2, -speed, speed)
        m.slide += float(np.clip(aim - m.slide, -0.12, 0.12))
        m.offset += m.slide * 0.1
        h = float(path.at(s)[1]) + math.atan2(m.slide, max(v, 1.0))
        bend = float(np.interp(s + self.p.preview * v, path.s, path.curvature))
        error, turn = float(np.clip(off - m.offset, -1.0, 1.0)), float(wrap(me.heading_theta - h))
        k = self.p.track_gain / (1 + (v / 10) ** 2)
        bend -= k ** 2 * error + 1.8 * k * math.sin(turn)
        angle = math.atan((me.FRONT_WHEELBASE + me.REAR_WHEELBASE) * bend)
        return float(np.clip(math.degrees(angle) / me.max_steering, -1, 1))
