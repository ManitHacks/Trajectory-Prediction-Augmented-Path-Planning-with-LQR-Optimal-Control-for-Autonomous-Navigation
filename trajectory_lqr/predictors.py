"""Ways to predict nearby cars, from none to near-perfect. Each is the cmdrive planner with only `predict` changed."""
import math
from dataclasses import dataclass

import numpy as np

from cmdrive.planner import SENSE_M, STEPS, TIMES, Path, Planner, Thing


@dataclass
class SeenCar(Thing):
    car: object = None  # the simulator's object, to look up its track or its true route


class SeeingPlanner(Planner):
    """The planner, with every nearby thing linked to the simulator object it came from."""

    def things(self):
        self.last_things = self._within(SENSE_M)  # the true ones, for scoring
        return self.last_things

    def _within(self, metres):
        from metadrive.component.static_object.traffic_object import TrafficObject
        from metadrive.component.vehicle.base_vehicle import BaseVehicle
        me, out = self.env.agent, []
        for o in self.env.engine.get_objects(lambda o: isinstance(o, (BaseVehicle, TrafficObject))).values():
            if o is me or np.hypot(*(o.position - me.position)) > metres:
                continue
            car = isinstance(o, BaseVehicle)
            out.append(SeenCar(np.array(o.position, float), float(o.heading_theta), float(o.speed) if car else 0.0,
                               float(o.LENGTH), float(o.WIDTH), o.lane if car else None, car=o))
        return out


class Frozen(SeeingPlanner):
    """No prediction: every car is assumed to stay exactly where it is."""

    def predict(self, thing):
        return [(np.repeat(thing.xy[None], STEPS, 0), np.full(STEPS, thing.heading))]


class ConstantSpeed(SeeingPlanner):
    """Every car keeps its speed and heading."""

    def predict(self, thing):
        d = np.array([math.cos(thing.heading), math.sin(thing.heading)])
        return [(thing.xy + d * (thing.speed * TIMES)[:, None], np.full(STEPS, thing.heading))]


def slide_to_lane(path, s, off):
    """Positions and headings at distances `s`, easing from the current offset to the lane centre."""
    xy, h = path.at(np.minimum(s, path.length))
    return xy + np.stack([-np.sin(h), np.cos(h)], -1) * (off * np.exp(-TIMES / 1.5))[:, None], h


def remember_target_lane():
    """Make every simulated driver remember which lane it is steering towards. Does not change how it drives."""
    from metadrive.policy.idm_policy import IDMPolicy
    if not hasattr(IDMPolicy, "steers_to"):
        original = IDMPolicy.steering_control

        def steering_control(self, target_lane):
            self.steers_to = target_lane
            return original(self, target_lane)

        IDMPolicy.steers_to, IDMPolicy.steering_control = None, steering_control


class TrueRoute(SeeingPlanner):
    """Knows which way each car will turn, which a real car cannot. Speeds still come from the planner's rules."""

    def reset(self):
        super().reset()
        remember_target_lane()
        self.routes = {}

    def route(self, car):
        """The lanes a car will drive along, and the path through them."""
        policy = self.env.engine.get_policy(car.name)
        lane = getattr(policy, "steers_to", None) or getattr(policy, "routing_target_lane", None) or car.lane
        key = (car.id, lane.index)
        if key not in self.routes:
            nodes = car.navigation.checkpoints
            i = nodes.index(lane.index[1]) if lane.index[1] in nodes else len(nodes)
            roads = [self.graph[a][b] for a, b in zip(nodes[i:-1], nodes[i + 1:])]
            here = self.graph[lane.index[0]][lane.index[1]]
            chain, room = [self._lane_for(lane, here, roads[0] if roads else None)], 120.0
            for k, lanes in enumerate(roads):
                room -= chain[-1].length
                if room < 0:
                    break
                end = chain[-1].position(chain[-1].length, 0)
                nxt = min(lanes, key=lambda l: np.hypot(*(l.position(0, 0) - end)))
                chain.append(self._lane_for(nxt, lanes, roads[k + 1] if k + 1 < len(roads) else None))
            self.routes[key] = chain, Path(chain)
        return self.routes[key]

    @staticmethod
    def _lane_for(lane, lanes, after):
        """Cars move over early when the next road has fewer lanes, as the simulator's drivers do."""
        extra = len(lanes) - len(after) if after is not None else 0
        if extra <= 0 or lane not in lanes:
            return lane
        i = lanes.index(lane)
        low, high = (0, len(after) - 1) if lanes[0].is_previous_lane_of(after[0]) else (extra, len(lanes) - 1)
        return lanes[min(max(i, low), high)]

    def _ways_on(self, lane):
        return [self.now] if self.now is not None else super()._ways_on(lane)

    def predict(self, thing):
        self.now = self.route(thing.car)[1] if thing.lane is not None else None
        return super().predict(thing)


class NearPerfect(TrueRoute):
    """Knows each car's route and the rules that drive it, and plays the traffic forward 9 s from the present moment.

    Unlike a recording, this stays valid when other cars react to us. Our own car is assumed to keep its speed.
    """
    # Full-throttle acceleration (m/s^2) of each vehicle type, measured in the simulator.
    PULL = {"SVehicle": 1.97, "MVehicle": 2.28, "LVehicle": 1.50, "XLVehicle": 1.36}
    DT = 0.1

    def things(self):
        out = super().things()
        self.played = self._play(self._within(120.0))  # jams beyond our own view hold up the cars within it
        return out

    def predict(self, thing):
        if thing.lane is None:
            return [(np.repeat(thing.xy[None], STEPS, 0), np.full(STEPS, thing.heading))]
        return [self.played[thing.car.id]]

    def _play(self, things):
        """Cars follow the last car ahead on their own lane or on a lane it leads into, exactly as in the simulator."""
        engine, me = self.env.engine, self.env.agent
        cars = [t for t in things if t.lane is not None]
        if not cars:
            return {}
        moving = {c.id for c in engine.traffic_manager.traffic_vehicles}
        chains, paths = map(list, zip(*[self.route(t.car) for t in cars]))
        chains.append(self.route(me)[0])
        fixed = [t.car for t in things if t.lane is None and getattr(t.car, "lane", None) is not None]
        chains += [[o.lane] for o in fixed]
        ids, lanes = {}, []
        for lane in [l for c in chains for l in c]:
            if id(lane) not in ids:
                ids[id(lane)] = len(lanes)
                lanes.append(lane)
        ends, starts = np.array([l.end for l in lanes]), np.array([l.start for l in lanes])
        leads = np.hypot(*(ends[:, None] - starts[None]).transpose(2, 0, 1)) < 0.1
        length = np.array([l.length for l in lanes])

        n, most = len(chains), max(map(len, chains))
        which = np.array([[ids[id(l)] for l in c] + [ids[id(c[-1])]] * (most - len(c)) for c in chains])
        until = np.cumsum([[l.length for l in c] + [1e6] * (most - len(c)) for c in chains], axis=1)
        begin = np.concatenate([np.zeros((n, 1)), until[:, :-1]], 1)
        spots = [c[0].local_coordinates(o.position) for c, o in zip(chains, [t.car for t in cars] + [me] + fixed)]
        s = np.array([a for a, _ in spots], float)
        v = np.array([t.speed for t in cars] + [float(me.speed)] + [0.0] * len(fixed))
        drives = np.zeros(n, bool)
        drives[:len(cars)] = [t.car.id in moving for t in cars]
        parked = ~drives
        parked[len(cars)] = False  # us: we carry on at the same speed
        v[parked] = 0
        policies = [engine.get_policy(t.car.name) for t in cars]
        top = np.array([getattr(p, "target_speed", 30) / 3.6 for p in policies] + [9.0] * (n - len(cars)))
        pull = np.array([self.PULL.get(type(t.car).__name__, 1.8) for t in cars] + [1.8] * (n - len(cars)))
        # a car changing lane right now still counts as being on the lane it is leaving
        rows, log = np.arange(n), [s.copy()]
        for _ in range(int(round(TIMES[-1] / self.DT))):
            k = np.minimum((s[:, None] >= until).sum(1), most - 1)
            on, along = which[rows, k], s - begin[rows, k]
            gap = along[None] - along[:, None]
            same = (on[:, None] == on[None]) & (gap > 0) & (gap < 30)
            far = along[None] + (length[on] - along)[:, None]
            then = leads[on][:, on] & (far > 0) & (far < 30) & ~same.any(1)[:, None]
            d = np.where(same, gap, np.where(then, far, np.inf))
            lead = d.argmin(1)
            d = d[rows, lead]
            want = 10 + 1.5 * v + v * (v - v[lead]) / (2 * math.sqrt(5))
            push = 1 - (v / top) ** 10 - np.where(np.isfinite(d), (want / np.maximum(d, 0.3)) ** 2, 0)
            a = np.where(push > 0, pull * push, np.maximum(13 * push, -10))
            new = np.where(drives, np.maximum(v + a * self.DT, 0), v)
            s = s + (v + new) / 2 * self.DT
            v = new
            log.append(s.copy())
        log, at = np.array(log), np.arange(len(log)) * self.DT
        out = {}
        for i, (t, p) in enumerate(zip(cars, paths)):
            s0, off = p.locate(t.xy)
            out[t.car.id] = slide_to_lane(p, s0 + np.interp(TIMES, at, log[:, i]) - log[0, i], off)
        return out


PREDICTORS = {"frozen": Frozen, "constant": ConstantSpeed, "rules": SeeingPlanner, "route": TrueRoute, "near_perfect": NearPerfect}
