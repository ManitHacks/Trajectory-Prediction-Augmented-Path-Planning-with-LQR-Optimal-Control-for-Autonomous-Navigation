"""Three ways to steer along the planned path: the planner's own rule, pure pursuit and LQR. Same path for all."""
import math

import numpy as np

from cmdrive.planner import wrap
from trajectory_lqr.lqr import LQR, Car

# Measured in the simulator: mass and size are its own numbers, grip is fitted to how much less than ideal the car turns
# (2% less at 30 km/h, 5% less at 78 km/h). It responds to steering about one 0.1 s step late.
EGO = Car(mass=1100, inertia=2183, front=1.05234, rear=1.4166, grip_front=4.3e5, grip_rear=4.3e5)


class Rule:
    """The planner's existing formula: follow the curve, correct offset and heading."""

    def __init__(self, gain=0.8):
        self.gain = gain

    def reset(self):
        pass

    def angle(self, planner, s, off, v, base):
        m, path, me = planner.m, planner.paths[planner.m.lane], planner.env.agent
        h = float(path.at(s)[1]) + math.atan2(m.slide, max(v, 1.0))
        bend = float(np.interp(s + planner.p.preview * v, path.s, path.curvature))
        error, turn = float(np.clip(off - m.offset, -1.0, 1.0)), float(wrap(me.heading_theta - h))
        k = self.gain / (1 + (v / 10) ** 2)
        return math.atan(base * (bend - k**2 * error - 1.8 * k * math.sin(turn)))


class PurePursuit:
    """Aim the rear axle at a point on the path, further ahead at higher speed."""

    def __init__(self, seconds=0.6, least=3.0):
        self.seconds, self.least = seconds, least

    def reset(self):
        pass

    def angle(self, planner, s, off, v, base):
        m, path, me = planner.m, planner.paths[planner.m.lane], planner.env.agent
        d = np.array([math.cos(me.heading_theta), math.sin(me.heading_theta)])
        wrong = off - planner.true_off  # error in where we think we are
        side = float(path.at(s)[1])
        rear = np.array(me.position, float) - d * me.REAR_WHEELBASE + wrong * np.array([-math.sin(side), math.cos(side)])
        ahead = max(self.least, self.seconds * v)
        xy, h = path.at(min(s - me.REAR_WHEELBASE + ahead, path.length))
        xy = xy + np.array([-math.sin(h), math.cos(h)]) * m.offset
        to = xy - rear
        dist = max(float(np.hypot(*to)), 1.0)
        return math.atan(2 * base * (d[0] * to[1] - d[1] * to[0]) / dist**2)


class Optimal:
    """LQR on the bicycle model, allowing for the car's one-step steering lag.

    With `trust` below 1, a steady-state Kalman filter first smooths our own offset: it predicts the offset from
    speed and heading, then moves only that fraction of the way to the measured one.
    """

    def __init__(self, side=1.0, turn=1.0, effort=10.0, delay=1, trust=1.0, car=EGO):
        self.lqr = LQR(car, q=(side, 0, turn, 0), r=effort, delay=delay)
        self.delay, self.trust = delay, trust

    def reset(self):
        self.sent, self.last_heading, self.guess = [0.0] * self.delay, None, None

    def angle(self, planner, s, off, v, base):
        m, path, me = planner.m, planner.paths[planner.m.lane], planner.env.agent
        h = float(path.at(s)[1]) + math.atan2(m.slide, max(v, 1.0))
        bend = float(np.interp(s + planner.p.preview * v, path.s, path.curvature))
        error, turn = float(np.clip(off - m.offset, -1.0, 1.0)), float(wrap(me.heading_theta - h))
        spin = 0.0 if self.last_heading is None else float(wrap(me.heading_theta - self.last_heading)) / 0.1
        self.last_heading = me.heading_theta
        now = float(np.interp(s, path.s, path.curvature))
        c = -EGO.rear * now  # sideways speed of the car's centre when it simply rolls round the bend
        if self.guess is not None:
            error = self.guess + self.trust * (error - self.guess)
        self.guess = error + 0.1 * (v * math.sin(turn) - c * v)
        angle = self.lqr.steer(v, error, v * math.sin(turn) - c * v, turn, spin - v * now, bend, self.sent)
        self.sent = (self.sent + [angle])[1:]
        return angle


STEERING = {"rule": Rule, "pure_pursuit": PurePursuit, "lqr": Optimal, "lqr_filter": Optimal}


def with_steering(planner, steering, own_error=None):
    """Swap the steering of a planner. Lane changes still follow the planner's smooth sideways slide.

    own_error: gives the error (m) in our own measured offset at each step.
    """
    def steer(s, off, v):
        m, me = planner.m, planner.env.agent
        planner.true_off, off = off, off + planner.own_error()
        speed = min(1.3, 0.35 * max(v, 0.5))
        aim = np.clip(-m.offset * 1.2, -speed, speed)
        m.slide += float(np.clip(aim - m.slide, -0.12, 0.12))
        m.offset += m.slide * 0.1
        angle = steering.angle(planner, s, off, v, me.FRONT_WHEELBASE + me.REAR_WHEELBASE)
        return float(np.clip(math.degrees(angle) / me.max_steering, -1, 1))

    planner._steer, planner.steering, planner.own_error = steer, steering, own_error or (lambda: 0.0)
    return planner
