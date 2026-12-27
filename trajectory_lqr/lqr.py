"""LQR steering on the standard bicycle model with tyre slip, with a feedforward term for the road's curve."""
import math
from dataclasses import dataclass

import numpy as np


def expm(M):
    """Matrix exponential: shrink the matrix, sum the series, then square back up."""
    k = max(0, int(np.ceil(np.log2(max(np.abs(M).sum(1).max(), 1e-9)))) + 4)
    M, out, term = M / 2**k, np.eye(len(M)), np.eye(len(M))
    for i in range(1, 12):
        term = term @ M / i
        out = out + term
    for _ in range(k):
        out = out @ out
    return out


def riccati(A, B, Q, R, rounds=100):
    """Solve the discrete LQR equation by the structured doubling method, which converges in a few rounds."""
    n, G, P = len(A), B @ np.linalg.solve(R, B.T), Q.copy()
    for _ in range(rounds):
        W = np.linalg.inv(np.eye(n) + G @ P)
        new = P + A.T @ P @ W @ A
        A, G = A @ W @ A, G + A @ W @ G @ A.T
        done = np.abs(new - P).max() < 1e-10 * np.abs(new).max()
        P = new
        if done:
            return (P + P.T) / 2
    raise RuntimeError("LQR equation did not converge")


@dataclass
class Car:
    mass: float
    inertia: float
    front: float  # m, centre of mass to front axle
    rear: float
    grip_front: float  # N/rad for the whole axle
    grip_rear: float

    @property
    def base(self):
        return self.front + self.rear

    @property
    def understeer(self):
        return self.mass * (self.rear / self.grip_front - self.front / self.grip_rear) / self.base


def model(car, v, dt):
    """State: sideways error, its rate, heading error, its rate. Input: steering angle. Discrete (A, B)."""
    m, I, a, b, cf, cr = car.mass, car.inertia, car.front, car.rear, car.grip_front, car.grip_rear
    v = max(v, 1.0)
    A = np.array([
        [0, 1, 0, 0],
        [0, -(cf + cr) / (m * v), (cf + cr) / m, (-cf * a + cr * b) / (m * v)],
        [0, 0, 0, 1],
        [0, -(cf * a - cr * b) / (I * v), (cf * a - cr * b) / I, -(cf * a * a + cr * b * b) / (I * v)]])
    B = np.array([[0], [cf / m], [0], [cf * a / I]])
    # exact discretisation: at low speed the tyre terms are far too fast for a simple Euler step
    M = np.zeros((5, 5))
    M[:4, :4], M[:4, 4:] = A * dt, B * dt
    M = expm(M)
    return M[:4, :4], M[:4, 4:]


class LQR:
    """Gains are solved once on a grid of speeds and looked up while driving."""

    def __init__(self, car, dt=0.1, q=(1.0, 0.0, 1.0, 0.0), r=10.0, delay=0, speeds=np.arange(1, 36, 1.0)):
        self.car, self.speeds, self.delay = car, speeds, delay
        gains = []
        for v in speeds:
            A, B = model(car, v, dt)
            Q = np.diag(q).astype(float)
            if delay:  # remember steering commands that have not taken effect yet
                n = 4 + delay
                A2, B2, Q2 = np.zeros((n, n)), np.zeros((n, 1)), np.zeros((n, n))
                A2[:4, :4], A2[:4, 4:5], Q2[:4, :4] = A, B, Q
                for i in range(delay - 1):
                    A2[4 + i, 5 + i] = 1
                B2[-1, 0] = 1
                A, B, Q = A2, B2, Q2
            P = riccati(A, B, Q, np.array([[r]]))
            gains.append(np.linalg.solve(r + B.T @ P @ B, B.T @ P @ A)[0])
        self.gains = np.array(gains)

    def steer(self, v, side, side_rate, turn, turn_rate, bend, pending=()):
        """Steering angle (rad). side: m left of the path; turn: heading error; bend: path curvature (1/m)."""
        k = np.array([np.interp(v, self.speeds, g) for g in self.gains.T])
        car, v = self.car, max(v, 1.0)
        hold = car.base * bend + car.understeer * v * v * bend  # steering that holds this bend with no error
        slip = car.rear * bend - car.front * car.mass * v * v * bend / (car.grip_rear * car.base)  # nose-in angle in the bend
        x = np.array([side, side_rate, turn + slip, turn_rate] + [p - hold for p in list(pending)[-self.delay:]] if self.delay
                     else [side, side_rate, turn + slip, turn_rate])
        return float(hold - k @ x)
