"""Kalman filters that turn noisy positions of a car into position, speed and acceleration, with uncertainty."""
import numpy as np


class Kalman:
    """One or many cars at once, x and y treated alike. order 2: constant speed; order 3: constant acceleration.

    State per axis: position, speed (and acceleration). `q` is how strongly the highest term may change
    (m/s^2 or m/s^3 per sqrt(Hz)); `r` is the position error (m).
    """

    def __init__(self, order=2, q=1.5, r=0.15, dt=0.1):
        self.order, self.r2, self.dt = order, r * r, dt
        t = dt
        if order == 2:
            self.A = np.array([[1, t], [0, 1.0]])
            self.Q = q * q * np.array([[t**3 / 3, t**2 / 2], [t**2 / 2, t]])
        else:
            self.A = np.array([[1, t, t * t / 2], [0, 1, t], [0, 0, 1.0]])
            self.Q = q * q * np.array([[t**5 / 20, t**4 / 8, t**3 / 6], [t**4 / 8, t**3 / 3, t**2 / 2], [t**3 / 6, t**2 / 2, t]])

    def start(self, xy):
        """xy: (..., 2) first positions."""
        x = np.zeros((*np.shape(xy)[:-1], 2, self.order))
        x[..., 0] = xy
        P = np.diag([self.r2, 10.0**2, 3.0**2][: self.order])
        return x, P

    def predict(self, x, P):
        return x @ self.A.T, self.A @ P @ self.A.T + self.Q

    def update(self, x, P, xy):
        """Returns the corrected state and covariance, and the squared surprise per axis (1 on average if honest)."""
        S = P[0, 0] + self.r2
        K = P[:, 0] / S
        miss = np.asarray(xy) - x[..., 0]
        return x + miss[..., None] * K, P - np.outer(K, P[0]), miss**2 / S

    def run(self, track):
        """track: (..., T, 2). Returns states (..., T, 2, order), the last covariance, and mean squared surprise."""
        x, P = self.start(track[..., 0, :])
        out, surprise = [x], []
        for k in range(1, track.shape[-2]):
            x, P = self.predict(x, P)
            x, P, e = self.update(x, P, track[..., k, :])
            out.append(x)
            surprise.append(e)
        return np.stack(out, -3), P, np.array(surprise)

    def forecast(self, x, P, seconds):
        """Positions (..., N, 2) and their standard deviation (N,) at the given times ahead."""
        xy, sd, t = [], [], 0.0
        for goal in seconds:
            while t < goal - 1e-9:
                x, P = self.predict(x, P)
                t += self.dt
            xy.append(x[..., 0])
            sd.append(np.sqrt(P[0, 0]))
        return np.stack(xy, -2), np.array(sd)
