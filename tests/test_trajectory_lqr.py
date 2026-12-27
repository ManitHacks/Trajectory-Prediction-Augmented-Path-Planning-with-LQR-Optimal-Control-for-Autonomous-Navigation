"""Trajectory project: Kalman filter, LQR and predictors."""
import numpy as np
import pytest

from trajectory_lqr.kalman import Kalman
from trajectory_lqr.lqr import LQR, Car, model, riccati

CAR = Car(mass=1100, inertia=1800, front=1.05, rear=1.42, grip_front=80000, grip_rear=80000)


def test_riccati_solves_the_lqr_equation():
    A, B = model(CAR, 15.0, 0.1)
    Q, R = np.diag([1.0, 0, 1, 0]), np.array([[10.0]])
    P = riccati(A, B, Q, R)
    right = Q + A.T @ P @ A - A.T @ P @ B @ np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
    assert np.allclose(P, right, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("v", [2.0, 8.0, 22.0])
@pytest.mark.parametrize("delay", [0, 2])
def test_lqr_brings_the_car_back_and_holds_a_bend(v, delay):
    lqr, dt, bend = LQR(CAR, delay=delay), 0.1, 0.01
    a, b, cf, cr = CAR.front, CAR.rear, CAR.grip_front, CAR.grip_rear
    fine = 200
    x, queue = np.array([1.0, 0, 0, 0]), [0.0] * delay
    for _ in range(300):
        u = lqr.steer(v, *x, bend, queue)
        queue.append(u)
        used = queue.pop(0)
        for _ in range(fine):  # small Euler steps of the full equations, written out separately from model()
            y, yd, h, hd = x
            r = hd + v * bend
            vy = yd - v * h
            f_front, f_rear = cf * (used - (vy + a * r) / v), cr * (-(vy - b * r) / v)
            ydd = (f_front + f_rear) / CAR.mass - v * r + v * hd
            hdd = (a * f_front - b * f_rear) / CAR.inertia
            x = x + np.array([yd, ydd, hd, hdd]) * dt / fine
    assert abs(x[0]) < 0.02


def test_kalman_is_better_than_raw_speed_and_honest_about_it():
    rng = np.random.default_rng(0)
    dt, n, q, r = 0.1, 60, 1.5, 0.15
    kf = Kalman(2, q=q, r=r, dt=dt)
    noise = rng.multivariate_normal(np.zeros(2), kf.Q, (500, n, 2))
    x = np.zeros((500, 2, 2))
    x[..., 1] = rng.normal(0, 8, (500, 2))
    true = []
    for k in range(n):
        x = x @ kf.A.T + noise[:, k]
        true.append(x)
    true = np.stack(true, 1)
    seen = true[..., 0] + rng.normal(0, r, true[..., 0].shape)
    est, P, surprise = kf.run(seen)
    raw = (seen[:, -1] - seen[:, -2]) / dt
    error = est[:, -1, :, 1] - true[:, -1, :, 1]
    assert error.std() < 0.5 * (raw - true[:, -1, :, 1]).std()
    assert error.std() == pytest.approx(np.sqrt(P[1, 1]), rel=0.1)
    assert surprise[10:].mean() == pytest.approx(1.0, rel=0.05)


def test_live_tracker_matches_the_training_data():
    from trajectory_lqr.learned import Tracker
    from trajectory_lqr.tracks import GAP, PAST, fill, rough_speed, sense, smooth
    rng = np.random.default_rng(1)
    true = np.cumsum(rng.normal(0.8, 0.05, (60, 2)), 0)
    seen = sense(true, rng, True)
    assert np.isnan(seen).any()
    tracker = Tracker()
    for now, z in enumerate(seen):
        tracker.see(now, {} if np.isnan(z[0]) else {"car": z})
    car, (pos, vel, acc), raw = tracker.cars["car"], smooth(seen), fill(seen)
    back = 59 - np.arange(PAST)[::-1] * GAP
    assert np.allclose(Tracker.past(car["pos"]), pos[back])
    assert np.allclose(Tracker.past(car["vel"]), vel[back])
    assert np.allclose(Tracker.past(car["raw"]), raw[back])
    assert np.allclose(car["x"][:, 2], acc[-1])
    assert np.allclose(Tracker.rough(car["raw"]), rough_speed(raw)[-1])


def test_projection_and_back_on_a_curve():
    from cmdrive.planner import Path
    from trajectory_lqr.tracks import project, where
    path = Path.through([(30 * np.sin(a), 30 - 30 * np.cos(a)) for a in np.arange(0, 1.5, 1 / 30)])
    along, across = np.array([5.0, 15.0, 30.0]), np.array([0.5, -1.0, 2.0])
    xy, _ = where(path, 2.0, along, across)
    s, d, _ = project(path, xy)
    assert np.allclose(s, along + 2, atol=0.1) and np.allclose(d, across, atol=0.05)


def test_smoothing_our_own_position_keeps_lqr_steering_calm():
    from trajectory_lqr.steering_test import drive
    options = dict(side=0.3, turn=0.3, effort=3.0)
    plain, smooth = (drive(("lqr_filter", dict(options, trust=t), 30, "noisy", [1000]))[0] for t in (1.0, 0.2))
    assert smooth["arrived"] and smooth["sideways_jerk"] < 0.5 * plain["sideways_jerk"]
    assert smooth["offset_rms"] < plain["offset_rms"] + 0.02


def test_near_perfect_prediction_beats_constant_speed():
    from cmdrive.eval_city import clear_start, scenario
    from cmdrive.planner import Params
    from trajectory_lqr.predictors import PREDICTORS
    env = scenario("flow", "train")
    try:
        env.reset(seed=1003)
        clear_start(env)
        driver, *others = [PREDICTORS[k](env, Params()) for k in ("rules", "constant", "near_perfect")]
        for p in (driver, *others):
            p.reset()
        errors, asked = {0: [], 1: []}, []
        for k in range(200):
            action = driver.act()
            if k % 10 == 0 and k < 160:
                for i, p in enumerate(others):
                    p.m = driver.m
                    asked += [(i, k + 30, t.car, p.predict(t)[0][0][11]) for t in p.things() if t.lane is not None and t.speed > 0.5]
            env.step(action)
            for i, when, car, xy in asked:
                if when == k + 1 and car.id in env.engine.get_objects():
                    errors[i].append(np.hypot(*(xy - car.position)))
        assert len(errors[0]) > 20 and np.median(errors[1]) < 0.5 * np.median(errors[0])
    finally:
        env.close()


def test_real_traffic_inputs_never_see_the_future(tmp_path, monkeypatch):
    """Cut the recording off at the current moment: nothing the LSTM is given may change."""
    import json

    from trajectory_lqr import ngsim
    monkeypatch.setattr(ngsim, "RESULTS", tmp_path)
    (tmp_path / "kalman.json").write_text(json.dumps(dict(chosen_for_speed=dict(order=2, q=2, r=0.15), chosen_with_noise=dict(order=2, q=0.5, r=0.15))))
    rng, t = np.random.default_rng(0), np.arange(200) / 10
    rows = []
    for car in range(12):
        lane = car % 3 + 1
        y = 5 + 25 * (car // 3) + (6 + rng.random()) * t + np.cumsum(rng.normal(0, 0.02, 200))
        rows.append(np.stack([y, 3.6 * (lane - 0.5) + 0.2 * np.sin(t + car)], 1))
    f = tmp_path / "road.npz"
    np.savez(f, car=np.arange(12), first=np.zeros(12, int), size=np.full(12, 200), xy=np.concatenate(rows).astype(np.float32),
             length=np.full(12, 4.5, np.float32), truck=np.zeros(12, bool), lane=np.repeat(np.arange(12) % 3 + 1, 200).astype(np.int8))
    now, back = 100, 100 - np.arange(ngsim.PAST)[::-1] * ngsim.GAP

    def inputs(cut):
        rec = ngsim.Recording(f)
        if cut:
            rec.xy[:, now + 1:] = 1e4
        who, lane = np.arange(12), rec.lane[:, now].astype(int)
        out = []
        for noisy in (False, True):
            s = ngsim.views(rec, np.random.default_rng(1), noisy)
            for h in ("raw", "kf"):
                pos, vel = s[h]
                out += ngsim.features(rec, now, pos[:, back], vel[:, now], None if h == "raw" else vel[:, back], pos[:, now],
                                      np.stack([lane, lane, lane], 1), who, np.ones((12, 3), bool))
            out.append(s["accel"][:, now])
        return out

    whole, cut = inputs(False), inputs(True)
    assert all(np.abs(a).max() > 0 for a in whole)
    assert all(np.array_equal(a, b) for a, b in zip(whole, cut))
