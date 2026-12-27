"""Classical baseline: pure pursuit steering, with LiDAR used to brake for traffic."""
import math

import numpy as np

from cmdrive.envs import LIDAR_RANGE_M, LIDAR_RAYS

MAX_SPEED = 10.0  # m/s
MAX_LATERAL_ACC = 3.0  # m/s^2
COMFORT_BRAKE = 3.0  # m/s^2
STOP_GAP = 7.0  # m, from the car's centre to the obstacle
HALF_CORRIDOR = 1.3  # m, half the width of the path checked for obstacles


def lookahead_point(vehicle, distance, lane_index=None):
    """Point `distance` metres ahead on the centre of a lane (by default the one the car is in)."""
    nav = vehicle.navigation
    lanes = nav.current_ref_lanes
    if lane_index is None:
        lane_index = lanes.index(vehicle.lane) if vehicle.lane in lanes else 0
    lane = lanes[lane_index]
    along = max(0.0, lane.local_coordinates(vehicle.position)[0]) + distance
    if along > lane.length and nav.next_ref_lanes:
        along, lane = along - lane.length, nav.next_ref_lanes[min(lane_index, len(nav.next_ref_lanes) - 1)]
    return lane.position(along, 0)


def steer_to(vehicle, point):
    """Pure pursuit: steering action towards a point, and the curvature of that path."""
    dx, dy = point[0] - vehicle.position[0], point[1] - vehicle.position[1]
    alpha = math.atan2(dy, dx) - vehicle.heading_theta
    curvature = 2 * math.sin(alpha) / max(math.hypot(dx, dy), 1e-3)
    wheelbase = vehicle.FRONT_WHEELBASE + vehicle.REAR_WHEELBASE
    return math.degrees(math.atan(curvature * wheelbase)) / vehicle.max_steering, curvature


def front_gap(lidar):
    """Distance to the nearest LiDAR hit inside the car's path."""
    r = np.asarray(lidar) * LIDAR_RANGE_M
    a = np.arange(LIDAR_RAYS) * 2 * math.pi / LIDAR_RAYS
    hit = (r < LIDAR_RANGE_M * 0.999) & (np.cos(a) > 0) & (np.abs(r * np.sin(a)) < HALF_CORRIDOR)
    return float((r * np.cos(a))[hit].min()) if hit.any() else math.inf


def safe_speed(gap):
    """Fastest speed (m/s) that still allows a comfortable stop behind an obstacle."""
    return math.sqrt(2 * COMFORT_BRAKE * max(gap - STOP_GAP, 0.0))


def brake_for_traffic(action, obs, speed_kmh):
    """Keep another driver's steering, but slow down when LiDAR sees something in the way."""
    pedal = 0.5 * (safe_speed(front_gap(obs[-LIDAR_RAYS:])) - speed_kmh / 3.6)
    return np.array([action[0], np.clip(min(action[1], pedal), -1, 1)])


def act(env, obs):
    v = env.agent
    speed = v.speed_km_h / 3.6
    steer, curvature = steer_to(v, lookahead_point(v, 4.0 + 0.5 * speed))
    gap = front_gap(obs[-LIDAR_RAYS:])
    want = min(
        MAX_SPEED,
        math.sqrt(MAX_LATERAL_ACC / max(abs(curvature), 1e-3)),
        safe_speed(gap),
    )
    return np.clip([steer, 0.5 * (want - speed)], -1, 1)
