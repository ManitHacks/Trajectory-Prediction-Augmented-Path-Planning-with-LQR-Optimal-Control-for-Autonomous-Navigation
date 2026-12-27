"""MetaDrive environments with separate training and test roads."""
import numpy as np
from metadrive.envs import MetaDriveEnv

# Each seed is one generated road with its own traffic. The two ranges never overlap.
SPLITS = {"test": (0, 100), "train": (1000, 200)}  # split: (first seed, number of roads)

OUTCOMES = ("arrive_dest", "crash", "out_of_road", "max_step")
LIDAR_RAYS = 240  # the last 240 observation values; ray 0 points straight ahead
LIDAR_RANGE_M = 50.0


def make_env(split="train", **overrides):
    """LiDAR, ego state and route observation (259 values); steering and throttle actions."""
    first, count = SPLITS[split]
    config = dict(
        start_seed=first,
        num_scenarios=count,
        map=3,  # road blocks per map, such as curves, ramps, roundabouts and intersections
        traffic_density=0.1,
        horizon=1000,  # 100 s of driving
        use_render=False,
        log_level=50,
    )
    config.update(overrides)
    if config["map"] is None:  # MetaDrive accepts either `map` or `map_config`, not both
        del config["map"]
    return MetaDriveEnv(config)


def limit_speed(action, speed_kmh, max_kmh):
    """Ease off the throttle, then brake, as the car reaches max_kmh. Steering is unchanged."""
    return np.array([action[0], np.clip(min(action[1], 0.15 * (max_kmh - speed_kmh)), -1, 1)])
