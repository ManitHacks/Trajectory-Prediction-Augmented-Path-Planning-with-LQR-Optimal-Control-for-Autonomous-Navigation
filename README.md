# Trajectory Prediction-Augmented Path Planning with LQR-Based Optimal Control for Autonomous Navigation

A driving stack that tracks nearby cars with a **Kalman filter**, predicts their paths with an **LSTM**, plans a lane and speed around them, and steers with **LQR**. It drives in the [MetaDrive](https://github.com/metadriverse/metadrive) simulator, and the prediction part is also tested on real motorway traffic (NGSIM).

**The question:** when does better prediction of other cars lead to better driving, and does combining a Kalman filter with an LSTM get us there?

## Watch it drive

### 3D film

https://github.com/user-attachments/assets/06c0fb25-57ec-4a51-93e4-1fad49ec4d19

Our car (blue) changes lane, overtakes on both sides, crosses one junction and turns left at the next. [Full HD version](docs/media/blender_film.mp4).

The motion is recorded from the full system driving in MetaDrive, then rendered in Blender with added buildings, trees and sky. It is a showcase picked from about 100 simulated drives, with slower traffic and a higher speed limit for our car than in the tests below. It is not a test result.

### Same road, two drivers

https://github.com/user-attachments/assets/6c407da9-57c5-4e77-9e1f-85398d583ebf

The rule-based planner (left) and the full system (right). Blue: our car. Orange: where it expects the others to go.

**[Open the interactive version](https://manithacks.github.io/Trajectory-Prediction-Augmented-Path-Planning-with-LQR-Optimal-Control-for-Autonomous-Navigation/replay.html)** to pause, scrub and change speed in your browser.

## Main findings

- **On real traffic, the LSTM cuts the 5 s prediction error by 48%** against a constant-speed Kalman filter (3.4 m against 6.6 m RMSE).
- **Filtering before the LSTM helps only when sensing is noisy.** With added noise it is 5% better at 5 s; on the data as recorded it changes nothing.
- **The full system drives faster and more smoothly than the rule-based planner:** 18% faster, with about half the hard braking, in 120 paired simulated drives.
- **It is not shown to be safer.** The difference in crashes could be luck, and in driving the full system did not beat the Kalman-only or LSTM-only versions.

### Prediction on real cars (NGSIM)

RMSE after 5 s on cars never used in training, average of three training runs:

| Predictor | As recorded | With added sensor noise |
|---|---|---|
| Kalman filter, constant speed | 6.6 m | 7.0 m |
| LSTM alone | **3.4 m** | 3.7 m |
| Kalman filter, then LSTM | **3.4 m** | **3.5 m** |
| LSTM inside the Kalman filter | 3.4 m | 3.6 m |

The LSTM also sees the lanes and nearby cars. The Kalman filter does not.

### Driving in the simulator

120 drives each on unseen roads, with noisy sensing and a 30 km/h limit:

| Prediction | Steering | Arrived | Crashed | Speed | Hard brakes per drive |
|---|---|---|---|---|---|
| Rules | curve-following | 75.8% | 20.8% | 16.5 km/h | 1.97 |
| Kalman filter | LQR + filter | 80.0% | 17.5% | 19.5 km/h | 0.87 |
| LSTM alone | LQR + filter | 84.2% | 11.7% | 19.4 km/h | 0.96 |
| Kalman filter, then LSTM | LQR + filter | 81.7% | 16.7% | 19.4 km/h | 0.92 |

All tables, checks and limits are in [docs/RESULTS.md](docs/RESULTS.md). The original plan is in [docs/PLAN.md](docs/PLAN.md).

## How it works

| Step | Part | In | Out | Code |
|---|---|---|---|---|
| 1 | Kalman filter | Noisy positions of nearby cars | Smooth position, speed and acceleration | [`kalman.py`](trajectory_lqr/kalman.py) |
| 2 | LSTM | Last 3 s of each car, nearby cars and possible lanes | Several likely paths for the next 5 s | [`lstm.py`](trajectory_lqr/lstm.py), [`learned.py`](trajectory_lqr/learned.py) |
| 3 | Planner | Those paths and the map | A lane and speed that stay clear | [`planner.py`](cmdrive/planner.py) |
| 4 | LQR | Planned path and our own state | Steering | [`lqr.py`](trajectory_lqr/lqr.py), [`steering.py`](trajectory_lqr/steering.py) |

## Structure

```
cmdrive/           planner, simulator set-up and traffic scenarios
trajectory_lqr/    prediction, steering, experiments and film scripts
  results/         scores behind every table, as JSON, and the replay video
models/            the three trained LSTMs that drove the final test
tests/             automated tests
docs/              results, original plan, interactive replay and film
```

## Run it

Needs Python 3.10 to 3.12, and `ffmpeg` for the videos. Developed on an Apple M3 Mac. Run everything from the repository folder.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest
```

Drive with the full system:

```bash
.venv/bin/python -m trajectory_lqr.drive filter_first --steering lqr_filter --noise --scenarios junctions --roads 8 --out runs/try
```

Compare the steering methods, or make the side-by-side replay:

```bash
.venv/bin/python -m trajectory_lqr.steering_test compare --roads 16
.venv/bin/python -m trajectory_lqr.video --scenario junctions --road 2000 --out runs/replay.mp4
.venv/bin/python -m trajectory_lqr.replay_page --scenario junctions --road 2000 --out runs/replay.html
```

To retrain, record traffic with `trajectory_lqr.tracks`, then train with `trajectory_lqr.lstm`. New models go to `runs/trajectory_lqr`; set `TRAJECTORY_MODELS=runs/trajectory_lqr` to drive with them. For the real-traffic test, download the US-101 and I-80 parts of NGSIM and follow the steps at the top of [`ngsim.py`](trajectory_lqr/ngsim.py).

The `film_*.py` scripts replay a recorded drive as a 3D scene in Blender. The car models and scenery they need are not included.

## Limits

- All driving is in simulation, where cars follow simple rules. No real vehicle was involved.
- The LSTMs tested on NGSIM and the ones that drive in the simulator are trained separately.
- Lane changes are hard to predict: the version checked finds 29% of real ones.

## Data and credits

- **NGSIM:** U.S. Department of Transportation Federal Highway Administration (2016), Next Generation Simulation (NGSIM) Vehicle Trajectories and Supporting Data, http://doi.org/10.21949/1504477, CC BY-SA 3.0. The data itself is not included.
- **Simulator:** [MetaDrive](https://github.com/metadriverse/metadrive).
- **Film:** BMW from a Blender Foundation demo scene; Car Concept, a Khronos Group sample asset (CC BY 4.0); 130 by mononofu and Beetle/Fusca by soujagah on Sketchfab (CC BY 4.0); other vehicles from MetaDrive; scenery and sky from Poly Haven. Rendered in Blender.

## Licence

[MIT](LICENSE) for the code. NGSIM, MetaDrive and the 3D models seen in the film keep their own licences.
