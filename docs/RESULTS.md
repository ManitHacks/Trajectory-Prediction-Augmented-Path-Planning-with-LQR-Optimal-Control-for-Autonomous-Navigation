# Results

27 December 2026. Phases 0 to 4 are in the MetaDrive simulator. The filter and the LSTMs were then tested separately on real motorway traffic (NGSIM). No driving has been tested with real traffic.

| Phase | Status |
|---|---|
| 0. Does prediction matter? | Done |
| 1. Kalman filter | Done, in the simulator and on NGSIM |
| 2. LSTM | Done, in the simulator and on NGSIM, with three training runs per design |
| 3. LQR steering | Done |
| 4. Everything together | Done |
| 5. Write-up and video | This file and [`replay.mp4`](../trajectory_lqr/results/replay.mp4) |

## Phase 0: does better prediction improve driving?

**It depends on the traffic.** Same planner and same roads; only the prediction of other cars changes. Perfect sensing, training roads from 1100 up.

Original hard scenarios, 200 drives each:

| Prediction | Arrived | Crashed | Speed |
|---|---|---|---|
| None (cars frozen) | 54% | 33.5% | 17.8 km/h |
| Constant speed | 69% | 19.5% | 18.0 km/h |
| Today's rules | 77% | 9.5% | 17.1 km/h |
| True route known | 76% | 9.0% | 17.6 km/h |
| Near-perfect | 76.5% | 10.0% | 18.5 km/h |

- Prediction clearly matters up to today's rules. Beyond that, even near-perfect prediction changes neither arrivals nor crashes.
- So we moved to harder traffic, as planned: junction maps, dense flowing traffic, and junctions with cars at 50 km/h. 96 drives each:

| Prediction | Arrived | Crashed | Speed | Hard brakes per drive |
|---|---|---|---|---|
| Today's rules | 57% | 37.5% | 14.5 km/h | 1.9 |
| Near-perfect | 71% | 28% | 21.1 km/h | 0.5 |

- The gain in arrivals is unlikely to be luck (p = 0.02). The drop in crashes could be (p = 0.11).
- "Near-perfect" knows each car's route and the simulator's driving rules. It is typically 1.5 m off after 5 s, against 5.7 m for today's rules. It is not a true upper limit.
- This differs from the plan, which said to replay recorded futures. Those stop being true once cars react to us.

## Phase 1: Kalman filter

Position noise 0.15 m, 5% of sightings lost. Settings chosen on roads 1000-1014, scored on 1100-1114.

| Speed estimate | Error |
|---|---|
| Last two sightings | 3.63 m/s |
| Movement over 0.5 s | 0.96 m/s |
| Kalman filter, constant acceleration | **0.73 m/s** |

Its stated uncertainty is honest: 0.96, where 1.0 is ideal. Used alone to forecast, it is about 16 m off after 5 s at best.

## Phase 2: LSTM

Trained on roads 1000-1099, scored on roads 1100-1119. Noisy sensing. Average of three training runs, position error in metres:

| Predictor | RMSE 1 / 3 / 5 s | Typical (median) 1 / 3 / 5 s |
|---|---|---|
| Kalman filter, straight on | 1.30 / 6.66 / 14.61 | 0.81 / 4.14 / 9.95 |
| Kalman filter, along the first lane | 1.10 / 5.25 / 11.56 | 0.54 / 2.27 / 5.05 |
| LSTM alone | 0.84 / 3.63 / 8.01 | 0.32 / 0.91 / 1.97 |
| **Kalman filter, then LSTM** | **0.79 / 3.53 / 7.83** | **0.29 / 0.82 / 1.77** |
| LSTM inside the Kalman filter | 0.83 / 3.64 / 8.01 | 0.36 / 0.94 / 2.05 |

- **Filtering first helps, but only a little:** 2-6% lower RMSE than the LSTM alone. All three runs beat all three LSTM-alone runs at 1, 3 and 5 s, narrowly at 5 s.
- **Putting the LSTM inside the filter did not help here.**
- **Where a car has several possible ways to go, the LSTM picks the right one 67% of the time.** Lane choice is its main weakness.
- The LSTMs also see nearby cars and the lanes. The Kalman rows do not, so the large gap is not due to the LSTM alone.

With perfect sensing (same roads, average of three training runs):

| Predictor | RMSE 1 / 3 / 5 s | Typical (median) 1 / 3 / 5 s |
|---|---|---|
| **LSTM alone** | **0.59 / 3.29 / 7.59** | 0.14 / 0.69 / 1.72 |
| Kalman filter, then LSTM | 0.64 / 3.37 / 7.67 | 0.15 / 0.71 / 1.68 |
| LSTM inside the Kalman filter | 0.66 / 3.39 / 7.71 | 0.17 / 0.79 / 1.75 |

- **The filter only helps when sensing is noisy.** With perfect positions, filtering first is slightly worse at 1 and 3 s in all three runs, and about level at 5 s.
- **Corrected:** the "inside" row first read 0.71 / 3.58 / 7.98. That model was being given the noisy filter's acceleration even with perfect sensing. It was fixed and retrained. Its noisy-sensing scores and all the driving results were unaffected.
- **Noise explains little of the 5 s error.** Removing it only takes the LSTM alone from 8.0 to 7.6 m. Most of the error is not knowing what the driver will do.

## Phase 3: LQR steering

16 empty roads (1150-1165). All methods tuned on other roads with the same score. Average distance from the planned path (RMS), and sideways jerk (lower is smoother):

| Steering | Normal, 30 km/h | Normal, 60 km/h limit | Noisy position, 60 km/h limit |
|---|---|---|---|
| Current rule | 14.8 cm, 1.2 | 17.2 cm, 3.6 | 17.2 cm, 7.4 |
| Pure pursuit | 4.6 cm, 0.9 | 8.6 cm, 2.5 | 9.7 cm, 6.2 |
| LQR | 3.4 cm, 0.8 | 3.8 cm, 2.4 | 4.3 cm, 17.6 |
| **LQR + Kalman filter** | 3.9 cm, 0.7 | 3.8 cm, 2.3 | **4.0 cm, 3.3** |

- **LQR tracks best,** also with 50% more weight and with less grip.
- **LQR needs the filter when position is noisy.** Without it the steering is very jerky.
- **Weak spot: an unexpected 0.2 s steering delay.** At the 60 km/h limit no method copes: plain LQR finishes 56% of roads and LQR + filter 38%. At 30 km/h plain LQR finishes all and LQR + filter 88%.
- Bends keep the average speed near 40 km/h even with a 60 km/h limit, so this is not a real 60 km/h test.

## Phase 4: everything together

Noisy sensing, 30 km/h limit, 120 drives per driver: 60 junction and 60 dense-flow roads (2000-2059). Nothing was tuned on these roads and they were scored once. LSTM drivers use the first of the three training runs.

| Prediction | Steering | Arrived | Crashed | Jam or timeout | Speed | Hard brakes per drive | Distance from lane centre |
|---|---|---|---|---|---|---|---|
| Today's rules | current | 75.8% | 20.8% | 3.3% | 16.5 km/h | 1.97 | 10.1 cm |
| Today's rules | LQR + filter | 76.7% | 15.0% | 8.3% | 16.4 km/h | 1.77 | 6.4 cm |
| Kalman filter | LQR + filter | 80.0% | 17.5% | 2.5% | 19.5 km/h | 0.87 | 7.4 cm |
| LSTM alone | LQR + filter | 84.2% | 11.7% | 4.2% | 19.4 km/h | 0.96 | 7.4 cm |
| **Kalman filter, then LSTM** | **LQR + filter** | 81.7% | 16.7% | 1.7% | 19.4 km/h | 0.92 | 7.2 cm |
| Kalman filter, then LSTM | current | 79.2% | 18.3% | 2.5% | 19.3 km/h | 0.94 | 11.6 cm |

**Shown: the full system is faster and smoother than today's planner.** Differences on the same roads, with 95% ranges:
- Speed: +2.9 km/h (2.2 to 3.8).
- Hard brakes: 1.05 fewer per drive (0.65 to 1.46), about half.
- Distance from lane centre: about 3 cm less (2 to 4).

**Not shown:**
- **That the full system is safer or arrives more often than today's planner.** Arrivals +6 points (p = 0.14), crashes -4 points (p = 0.36). Both could be luck.
- **That the LSTM drives better than the Kalman filter alone.** The full system and the Kalman + LQR driver are level on every measure, although the LSTM's forecasts are much more accurate.
- **That combining the filter and LSTM beats the LSTM alone.** LSTM alone had the best arrival and crash figures here, but the difference from the full system could be luck (crashes p = 0.21).

LSTM alone did crash less than today's planner (p = 0.035). That is one of five comparisons with today's planner, so it needs fresh roads to confirm it.

**Where the gains come from:** the speed and braking gains appear as soon as today's rules are replaced by any of the three new predictors. The lane-keeping gain comes from LQR. More than half of the full system's crashes happened while our car was standing still.

### Replay

[`replay.mp4`](../trajectory_lqr/results/replay.mp4) shows junction road 2000, the first one, for today's planner and the full system side by side. Both arrive, in 46.8 s and 41.2 s, matching the scored drives. It is one example, not evidence.

## Real traffic: NGSIM motorways

Six recordings of about 16 minutes from US-101 and I-80, 11,779 cars. Within each recording the first 70% of cars train, the next 10% are for choices and the last 20% test (194,997 test moments). Position error, RMSE in metres at 1 / 3 / 5 s, average of three training runs:

| Predictor | As recorded | With added sensor noise (0.15 m, 5% lost) |
|---|---|---|
| Kalman filter, constant speed | 0.75 / 3.13 / 6.61 | 0.92 / 3.40 / 6.97 |
| LSTM alone | **0.58 / 1.86 / 3.42** | 0.74 / 2.09 / 3.72 |
| Kalman filter, then LSTM | 0.59 / 1.87 / 3.42 | **0.70 / 1.97 / 3.53** |
| LSTM inside the Kalman filter | 0.61 / 1.90 / 3.44 | 0.71 / 2.00 / 3.59 |

- **The LSTM is far better than the Kalman filter alone on real cars:** 48% less error at 5 s. The LSTM also sees lanes and nearby cars. The filter does not.
- **Filtering first helps only when sensing is noisy, as in the simulator.** With added noise it is 5% better at 5 s, in all three runs and all six recordings. On the data as recorded it changes nothing.
- **The LSTM inside the filter is never the best,** but with added noise it does beat the LSTM alone.
- **It still works on a motorway it has never seen.** One training run each way, as recorded, RMSE at 5 s:

| Trained on, tested on | Kalman filter | LSTM alone | Kalman filter, then LSTM |
|---|---|---|---|
| US-101, I-80 | 6.06 | 3.94 | 4.36 |
| I-80, US-101 | 7.30 | 3.81 | 3.83 |

- **Lane changes are still mostly missed.** Only 2.1% of test moments end in another lane. The filter-first LSTM with added noise (first run) finds 29% of those, and 23% of the changes it predicts do not happen.

**Checks**
- The Kalman filter lands on the published figures: 0.73 / 3.12 / 6.58 with the settings best for forecasting, against [0.75 / 3.16 / 6.70](https://arxiv.org/pdf/1908.11472).
- Published models that see surrounding cars reach [3.6-4.7 m at 5 s](https://arxiv.org/pdf/1912.11676). Ours is in that region, but the numbers are not directly comparable: our split, sampling and inputs differ in detail.
- Replacing every future position with nonsense changes none of the LSTM's inputs. This is one of the project's tests.
- The filter had to be retuned. The simulator's settings are 17 m off at 5 s on real cars.

**Limits**
- These LSTMs were trained on motorways. The ones that drive in the simulator are separate and were not tested on real cars.
- NGSIM positions were extracted from video and are very smooth from frame to frame, so "as recorded" is probably cleaner than live sensors on a car. The added noise is simulated.

Data: U.S. Department of Transportation Federal Highway Administration (2016), Next Generation Simulation (NGSIM) Vehicle Trajectories and Supporting Data, http://doi.org/10.21949/1504477, accessed 2026-12-27, CC BY-SA 3.0. The 704,000 exact repeats in the US-101 file were dropped.
