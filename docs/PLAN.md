# Trajectory prediction + path planning + LQR: project plan

Written 27 December 2026, before anything was built, and kept as the original plan. Phases 0 to 4 and the real-traffic (NGSIM) checks have since been run: see [RESULTS.md](RESULTS.md) for the findings and for what changed.

## The question

**When does better prediction of other cars lead to better driving, and does combining a Kalman filter with an LSTM get us there?**

Combined methods are often described as better than single ones. We test that instead of assuming it, so the project is useful whichever way it comes out.

## How the parts fit together

| Step | Part | In | Out |
|---|---|---|---|
| 1 | Kalman filter | Noisy positions of nearby cars | Smooth position, speed and acceleration, with uncertainty |
| 2 | LSTM | Last 3 s of each car, plus the lanes it could follow | Several possible paths for the next 5 s, with probabilities |
| 3 | Planner | Those paths, the map, our own state | Lane and speed that stay clear |
| 4 | LQR | Planned path, our own state | Steering |

**Two ways to combine the Kalman filter and the LSTM. We test both.**

- **Filter first:** the Kalman filter cleans the history, then the LSTM predicts. Simple.
- **LSTM inside the filter:** the LSTM predicts how each car's acceleration changes, and the Kalman filter's motion equations turn that into a path. Paths stay physically smooth and come with uncertainty.

## What earlier work says

**The gain from combining them is real but small.** Position error (RMSE, metres) on NGSIM motorway data, from [Mercat et al.](https://arxiv.org/pdf/1908.11472), Tables I and III:

| Method | 1 s | 3 s | 5 s |
|---|---|---|---|
| Kalman filter, constant speed | 0.75 | 3.16 | 6.70 |
| LSTM | 0.67 | 2.86 | 6.26 |
| LSTM inside a Kalman filter | 0.68 | 2.72 | 5.95 |

- **Filtering first may not help a plain LSTM.** In a [Chalmers thesis](https://odr.chalmers.se/bitstreams/442b62da-ba2c-4841-a6e5-05527d963e22/download) on highD, the basic LSTM's 5 s error was 1.80 m with and without the filter. Its best model, which also looks at nearby lanes, went from 1.18 to 1.09 m.
- **Seeing the surrounding cars helps more.** Models that do so reach 3.6-4.7 m at 5 s on NGSIM ([review](https://arxiv.org/pdf/1912.11676), Table IV).
- **Better prediction may not improve driving.** For one strong planner on nuPlan, [closed-loop scores](https://arxiv.org/pdf/2510.15505) were 41 with no prediction, 92.8 with constant speed and 93.8 with perfect prediction.
- **It depends on the planner.** In [another nuPlan study](https://arxiv.org/html/2505.05638v2), a planner that handles several possible futures went from 0.75 with simple prediction to 0.88 with perfect prediction. Ours also handles several futures.

## What we already have

- **`cmdrive/planner.py`** predicts with hand-written rules and steers with a curve-following formula. Prediction (`predict`) and steering (`_steer`) are separate methods, so each can be swapped out. `predict` sees one moment only, so we must add tracking of each car over time.
- **`cmdrive/eval_city.py`** has six traffic types, crash analysis and simulated sensor noise.
- **Baseline to beat:** the planner alone arrives in 81% of 300 test drives and crashes in 6%, 0.12 m off the lane centre at 30 km/h.

### Measured on 27 December 2026

**Simulated traffic leaves room for a better predictor.** Error in metres over 1,571 five-second windows, on 12 training roads:

| Predictor | Typical (median) 1 / 3 / 5 s | RMSE 1 / 3 / 5 s |
|---|---|---|
| Constant speed, straight ahead | 0.7 / 4.8 / 11.6 | 1.2 / 7.4 / 16.3 |
| Follow the first possible lane | 0.4 / 2.7 / 5.9 | 1.1 / 5.9 / 13.6 |
| Best of the planner's guesses, picked afterwards | 0.3 / 1.4 / 2.8 | 0.7 / 3.1 / 5.9 |

- In 55% of windows the car turned. An LSTM that sees only past positions cannot know which way a car will turn, so ours needs the possible lanes as input and several paths as output.
- The last row is not a real predictor: it uses the answer to choose. It shows what choosing the right lane would be worth.
- This is a quick check: cars and windows overlap, and it says nothing yet about driving.

**The Mac is enough.** A small LSTM (52,000 parameters) trains on 1 million examples for 20 passes in about 3 minutes on the M3's GPU. Predicting 20 cars takes under 1 ms. No cloud GPU is needed.

## Data

| Source | Use | Access |
|---|---|---|
| MetaDrive traffic | Train the predictor used for driving | Ready; we record it |
| [NGSIM](https://catalog.data.gov/dataset/next-generation-simulation-ngsim-vehicle-trajectories-and-supporting-data) | Test prediction on real cars and compare with published numbers | Public, CC BY-SA 3.0. Positions are noisy |
| [highD](https://www.levelxdata.com/highd-dataset) | Second, cleaner real test | Free for students; form checked by hand, so apply early |

Simulated cars follow simple rules, so a good score there does not show the LSTM understands real drivers. NGSIM is there for that. NGSIM's motorways have no city junctions, so the two models are trained and reported separately.

## Phases

Each phase ends with a check that decides what comes next.

### Phase 0: does prediction matter in our simulator?
Run the current planner with four predictors: none (cars frozen), constant speed, today's rules, and near-perfect (each car's recorded future).
- **Check:** compare arrivals, crashes, hard brakes and closest gaps.
- **If near-perfect is no better than today's rules,** move to harder traffic (denser, faster, more merging) before building the LSTM.
- **Caution:** recorded futures stop being exact once cars react to us, so this is an estimate of the ceiling.

### Phase 1: Kalman filter
Track each car from noisy positions. Compare constant-speed and constant-acceleration versions.
- **Check:** speed error is lower than from raw differences, and the stated uncertainty matches the real error. On NGSIM, land close to the published 0.75 / 3.16 / 6.70 m.

### Phase 2: LSTM and the two combinations
Train the plain LSTM, filter first, and LSTM inside the filter. Three training seeds each, on clean and noisy input.
- **Check:** the combination beats both the Kalman filter alone and the LSTM alone at 3 s and 5 s, by more than the spread between seeds.
- Split by whole roads or recording periods. Overlapping windows in both training and test would make scores look better than they are.

### Phase 3: LQR steering
Model: sideways error, heading error and their rates, with gains that change with speed, plus a term for the road's curve. Without that term LQR settles off-centre in bends.
- **Compare with:** pure pursuit and the current steering, on the same paths.
- **Test at 30, 60 and 80 km/h,** and with wrong vehicle mass, less grip and delayed steering. At 30 km/h current steering is already 0.12 m off centre, so LQR has little to gain there.
- **Check:** lower error without rougher steering.
- **Optional:** automatic tuning of the LQR weights.

### Phase 4: everything together
Change one part at a time so we know what caused any gain:

| Driver | Prediction | Steering |
|---|---|---|
| A | Today's rules | Current |
| B | Kalman filter alone | LQR |
| C | LSTM alone | LQR |
| D | Kalman filter + LSTM | LQR |
| E | Kalman filter + LSTM | Current |

- Tune on training roads 1000-1199. Score once on new roads 2000-2099; roads 0-99 have already been used.
- Run with clean and with noisy sensing. Noise is where the Kalman filter should matter most.
- **Drives needed:** showing that crashes fell from 6% to 3% takes about 750 drives per driver. With fewer, rely on arrivals, hard brakes and closest gaps.

### Phase 5: write-up
Results tables, a replay video, a README, and a project description that matches what we found. CARLA can be added once the GPU is available; nothing here depends on it.

## Main risks

| Risk | What we do |
|---|---|
| Better prediction does not improve driving | Phase 0 finds out first. It is still a valid result |
| LSTM inside the filter trains badly | Mercat et al. saw this with a bicycle model, so start with simple motion equations |
| LQR shows no gain at low speed | Test at higher speeds and with a wrong vehicle model |
| The LSTM only learns the simulator's rules | Report NGSIM results separately |
| 8 GB of memory | Small models, and at most a few simulators at once |

## Not included

Cameras and object detection, pedestrians, real vehicles, and large transformer predictors.
