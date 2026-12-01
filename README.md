# Turbofan Remaining Useful Life

[![CI](https://github.com/arielmelong/turbofan-rul/actions/workflows/ci.yml/badge.svg)](https://github.com/arielmelong/turbofan-rul/actions/workflows/ci.yml)

Predicting how many operating cycles a jet engine has left before it fails, from 21 sensor
channels, on the NASA C-MAPSS benchmark, with a prediction interval and a maintenance
recommendation. The project covers the full path from raw data to a served and monitored model:
data pipeline, a gradient-boosting baseline, a 1D CNN in PyTorch, experiment tracking with MLflow,
a REST API with FastAPI that returns the predicted life, its interval and ok / plan / replace,
data-drift monitoring, a quality gate in CI with GitHub Actions, and a Docker image.

**Result in one sentence:** a gradient-boosting model on simple window statistics beats the
1D CNN on both data subsets and on every one of five seeds (RMSE 13.6 vs 15.6 cycles on FD001), and
beats InceptionTime, MiniRocket and DrCIF on all four C-MAPSS subsets. With a safety margin, its
predictions cost about half as much as a fixed replacement age when a failure costs 20 times a
planned replacement.
The drift monitor raises false alarms on 1.6 % of normal batches and catches a fleet running under
different operating conditions in 100 % of batches. An alarm, however, says little about whether
the model has become worse: many alarms come from sensors the model barely uses, and some sensor faults
that do hurt it go unnoticed (RQ5).

![Predicted vs true RUL for the 100 test engines of FD001](reports/predictions_FD001.png)

## Research questions and answers

Each question, its hypothesis and its protocol were written down before the experiment
([docs/PROJECT.md](docs/PROJECT.md)); every answer below has a confidence interval or a test.

| | Question | Answer |
| --- | --- | --- |
| **RQ1** | Do time-series models (MiniRocket, DrCIF, InceptionTime) beat gradient boosting and the 1D CNN on all four subsets? | **No.** Gradient boosting with the selected features ranks first on every subset; MiniRocket is 5 to 8 cycles worse ([model comparison](#model-comparison-on-all-four-subsets)). |
| **RQ2** | Can prediction intervals reach 90 % coverage while staying narrow? | **Yes**, on all four subsets: 94–95 % on the test engines, 16–27 cycles wide close to failure ([prediction intervals](#prediction-intervals)). |
| **RQ3** | Does a policy that uses the interval cost less than one that uses the prediction or a fixed age? | **Against a fixed age, yes**: about half the cost when a failure costs 20 planned replacements. **Against the prediction plus a tuned margin, no**: the interval is such a margin ([maintenance decisions](#maintenance-decisions)). |
| **RQ4** | Does data augmentation help a classical and a deep model? | **Barely.** Only a shift imitating engine-to-engine differences helps the CNN (−0.34 cycles, p = 0.05 after Holm), mostly on FD004; gradient boosting gains nothing on test ([data augmentation](#data-augmentation)). |
| **RQ5** | Does a drift alarm announce a real loss of accuracy or of interval coverage? | **Only when the whole fleet changes.** For single-sensor faults an alarm barely raises the chance that the model got worse (7–17 % against 6–11 % without one), and a noisy sensor can hurt 59–69 % of batches with 5–16 % alarms ([drift alarms and model harm](#drift-alarms-and-model-harm)). |
| **RQ6** | Do the answers to RQ1–RQ3 hold on N-CMAPSS, with whole flights under real flight profiles? | **Mostly.** Gradient boosting with features is again first, but DrCIF is not separated from it. The interval covers 95 % at a third of the reference width. The prediction read as is again lets 46 % of the engines fail. The gain over a fixed replacement age shrinks: lives are more regular, and only the tuned interval beats age, and only at high failure costs ([N-CMAPSS](#n-cmapss)). |

The API serves the result of the first three: the gradient-boosting model, its interval, and the
decision rule of RQ3 ([serving the model](#serving-the-model)).

## Notebooks

| Notebook | Content |
| --- | --- |
| [01_data_exploration.ipynb](notebooks/01_data_exploration.ipynb) | engine lifetimes, which sensors matter, how they drift towards failure, and the modelling decisions that follow |
| [02_modeling_and_evaluation.ipynb](notebooks/02_modeling_and_evaluation.ipynb) | baseline and CNN, the overfitting of my first CNN, test results, error analysis and the five-seed comparison |
| [03_monitoring_and_quality_gate.ipynb](notebooks/03_monitoring_and_quality_gate.ipynb) | why a p-value test fails on sensor data, the drift monitor and its measured performance, my first version, the API endpoint and the quality gate |
| [04_data_analysis.ipynb](notebooks/04_data_analysis.ipynb) | all four subsets: operating regimes, sensor quality, degradation onset (is the cap of 125 justified?), engine heterogeneity, the two fault modes of FD003, train/test shift |
| [05_model_comparison.ipynb](notebooks/05_model_comparison.ipynb) | RQ1: seven models on all four subsets, rank tests and the critical-difference diagram, bootstrap over test engines, the cap floor on FD002/FD004, the optimistic bias near failure |
| [06_prediction_intervals.ipynb](notebooks/06_prediction_intervals.ipynb) | RQ2: a conformal interval built step by step, why per-band calibration halves the width near failure, the four methods, coverage per band and per engine |
| [07_maintenance_decisions.ipynb](notebooks/07_maintenance_decisions.ipynb) | RQ3: one engine and five decisions, why the prediction read as is fails, cost curves, the interval as a margin, the fixed age, the API rule replayed on an engine |
| [08_data_augmentation.ipynb](notebooks/08_data_augmentation.ipynb) | RQ4: three augmentations for gradient boosting and the CNN, rank tests over 20 blocks, where the one useful augmentation helps, real versus synthetic windows |
| [09_drift_and_model_harm.ipynb](notebooks/09_drift_and_model_harm.ipynb) | RQ5: simulated shifts against the served model, alarm rate against harm rate, young engines, sensors the monitor cannot see, a fleet with another fault mode |
| [10_ncmapss.ipynb](notebooks/10_ncmapss.ipynb) | RQ6: N-CMAPSS flights turned into C-MAPSS rows, the six models again, the interval on 39 run-to-failure test engines, policy costs out of sample, the one engine that separates interval and point |

The reusable code lives in `src/rul/` and is covered by unit tests; the notebooks import it. Notebooks 05 to 10
read the saved results in `reports/` and run in a few minutes each, without the C-MAPSS or N-CMAPSS files.

## Data

[C-MAPSS](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)
(Saxena et al., 2008) simulates turbofan engines that degrade until failure. The first results
below (version 1.0) use the two subsets with a single operating condition. All four subsets,
including those with six operating conditions, go through the cross-validation study
([below](#cross-validation-on-all-four-subsets)), the model comparison
([below](#model-comparison-on-all-four-subsets)), the interval and decision studies, and are
served by the API. FD002 also tests the drift monitor:

| Subset | Fault modes | Train engines | Test engines |
| --- | --- | --- | --- |
| FD001 | HPC degradation | 100 | 100 |
| FD003 | HPC and fan degradation | 100 | 100 |
| FD002 | HPC degradation, six operating conditions | 260 | 259 |
| FD004 | HPC and fan degradation, six operating conditions | 249 | 248 |

Training engines run until failure. Test engines stop at an unknown point, and the task is to
predict the remaining cycles at their last recorded cycle.

[N-CMAPSS](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)
(Arias Chao et al., 2021) simulates whole flights under real flight profiles, with lives counted in
flights. It is used only for RQ6 ([below](#n-cmapss)): 9 data sets, 60 development and 39 test engines,
all run to failure.

## Method

| Step | Choice | Why |
| --- | --- | --- |
| Target | RUL capped at 125 cycles (piecewise linear) | Early in life the sensors show no degradation, so exact RUL is not learnable there |
| Features | Sensors with non-zero variance (15 of 21), standardised on training data only | Constant sensors carry no information; no test statistics leak into scaling |
| Input | Sliding windows of 30 cycles | Standard in the literature, short test histories are padded |
| Validation | 20 % of training **engines** held out | Windows of one engine overlap, so a split by window would leak |
| Baseline | Histogram gradient boosting on last value, mean, std and slope per sensor | Strong, fast, interpretable reference |
| Neural net | 1D CNN after Li et al. (2018), AdamW, early stopping on validation RMSE | Learns temporal patterns directly from the window |
| Metrics | RMSE, MAE and the asymmetric NASA score | The NASA score punishes late predictions (too much life left) harder than early ones |

The test set was used only for the final numbers. All model choices were made on the validation engines.

## Results

Mean ± standard deviation over five seeds (seed changes the validation split and the model initialisation):

| Subset | Model | RMSE ↓ | MAE ↓ | NASA score ↓ |
| --- | --- | --- | --- | --- |
| FD001 | **Gradient boosting** | **13.63 ± 0.32** | **10.16 ± 0.30** | **263 ± 15** |
| FD001 | 1D CNN | 15.56 ± 0.29 | 12.16 ± 0.29 | 425 ± 71 |
| FD003 | **Gradient boosting** | **14.30 ± 0.27** | **10.59 ± 0.32** | **322 ± 18** |
| FD003 | 1D CNN | 15.94 ± 0.45 | 12.60 ± 0.54 | 498 ± 51 |

Errors are measured against the true, uncapped test RUL, so engines with more than 125 cycles left
always carry some error. Many publications clip the test RUL at the cap as well; under that
convention gradient boosting scores **12.64** on FD001 (seed 42) instead of 13.89, which is within
the range of published CNNs (around 12 to 13). `scripts/evaluate_predictions.py` reports both.

**How sure is the ranking?** The seed spread above only covers training randomness. With 100 test
engines, which engines are in the test set matters more. Bootstrapping the test engines (seed 42,
95 % intervals):

| Subset | Model | RMSE | RMSE, capped truth | Late predictions, < 30 cycles left |
| --- | --- | --- | --- | --- |
| FD001 | Gradient boosting | 13.89 [11.66, 16.06] | 12.64 [10.44, 14.80] | 64 % of 25 engines |
| FD001 | 1D CNN | 15.16 [12.79, 17.54] | 14.16 [11.65, 16.62] | 72 % |
| FD003 | Gradient boosting | 13.77 [11.71, 15.79] | 12.23 [10.06, 14.34] | 70 % of 20 engines |
| FD003 | 1D CNN | 15.13 [12.87, 17.37] | 13.82 [11.46, 16.12] | 85 % |

On the same resampled engines, the CNN is worse by +1.27 RMSE on FD001 (95 % interval −0.78 to
+3.25) and by +1.36 on FD003 (−1.12 to +3.89); neither gap is significant, with raw or capped truth.
Gradient boosting wins on every seed, but a single seed and 100 engines cannot establish the gap.
The [model comparison](#model-comparison-on-all-four-subsets) over four subsets and five seeds
does. Both models over-estimate the remaining life of most engines close to failure.

Training cost, measured on the laptop used for this project (4-core Intel Core i5, clock throttled to
0.8 GHz): 10 s (FD001) and 17 s (FD003) for gradient boosting, 181 s and 260 s for the CNN
(`fit_seconds` in `reports/metrics_*.json`). The CNN costs 15 to 18 times as much.

## Cross-validation on all four subsets

`make cv` runs 5-fold cross-validation grouped by engine on the training engines of all four
subsets, with gradient boosting. On FD002 and FD004 every sensor is standardised within its
operating regime (six regimes, found by k-means on the settings). The test set is not used.
Errors are measured on windows with at most 150 cycles left; the change is paired over the same
windows, with a bootstrap over engines (95 % interval):

| Subset | Features kept | RMSE, default | RMSE, selected | Change |
| --- | --- | --- | --- | --- |
| FD001 | none | 16.24 | 16.24 | – |
| FD002 | baseline + age | 18.39 | **14.43** | −3.97 [−4.54, −3.35] |
| FD003 | age | 16.03 | **14.73** | −1.30 [−1.83, −0.75] |
| FD004 | age + weighting | 18.43 | **17.57** | −0.86 [−1.19, −0.53] |

*Baseline* is each sensor's window mean minus the mean of the engine's first 10 cycles, and *age*
is the cycle number. A feature was kept only if its interval lay below zero, a rule fixed before
running. A cap of 100 or 150 instead of 125 was worse on every subset. The gains hold for two
other fold assignments. Details and every ablation are in [docs/PROJECT.md](docs/PROJECT.md).

## Model comparison on all four subsets

`make benchmark` compares six regressors on all four subsets with five seeds each. The models are
gradient boosting (GB) with the v1.0 features and with the features selected above, the 1D CNN,
InceptionTime, and MiniRocket and DrCIF from [aeon](https://www.aeon-toolkit.org/). Every model
sees the same split by engine, the same standardised windows and the same capped target, and is
scored once on the official test engines.

Test RMSE against the raw / capped truth, mean over five seeds:

| Model | FD001 | FD002 | FD003 | FD004 |
| --- | --- | --- | --- | --- |
| **GB, selected features** | **13.4 / 12.2** | **23.9 / 11.3** | **14.1 / 12.5** | **26.4 / 13.7** |
| GB, v1.0 features | 13.4 / 12.2 | 26.4 / 13.7 | 14.5 / 13.0 | 27.2 / 14.8 |
| 1D CNN | 15.3 / 14.2 | 27.1 / 15.2 | 16.3 / 15.2 | 29.0 / 17.6 |
| InceptionTime | 17.2 / 15.9 | 29.4 / 16.6 | 17.7 / 16.5 | 28.9 / 17.5 |
| DrCIF | 18.8 / 17.4 | 30.9 / 17.6 | 19.8 / 18.3 | 31.0 / 18.9 |
| MiniRocket | 18.4 / 17.2 | 32.1 / 20.7 | 19.1 / 17.5 | 33.5 / 22.3 |

![Critical-difference diagram: mean rank of each model over 4 subsets and 5 seeds](reports/benchmark/critical_difference.png)

* **The ranking is significant.** The Friedman test over the 20 subset × seed blocks gives
  p = 2 × 10⁻¹⁸. Wilcoxon tests with Holm correction separate every pair except DrCIF and
  MiniRocket. The order is the same with capped truth and with the NASA score.
* **Gradient boosting wins even with the same information as the sequence models.** With the v1.0
  features it still beats the CNN in 18 of 20 blocks.
* **MiniRocket, expected to match gradient boosting, is 5 to 8 cycles worse.** The 95 % bootstrap
  interval over test engines is entirely above zero on every subset. On FD002/FD004 it also takes
  more than 100 times longer to fit.
* **InceptionTime loses to the simpler CNN.** It ends in global average pooling, the same design
  that made my first CNN overfit (see below).

FD002 and FD004 have high raw-truth errors because 22–27 % of their test engines have more than
125 cycles left. The cap alone puts the floor at 18 to 20 cycles, which is why the capped truth is
also shown.

To keep the run on a laptop CPU (about 26 hours), every model trains on every 3rd window, DrCIF
uses 50 trees, and InceptionTime is a single network rather than an ensemble of five. Training
gradient boosting on all windows changes its error by less than 0.5 cycles. Protocol, timings and
caveats are in [docs/PROJECT.md](docs/PROJECT.md).

## Prediction intervals

`make uncertainty` turns the gradient-boosting model into 90 % prediction intervals and checks
whether they hold on all four subsets with five seeds.

* **How the intervals are calibrated.** They use conformal prediction with CV+: every fitting
  engine is scored by a fold model that never saw it. The intervals are for the capped RUL.
* **How the method was chosen.** Four methods were compared, and the choice was fixed before any
  result and made on validation engines only. Calibrating separately per band of predicted RUL
  (CP-bins) won.

| | FD001 | FD002 | FD003 | FD004 |
| --- | --- | --- | --- | --- |
| Test coverage [95 % CI] | 95.2 % [91.4, 98.2] | 93.7 % [90.8, 96.3] | 94.8 % [91.0, 98.0] | 94.8 % [92.1, 97.2] |
| Mean width (cycles) | 39.8 | 33.6 | 37.2 | 41.8 |
| Width with < 30 cycles left (validation) | 20.1 | 15.9 | 17.6 | 26.8 |
| True RUL below the lower bound | 1.8 % | 3.6 % | 3.8 % | 3.1 % |

![FD001 test engines with their 90 % intervals](reports/uncertainty/test_intervals_FD001.png)

* **The intervals hold on every subset**, including the six-condition ones, where I expected them
  to fail. They are about a third as wide as an interval that ignores the sensors (118 cycles).
* **Calibration is necessary.** Quantile regression on its own covers only 72–80 % of the test
  engines.
* **Calibrating per band halves the width near failure**, from 36–44 to 16–27 cycles, at the same
  coverage.
* **The intervals are slightly conservative on test** (94–95 % instead of 90 %). The excess
  comes from engines very close to failure or beyond the cap; between 30 and 125 cycles, coverage
  is 89–94 % except on one band of FD003.
* **Coverage is an average over windows, not a promise per engine.** 9–18 % of validation engines
  are covered on fewer than 80 % of their cycles: when the model misjudges an engine, it does so
  for many cycles in a row.

Details, caveats and the comparison of all four methods are in [docs/PROJECT.md](docs/PROJECT.md).

## Maintenance decisions

`make decisions` asks what the predictions and intervals are worth when an engine has to be
replaced.

* **Simulation.** It runs on the training engines, which run to failure, using out-of-fold
  predictions (5 seeds).
* **Decision rule.** At every cycle a policy may order a replacement, which takes 10 cycles to
  organise. If the engine fails first, the cost is C_f; otherwise it is C_p.
* **Cost measure.** The cost is counted per engine life, so wasted life shows up as more frequent
  replacements. Replacing at the last possible moment costs 1.

Cost at C_f = 20 C_p, mean over 5 seeds [95 % CI, bootstrap over engines]:

| Policy | FD001 | FD002 | FD003 | FD004 |
| --- | --- | --- | --- | --- |
| Fixed replacement age (Weibull fit) | 2.35 [2.25, 2.46] | 2.36 [2.29, 2.42] | 3.04 [2.84, 3.26] | 2.73 [2.63, 2.83] |
| Prediction read as is (act when it says 10 cycles left) | 10.1 | 9.9 | 9.9 | 11.4 |
| Prediction + safety margin tuned on past engines | 1.25 [1.05, 1.65] | 1.16 [1.06, 1.30] | 1.17 [1.04, 1.41] | 1.20 [1.11, 1.36] |
| Lower bound of the 90 % interval, no tuning | 1.13 [1.05, 1.30] | 1.45 [1.19, 1.78] | 1.23 [1.03, 1.55] | 1.55 [1.31, 1.84] |

![Cost per engine life against the ratio of failure to replacement cost](reports/decisions/cost_curves.png)

* **Acting on the prediction beats a fixed replacement age, and the gap grows with the cost of a
  failure.** It costs about two thirds of a fixed age at C_f = 5 C_p, and 40–53 % at 20 C_p.
  * A fixed age has to come before most failures, so it throws away 40–80 % of an average life.
* **Reading the prediction as is lets about half the engines fail**, because it is optimistic near
  failure. A safety margin of 9 to 22 cycles fixes that.
* **The interval is a margin, not extra information.**
  * Its width depends only on the band of the prediction. A margin tuned on run-to-failure engines
    does as well as the interval, and often slightly better.
  * What the interval offers is a margin without that tuning.
  * At 90 % this margin is right on FD001/FD003. It is too small on FD002/FD004, where 2.1–2.4 % of
    engines fail and the cost doubles at C_f = 100 C_p; there the tuned level is about 97 %.
* **Per engine, misses are rarer than per window.** 5.7 % of windows fall below the lower bound,
  but only 0.4–2.4 % of engines fail with the 90 % policy. Only the windows near the decision
  matter, and there the intervals are narrow and accurate.

The full results, the tuned variants of both policies, a lead time of 20 cycles and the caveats are
in [docs/PROJECT.md](docs/PROJECT.md).

## Data augmentation

`make augmentation` asks whether synthetic training windows help, for gradient boosting and for the
1D CNN. The protocol is the one of the model comparison (same split, five seeds, four subsets).

* **Augmentations.** Their sizes are measured on the training engines and were fixed before any run.
  * `jitter`: noise of half the cycle-to-cycle noise of each sensor.
  * `offset`: one shift per window, of half the spread between engines when they are new. It imitates
    a new engine.
  * `mixup`: a blend of two windows and of their targets.
* **Application.** The CNN gets fresh augmentations at every epoch. Gradient boosting gets two
  augmented copies of its training windows.

Change in test RMSE against no augmentation, median over 20 blocks (subset × seed), with Wilcoxon
p-values Holm-corrected over the six comparisons:

| | jitter | offset | mixup |
| --- | --- | --- | --- |
| CNN | −0.04 (p = 1) | **−0.34 (p = 0.05)** | +0.22 (p = 1) |
| Gradient boosting | +0.21 (p = 1) | −0.10 (p = 0.71) | +0.01 (p = 1) |

![Change in test RMSE per subset with 95 % bootstrap intervals](reports/augmentation/effect.png)

* **Only `offset` helps the CNN, and mostly on FD004** (−1.2 cycles there). On FD004, close to
  failure, it cuts the CNN's error from 11.2 to 8.7 cycles. The CNN still stays 0.6 to 1.5 cycles behind
  gradient boosting.
* **Gradient boosting gains nothing on the test engines.** `offset` and `mixup` lower its validation
  error by 0.1 to 0.2 cycles, too little to change the served model.
* **`mixup` is risky near failure.** Blending a window close to failure with a healthy one gives a
  target in between. The models then predict more life near failure: among engines with less than
  30 cycles left, gradient boosting is late on 5 points more of them.
* The augmentation that helps is the one built from a measured property of the data (engines start
  at different levels), not generic noise.

## Drift alarms and model harm

`make drift-harm` asks whether a drift alarm means that the served model has become worse.

* **Set-up.** The served model, its interval and the drift monitor are rebuilt on 4 of 5 folds of
  training engines, for five seeds. The held-out engines are then changed in simulated ways:
  * cut early in life;
  * one sensor shifted by 0.5 to 2 standard deviations, or made three times noisier, every sensor
    in turn;
  * replaced by engines with the other fault mode.
* **Measure.** Each scenario is scored on 5,000 batches of 5 engines per subset. A batch is
  **harmed** when its RMSE or its interval coverage falls outside the range of 95 % of normal
  batches.

![Alarm rate against harm rate, one point per scenario](reports/drift_harm/alarm_vs_harm.png)

| | FD001 | FD002 | FD003 | FD004 |
| --- | --- | --- | --- | --- |
| Normal batches: alarm / harmed | 1.4 % / 3.4 % | 1.2 % / 3.7 % | 2.9 % / 3.4 % | 1.4 % / 3.3 % |
| Young engines: alarm / harmed | 30 % / 26 % | 50 % / 18 % | 21 % / 22 % | 30 % / 16 % |
| Other fault mode: alarm / harmed | 94 % / 76 % | 91 % / 79 % | 24 % / 31 % | 9 % / 7 % |
| Sensor faults: harmed when an alarm / when none | 13 % / 11 % | 9 % / 11 % | 17 % / 10 % | 7 % / 6 % |

* **A whole new fleet: alarm and harm agree.**
  * Engines with a fault mode the model never saw raise an alarm in 91–94 % of batches. The model
    is then harmed in 76–79 % of them and predicts 8 cycles too much life.
  * A model trained on both fault modes handles single-mode engines, and the monitor mostly stays
    quiet.
* **Young engines are not a false alarm.** The model's error really is 11–15 % higher on them,
  around the cap of 125. The interval still covers them (coverage within 1 point).
* **Single sensors: the alarm and the model disagree.**
  * Many shifts set off the alarm in nearly every batch without hurting the model, which barely
    uses those sensors.
  * The reverse also happens. A noisy core-speed sensor (s_9 on FD001, s_14 on FD002) or s_12 on
    FD003 hurts 44–69 % of batches but raises an alarm in only 1–16 %. These sensors vary a lot
    between normal engines, so the monitor, which scales each sensor by its normal variation,
    is almost blind to them.
  * The harm from these faults mostly points to early replacement, not to missed failures.
* **What this means in use.**
  * Treat an alarm as "this batch does not look like the training fleet". Then check the named
    sensors before doubting the model.
  * Do not read a quiet monitor as proof that the predictions are still good.
* **FD002/FD004.** On these subsets the monitor reads sensors standardised within each operating
  regime. It raises false alarms on 1.2 % and 1.4 % of normal batches, so the API now serves it
  there too.

## N-CMAPSS

`make ncmapss-data` then `make ncmapss` ask whether RQ1 to RQ3 hold on a second, harder data set.

* **Data.** NASA's archive (15.8 GB) is streamed and checked against its CRC-32. Each file is kept
  at one sample every 10 seconds (500 MB). DS08d is left out: the published file is truncated at
  the source.
* **One row per flight.** A polynomial model of each sensor on altitude, Mach, throttle and inlet
  temperature is fitted on healthy flights. Each flight is then the mean residual of its 14
  sensors. In that C-MAPSS layout, the pipeline, the six models, the interval and the policies run
  unchanged.
* **Scaled time constants.** Lives are 48 to 100 flights (median 74.5, against 207 cycles), so
  the window, lead time and interval bands are scaled by 0.36. The lead time, for example, is 4
  flights. There is no RUL cap.
* **Evaluation.** Five seeds; the 39 test engines run to failure, so policies are costed on them
  directly.

![N-CMAPSS: mean rank of test RMSE over 45 blocks (data set × seed)](reports/ncmapss/critical_difference.png)

| | C-MAPSS | N-CMAPSS |
| --- | --- | --- |
| Best model, test RMSE | GB+features | GB+features, 6.9 flights |
| Runner-up | GB, v1.0 features | DrCIF, 7.7 (+0.76 [−0.26, +1.82], not separated) |
| 90 % interval: test coverage, width / reference | 94–95 %, about a third | 95.5 %, 0.36 |
| Point prediction read as is: engines failed | 46–54 % | 46 % |
| Tuned interval − fixed age at C_f / C_p = 20 (C_p) | −1.1 to −1.8 | −0.53 [−0.65, −0.40] |

* **Models.** The order mostly holds: gradient boosting with features first, the Phase 2 features
  help, and the CNN beats InceptionTime. The change is DrCIF, last but one on C-MAPSS and second
  here, not separated from the first. So the hypothesis "every other model is worse" fails narrowly.
* **Interval.** It holds: 95.5 % coverage [93.3, 97.4] for a nominal 90 %, 6.7 flights wide near
  failure.
* **Decisions.** This only partly holds.
  * Read as is, the prediction again lets almost half the engines fail. The 90 % interval removes
    most of that cost.
  * Fixed age is a much stronger baseline than on C-MAPSS, because lives vary less. The tuned
    interval beats it only from C_f / C_p = 20, and the tuned point policy not significantly at
    any ratio.
  * At high ratios the tuned interval costs less than the tuned point policy. That gap is one
    engine whose prediction stays at 24.1 flights until failure, just above the tuned threshold of
    24. The interval wins through a wider effective margin, not through more information.

![N-CMAPSS: cost per engine life against the cost ratio, 39 test engines](reports/ncmapss/cost_curves.png)

## What I learned

* **Check the simple model first.** The baseline trained 15 to 18 times faster and won on every
  seed. This matches what I found in my bachelor's thesis on time series classification: strong
  classical methods are hard to beat on small, structured sensor data.
* **Architecture details matter more than size.** My first CNN averaged over the time axis
  (global pooling). It overfitted badly (train RMSE 6, validation 16), and making it smaller did
  not help. Keeping the time axis and flattening it, so the model knows *where* in the window the
  degradation appears, brought validation RMSE from about 15.5 to 12.2.
* **Look at the error, not only its size.** The plot shows that the CNN tends to predict too much
  life for engines close to failure. That is the dangerous direction, and it is why its NASA score
  is much worse than its RMSE suggests.
* **One seed is not enough** to compare models whose difference is a few cycles. The seed study is
  part of the repository (`scripts/seed_study.py`).

## Monitoring: data drift and quality gate

**Drift.** `POST /monitor/drift` compares a batch of recent cycles with the training fleet. Per
sensor it computes the Population Stability Index, divides it by that sensor's normal level, and
raises an alarm above a threshold learned from engines without drift. A Kolmogorov-Smirnov test
with p < 0.05 was rejected: on sensor time series it flagged **100 %** of normal batches.

Measured with `scripts/drift_study.py`: 55 reference, 30 calibration and 15 unseen engines,
batches of 5 engines, 200 batches per scenario, mean and range over five seeds:

| Scenario | Batches with an alarm |
| --- | --- |
| No drift (unseen FD001 engines) | **1.6 %** (0.5 to 3.0 %) |
| Six operating conditions (FD002) | **100 %** |
| Other fault mode (FD003) | **95.0 %** (92.5 to 97.0 %) |
| Sensor `s_11` offset +2 / +1 / +0.5 std | 100 % / 79.1 % / 12.0 % |
| Sensor `s_11` spread ×3 / ×2 (added noise) | 63.8 % (0.5 to 100 %) / 12.1 % (0.5 to 35 %) |
| Early-life engines (FD001 test set) | 51.2 % (21.5 to 70.5 %) |

Small offsets and noisier sensors are often missed, and a younger fleet looks different from a
reference of complete lives; notebook 03 discusses both. Batches smaller than the calibration
batches are returned with `"reliable": false`.

**Quality gate.** `quality_gate.json` sets the maximum test errors (about 15 % above the
five-seed means). `scripts/quality_gate.py` exits with an error if a model is worse; CI runs it
after training, and `make train` runs it for both models and subsets.

## Serving the model

The API serves the result of the three studies, built by `make models` for each subset without
touching the test set:

* **Model:** gradient boosting on the features selected per subset, fitted on all training engines.
* **Interval:** CP-bins, calibrated on out-of-fold scores of the training engines (5 folds by
  engine), stored for levels from 50 % to 99.5 %. The default level comes from the maintenance
  simulation: 90 % on FD001/FD003, 97 % on FD002/FD004.
* **Recommendation:** the decision bound is the prediction minus the interval half-width close to
  failure. `replace` means the bound is at or below the lead time, so order the replacement now;
  this is the rule simulated above. `plan` means the bound will reach the lead time within the
  planning horizon if it keeps falling one cycle per cycle. `ok` covers everything else. The rule
  uses one margin for every prediction, so a larger prediction never gives a more urgent answer.

```bash
make models                                           # under an hour for the four subsets
make data                                             # the test engines replayed by the demo page
RUL_MODEL_DIR=models/FD001 uvicorn rul.api:app --port 8000   # or: make docker
```

**Demo page.** `localhost:8000/` replays an official test engine cycle by cycle: the prediction,
its interval and the recommendation, against the true remaining life. It calls the same code as
`/predict`, and a button sends the selected cycles to `/predict` itself.

![The demo page on an FD004 test engine](docs/demo.png)

**One instance, four subsets.** `RUL_MODEL_DIR` sets the default subset. Every endpoint also
takes `?subset=FD002` (FD001 to FD004), served from the sibling directory of `RUL_MODEL_DIR`.

**Online.** After `pip install -e ".[deploy]"` and `hf auth login`, the demo can go online as a
Hugging Face Space in two ways:

* **Free.** `make space SPACE=<user>/turbofan-rul` publishes a static Space. It holds the page and
  the answers of the served model after every cycle of every test engine, precomputed with the
  code of `/predict` (`scripts/build_static_demo.py`).
* **Paid.** `make space-docker SPACE=<user>/turbofan-rul-api` publishes the whole API as a Docker
  Space, which needs a paid Hugging Face plan.

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json"      -d '{"cycles": [{"sensors": {"s_2": 642.15, "s_3": 1591.82, "...": 0}}, ...],
          "lead_time": 10, "planning_horizon": 20}'
# {"rul": 25.3, "lower": 15.1, "upper": 35.6, "level": 0.9, "decision_bound": 15.1,
#  "recommendation": "plan", "lead_time": 10, "cycles_used": 150,
#  "model": "GradientBoosting+features-FD001"}
```

* **Request.** Send all cycles of the engine since it entered service, in order: the features use
  the cycle number and, on FD002, the first 10 cycles.
  * FD002/FD004 also need the three operational settings of every cycle (`"settings"`).
  * `level` is optional and must be one of the levels listed by `GET /health`.
  * Missing or non-finite values are rejected with HTTP 422.
* **Interactive documentation** is at `localhost:8000/docs`, the demo page at `localhost:8000/`.
* **Demo on real engines.** `RUL_MODEL_DIR=models/FD001 python scripts/api_smoke.py` sends eight
  official test engines through the API. They are spread over the range of true RUL, and CI runs
  the same script. On FD001:

| Engine | True RUL | Predicted | 90 % interval | Decision bound | Recommendation |
| --- | --- | --- | --- | --- | --- |
| 34 | 7 | 5.9 | [0.0, 16.1] | 0.0 | replace |
| 92 | 20 | 25.3 | [15.1, 35.6] | 15.1 | plan |
| 46 | 47 | 47.0 | [36.8, 57.3] | 36.8 | ok |
| 63 | 72 | 90.3 | [61.4, 119.2] | 80.1 | ok |
| 25 | 145 | 118.5 | [92.2, 125.0] | 108.3 | ok |

The interval is wider in the middle band (engine 63), where Phase 4 calibrated it separately. The
decision bound still subtracts only the near-failure margin of 10.2 cycles.

**Drift.** The drift monitor reads the raw sensors on FD001 and FD003. On FD002/FD004 the mix of
operating conditions dominates the raw distributions, so there it reads the sensors standardised
within each regime. `/monitor/drift` then needs the `"settings"` of every cycle, as `/predict` does.
What an alarm does and does not tell is measured in [drift alarms and model harm](#drift-alarms-and-model-harm).

```bash
curl -X POST localhost:8000/monitor/drift -H "Content-Type: application/json" \
     -d '{"cycles": [{"sensors": {"s_2": 642.15, "...": 0}}, ...]}'
# {"drift_detected": true, "score": 166.63, "threshold": 2.42,
#  "drifted_sensors": ["s_6", "s_17", ...], "cycles": 1013, "reliable": true, ...}
```

Experiment runs (parameters, metrics per epoch) can be browsed with `mlflow ui`.

## Run it

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,benchmark,ncmapss]"   # benchmark (aeon): make benchmark; ncmapss (h5py, pyarrow): N-CMAPSS
make models                         # builds the served models of all four subsets, under an hour
make train                          # v1.0 study: trains, runs the quality gate and the bootstrap evaluation
make evaluate                       # bootstrap intervals from the saved predictions, a few seconds
make test                           # unit, drift, quality-gate and API tests
make drift                          # drift study, five seeds, about 20 seconds
python scripts/seed_study.py        # model comparison over five seeds, about 10 minutes
make cv                             # cross-validation and feature ablation, all subsets, 2-3 hours
make benchmark                      # six models, four subsets, five seeds; about a day on a laptop CPU
python scripts/benchmark.py --report  # tables, tests and diagrams from reports/benchmark/runs.jsonl
make uncertainty                    # prediction intervals, four subsets, five seeds; several hours
make decisions                      # maintenance simulation, four subsets, five seeds; about an hour
python scripts/decision_study.py --report  # costs and figure from the saved predictions, a few minutes
make augmentation                   # data augmentation, two models, four subsets, five seeds; several hours to a day
make drift-harm                     # drift alarm against model harm, four subsets, five seeds; a few hours
make space SPACE=<user>/turbofan-rul  # publish the demo page as a free static Hugging Face Space
make ncmapss-data                   # streams the 15.8 GB N-CMAPSS archive, keeps 500 MB; about 40 minutes
make ncmapss                        # RQ6 on N-CMAPSS, six models, five seeds; several hours
python scripts/ncmapss_study.py --report  # tables, tests and figures from reports/ncmapss/runs
```

CI runs linting, the tests, a short end-to-end training, the quality gate, the served model of FD001
with the API on real test engines, the drift study and a short slice of every study on every push.

## Project structure

```
src/rul/
  data.py      loading, RUL labels, preprocessing, windowing
  models.py    gradient-boosting baseline, 1D CNN and InceptionTime (PyTorch)
  metrics.py   RMSE, MAE, NASA score
  train.py     v1.0 training and evaluation with MLflow tracking
  serve.py     builds the served model: features, gradient boosting, CP-bins interval, drift monitor
  drift.py     drift monitor (PSI per sensor, calibrated threshold)
  api.py       FastAPI service: /predict (RUL, interval, recommendation) and /monitor/drift
  demo.py      browser demo at /: replays a test engine through the served model (static/demo.html)
  conditions.py  operating regimes and per-regime standardisation (FD002, FD004)
  analysis.py  sensor quality criteria, engine heterogeneity, degradation onset
  pipeline.py  feature pipeline for all four subsets, with the options tested in Phase 2
  cv.py        5-fold cross-validation grouped by engine, out-of-fold predictions, validation metrics
  benchmark.py model comparison (Phase 3): shared split, six regressors, test metrics
  stats.py     Friedman test, Wilcoxon-Holm, critical-difference diagram
  uncertainty.py  conformal prediction intervals (CV+, per-band calibration, CQR)
  policy.py    maintenance decisions: simulation with lead time, cost rate, Weibull replacement age,
               the served ok / plan / replace rule
  augment.py   data augmentation (jitter, offset, mixup) for gradient boosting and the CNN
  shifts.py    simulated shifts of incoming engines and their effect on error, coverage and drift alarm
  ncmapss.py   N-CMAPSS flights in the C-MAPSS layout: flight statistics, condition model, residuals
tests/         data, metric, drift, quality-gate and API tests (synthetic data, no download needed)
scripts/       data download with SHA-256 check, seed study, bootstrap evaluation, drift study,
               cross-validation study (Phase 2), model benchmark (Phase 3),
               interval study (Phase 4), decision study (Phase 5), augmentation study (RQ4),
               drift alarm against model harm (RQ5), N-CMAPSS download and study (RQ6),
               API smoke test, quality gate, plots
quality_gate.json  maximum allowed test errors per subset and model
models/        served artifacts per subset, built by `make models`
reports/       metrics and predictions of the runs shown above; cv/ holds out-of-fold predictions,
               benchmark/ every benchmark run, test predictions, tests and diagrams
               uncertainty/ every interval run, test intervals and figures
               decisions/ out-of-fold predictions, policy costs and cost curves
               augmentation/ every augmentation run, test predictions, tests and figure
               drift_harm/ per-engine scores of every shift scenario, rates per scenario and figure
               ncmapss/ every N-CMAPSS prediction, tests, costs and figures
docs/          project plan (PROJECT.md) and the write-up of the studies (paper.md; LaTeX and PDF in paper/)
deploy/        Hugging Face Space card; scripts/deploy_space.py publishes the Docker image there
```

## Roadmap

The core of the project plan is done: the model comparison, the prediction intervals, the
maintenance simulation, their use in the API, the notebooks that walk through them and a write-up
([docs/paper.md](docs/paper.md), [PDF](docs/paper/paper.pdf)). Three extensions are done: data augmentation, whether a drift
alarm announces a loss of accuracy or coverage, and N-CMAPSS. Next: a model-aware drift check,
which would weight each sensor by how much the predictions depend on it, and models that read the
series inside each N-CMAPSS flight instead of its mean ([docs/PROJECT.md](docs/PROJECT.md)).

## References

* A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage propagation modeling for aircraft engine run-to-failure simulation", PHM 2008.
* M. Arias Chao, C. Kulkarni, K. Goebel, O. Fink, "Aircraft engine run-to-failure dataset under real flight conditions for prognostics and diagnostics", Data, 2021.
* X. Li, Q. Ding, J.-Q. Sun, "Remaining useful life estimation in prognostics using deep convolution neural networks", Reliability Engineering & System Safety, 2018.
* A. Dempster, D. F. Schmidt, G. I. Webb, "MiniRocket: a very fast (almost) deterministic transform for time series classification", KDD 2021.
* M. Middlehurst et al., "HIVE-COTE 2.0: a new meta ensemble for time series classification", Machine Learning, 2021 (introduces DrCIF).
* H. Ismail Fawaz et al., "InceptionTime: finding AlexNet for time series classification", Data Mining and Knowledge Discovery, 2020.
* Y. Romano, E. Patterson, E. Candès, "Conformalized quantile regression", NeurIPS 2019.
* R. F. Barber, E. J. Candès, A. Ramdas, R. J. Tibshirani, "Predictive inference with the jackknife+", Annals of Statistics, 2021.
* J. Demšar, "Statistical comparisons of classifiers over multiple data sets", Journal of Machine Learning Research, 2006.

## Licence

Code: MIT. The C-MAPSS data is published by NASA and downloaded at run time; it is not stored in this repository.
