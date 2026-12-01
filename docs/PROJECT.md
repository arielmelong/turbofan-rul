# Project plan: uncertainty-aware RUL prediction for maintenance decisions

**One sentence:** predict how many cycles a turbofan engine has left, with a prediction interval
that can be trusted, and measure what that is worth in maintenance cost compared with the usual
strategies.

Status: Phases 0 to 6 done (November 2026): API, README, write-up (`docs/paper.md`) and notebooks
05 to 07. The core plan is delivered. Extensions RQ4 (data augmentation, notebook 08) and
RQ5 (drift alarm against model harm, notebook 09) and RQ6 (N-CMAPSS, notebook 10) done. Version 1.0 of the repository (point
prediction, FD001/FD003, drift monitor, quality gate) is the starting point and stays the
reference for every comparison.

Phase 0 delivered: bootstrap intervals and paired comparison (`scripts/evaluate_predictions.py`,
`make evaluate`, CI step), RMSE against raw and capped truth, share of late predictions near
failure, corrected rationale in `src/rul/drift.py` and notebook 03, served model chosen on
validation RMSE (gradient boosting on FD001 and FD003), FD004 in `scripts/download_data.py`.

Phase 1 delivered: `notebooks/04_data_analysis.ipynb`, `src/rul/conditions.py`, `src/rul/analysis.py`
and `tests/test_analysis.py`. Main results, which set the inputs of Phases 2 to 5:

* FD002/FD004: the six regimes are recovered exactly and explain ≥ 99.9 % (median) of sensor variance;
  the regime changes between 82–83 % of consecutive cycles → per-regime standardisation row by row.
* Degradation onset: median 90–103 cycles before failure; 10–12 % of engines start earlier than 125
  cycles before failure on FD001/FD002, 17 % on FD003 and 26 % on FD004 → cap tested at 100/125/150.
* FD003 splits into two inferred fault modes (56 HPC, 44 fan; all FD001 engines land in the HPC
  cluster). Fan-mode engines live longer (median 286 vs 193 cycles, p < 10⁻⁹) → errors and coverage
  are reported per inferred mode.
* `s_6` carries almost no information (mutual information ≤ 0.10); `s_9`/`s_14` are inconsistent in
  shape but informative.
* Test cut-off windows are indistinguishable from random training windows (adversarial AUC
  0.50–0.55; positive control 0.87–0.93), but this check is blind to the RUL range: test RULs stop
  at 145 (FD001/FD003) and 195 (FD002/FD004), while 27–39 % of training rows lie beyond 150 cycles
  → validation errors are measured on windows with true RUL ≤ 150 (the largest cap candidate).

Phase 2 delivered: `src/rul/pipeline.py` (one feature pipeline for all four subsets, per-regime
standardisation on FD002/FD004), `src/rul/cv.py` (5-fold cross-validation grouped by engine, the
pipeline fitted on the training folds only), `cluster_bootstrap_rmse` in `src/rul/metrics.py`,
`scripts/cv_study.py` (`make cv`), `tests/test_pipeline.py`. Out-of-fold predictions for every
configuration are in `reports/cv/oof_*.csv.gz`, the summary in `reports/cv/cv_study.json`. Gradient
boosting only (the CNN comes back in Phase 3); the test set was not used. Each candidate feature was
switched on alone and compared with the default on the same out-of-fold windows (paired bootstrap
over engines, 2,000 resamples, windows with true RUL ≤ 150):

| Candidate | FD001 | FD002 | FD003 | FD004 |
| --- | --- | --- | --- | --- |
| cap 100 | +3.48 worse | +2.66 worse | +4.07 worse | +3.10 worse |
| cap 150 | +1.00 worse | +1.36 worse | +1.41 worse | +1.76 worse |
| baseline (first 10 cycles) | −0.28 | **−1.41** | +0.36 | −0.39 |
| age (cycle number) | −0.13 | **−0.81** | **−1.30** | **−0.77** |
| weighting near failure | −0.01 | −0.05 | −0.08 | **−0.15** |
| drop `s_6` | −0.02 | +0.06 | +0.03 | −0.15 |
| regime history | – | −0.18 | – | −0.06 |

Change in validation RMSE (cycles) against the default; bold = 95 % interval entirely below zero.

* The cap stays at **125** on all subsets: both alternatives are worse everywhere, although 17–26 %
  of FD003/FD004 engines start degrading earlier.
* Adopted per subset (`rul.pipeline.SELECTED`): nothing on FD001, baseline + age on FD002, age on
  FD003, age + weighting on FD004. Validation RMSE default → selected: FD001 16.24 → 16.24, FD002
  18.39 → **14.43** (−3.97 [−4.54, −3.35]), FD003 16.03 → **14.73** (−1.30 [−1.83, −0.75]), FD004
  18.43 → **17.57** (−0.86 [−1.19, −0.53]). Near failure (true RUL ≤ 50), FD002 drops from 10.3 to
  6.0 cycles.
* On FD002, baseline and age together gain 3.97, nearly twice the sum of their separate gains
  (2.22): the drift since an engine's own start, divided by its age, is a degradation rate. The
  same pair was not tested on FD004, where the baseline alone was not significant; testing it now
  would select on the same data, so it is left as a hypothesis for a fresh seed.
* The gains hold for two other fold assignments (seeds 1 and 2, `reports/cv/seed*/`): −3.93 / −3.84
  on FD002, −1.05 / −1.25 on FD003, −0.78 / −0.73 on FD004, every interval below zero.
* About 22 comparisons were made at the 95 % level, so roughly one false positive is expected; the
  weighting on FD004 (upper bound −0.03, doubles training time) is the most likely one.
* Late predictions near failure stay at 57–67 % on every subset: better features do not fix the
  optimistic bias, which is the case for intervals (Phase 4) and decision rules (Phase 5).

Phase 3 delivered: `src/rul/benchmark.py`, `src/rul/stats.py` (Friedman, Wilcoxon with Holm
correction, critical-difference diagram), `InceptionTimeRegressor` in `src/rul/models.py`,
`scripts/benchmark.py` (`make benchmark`), `tests/test_benchmark.py` and `tests/test_stats.py`.
All 140 runs (7 models × 4 subsets × 5 seeds) are in `reports/benchmark/runs.csv`. The test
predictions are in `test_predictions.csv`, the tests and bootstrap intervals in `summary.json`, and
the diagrams in `critical_difference.png` and `critical_difference_capped.png`.

**Protocol.** For each subset and seed, the training engines are split 80 / 20 by engine, and the
feature pipeline is fitted on the 80 %. Every model is trained on the same windows. The 20 % serve
only for early stopping. Each model then predicts the official test engines once.

Test RMSE against raw / capped truth, mean over 5 seeds (standard deviation ≤ 0.9 cycles, except
MiniRocket on FD001: 1.6):

| Model | FD001 | FD002 | FD003 | FD004 | Mean rank (raw / capped) |
| --- | --- | --- | --- | --- | --- |
| GB + Phase 2 features | **13.4 / 12.2** | **23.9 / 11.3** | **14.1 / 12.5** | **26.4 / 13.7** | 1.12 / 1.12 |
| GB, v1.0 features | 13.4 / 12.2 | 26.4 / 13.7 | 14.5 / 13.0 | 27.2 / 14.8 | 1.98 / 1.88 |
| CNN (v1.0) | 15.3 / 14.2 | 27.1 / 15.2 | 16.3 / 15.2 | 29.0 / 17.6 | 3.10 / 3.20 |
| InceptionTime | 17.2 / 15.9 | 29.4 / 16.6 | 17.7 / 16.5 | 28.9 / 17.5 | 3.85 / 3.90 |
| DrCIF | 18.8 / 17.4 | 30.9 / 17.6 | 19.8 / 18.3 | 31.0 / 18.9 | 5.40 / 5.40 |
| MiniRocket | 18.4 / 17.2 | 32.1 / 20.7 | 19.1 / 17.5 | 33.5 / 22.3 | 5.55 / 5.50 |
| *GB, v1.0 features, all windows (control)* | 13.6 / 12.3 | 26.6 / 13.8 | 14.0 / 12.5 | 27.1 / 14.8 | – |

FD001 needs no Phase 2 feature, so both GB rows are the same model there. Median fit time on the
laptop used for this project, in seconds, over FD001 → FD004: GB 9–13 (31 on FD004, with sample
weighting), CNN 87–236, DrCIF 285–799, InceptionTime 523–3,396 and MiniRocket 59–3,463.
Prediction for all test engines takes under 1.5 s, except DrCIF (45–70 s).

* **RQ1: no.** The hypothesis "MiniRocket matches or beats gradient boosting at similar cost" is
  rejected.
  * MiniRocket is last or second to last on every subset, 5.0 to 8.2 cycles worse than gradient
    boosting with the Phase 2 features. The 95 % interval (cluster bootstrap over test engines,
    seeds stacked) lies entirely above zero on all four subsets.
  * On FD002/FD004 it also takes more than 100 times longer to fit.
* **Statistical tests.** The Friedman test over 20 blocks (4 subsets × 5 seeds, six ranked models)
  gives p = 2 × 10⁻¹⁸.
  * Wilcoxon signed-rank tests with Holm correction separate every pair except DrCIF and
    MiniRocket.
  * The order is the same against raw and capped truth, on the NASA score and on validation RMSE.
* **The gap does not come from the Phase 2 features alone.** With the same information as the
  sequence models (v1.0 summary features), gradient boosting still ranks second and beats the CNN
  in 18 of 20 blocks.
  * The Phase 2 features add a significant test gain on FD002 (−2.52 [−3.71, −1.39]) and FD004
    (−0.77 [−1.41, −0.11]).
  * On FD003 the gain seen in cross-validation (−1.30) shrinks to −0.32 [−1.48, +0.95] on the 100
    test engines.
* **Among the sequence models, the v1.0 CNN beats InceptionTime** on FD001 to FD003 and ties on
  FD004, at a sixth to a fourteenth of the fit time.
  * InceptionTime ends in global average pooling, which discards *where* in the window a pattern
    occurs. The CNN flattens the time axis instead, and its pooled predecessor was 3 cycles worse
    on validation (docstring of `CNNRegressor`).
  * This is a likely explanation, not a tested one.
* **Late predictions near failure** (true RUL < 30; 20–60 test engines per subset, so these shares
  are noisy):
  * gradient boosting: 56–72 % with the Phase 2 features, up to 79 % without;
  * CNN and DrCIF: 81–96 % on FD002 to FD004;
  * InceptionTime and MiniRocket: 51–76 %.

  No model removes the optimistic bias.
* **Thinning to every 3rd window costs gradient boosting nothing measurable.** The control trained
  on all windows differs from the thinned model by −0.5 to +0.2 cycles, with mixed signs. The
  networks may need more windows than gradient boosting does, and the control does not measure
  that.

Caveats:

* **Shared test engines.** The five seeds share the same test engines, so the 20 blocks are not
  independent and the Friedman and Wilcoxon p-values are optimistic. The bootstrap intervals
  resample test engines with the seeds stacked, so they account for this. They lead to the same
  conclusion.
* **Feature asymmetry.** The sequence models see only the 30-cycle window, not the age and baseline
  features. The like-for-like comparison is therefore with the v1.0 gradient boosting, which they
  also lose to.
* **Cap floor.** Because of the cap, raw-truth RMSE cannot go below 18.3 on FD002 and 19.5 on
  FD004: 22–27 % of those test engines have more than 125 cycles left. The ranking on capped truth
  is given for that reason, and it is the same.
* **Reduced CPU budget.** Each model ran once per subset and seed, without tuning, with these
  deviations from the published setups: training on every 3rd window, DrCIF with 50 trees instead
  of 200, and one InceptionTime network instead of an ensemble of five. A GPU and the full budget
  could narrow the gap. The ordering CNN > InceptionTime and gaps of 5 to 8 cycles make it unlikely
  that they would close it.
* **Fit times.** They were measured on a 4-core CPU throttled to 0.8 GHz and vary up to three-fold
  between seeds, so read them as ratios rather than absolute values.

**Decision.** Phases 4 and 5 build on gradient boosting with the Phase 2 features. The aeon models
and InceptionTime are not carried further.

**Phase 4 protocol (RQ2), fixed on 25 November 2026 before any interval was computed.**
Code: `src/rul/uncertainty.py`, `scripts/uncertainty_study.py` (`make uncertainty`).

* **Data.** Each subset and seed uses the Phase 3 split by engine: 80 % fitting engines, 20 %
  validation engines, and the official test engines.
* **Calibration with CV+** (Barber et al., 2021).
  * The fitting engines are divided into 5 folds by engine. Each fold fits the Phase 2 pipeline
    and three gradient-boosting models on every 3rd window of the other folds: point prediction,
    5 % quantile and 95 % quantile.
  * Every held-out window with true RUL ≤ 150 gets a conformity score from the model that did not
    see its engine. These windows are the calibration set.
  * A new window is predicted by all five fold models. No engine is scored by a model trained on it,
    and calibration uses all fitting engines.
* **Methods**, nominal level 90 % (α = 0.1):
  * QR: quantile regression, not calibrated (the reference);
  * CP: conformal on the absolute residual;
  * CP-bins: CP calibrated separately for predicted RUL < 50, 50–100 and ≥ 100 (Mondrian);
  * CQR: conformalised quantile regression (Romano et al., 2019).
* **Target.** The intervals are for the capped RUL (125), the quantity the model learns, and
  bounds are clipped to [0, 125]. Coverage is therefore measured against the capped truth. Coverage
  against raw truth is also reported: engines beyond the cap fall above any interval, which is the
  safe side.
  * The dangerous miss is a true RUL **below** the lower bound. It does not depend on the
    convention.
* **Measures.**
  * Coverage, mean width, Winkler (interval) score, and the shares of misses below and above.
  * On validation windows (true RUL ≤ 150): coverage per true-RUL band (< 30, 30–75, 75–150), mean
    coverage per engine, and the share of engines covered less than 80 % of the time.
  * On FD003, coverage per inferred fault mode (validation engines; `rul.analysis.fault_modes`).
  * On the test engines: coverage with a 95 % interval from a bootstrap over engines (seeds
    stacked), and coverage near failure (true RUL < 30).
  * "Narrow" is judged against the reference width: the 5–95 % range of the calibration targets,
    an interval that ignores the sensors. Whether the width is narrow *enough* is answered by cost
    in Phase 5.
* **Selection rule.** One method goes on to Phase 5: the lowest mean validation Winkler score over
  the 20 blocks, among the methods with mean validation coverage ≥ 87 % on every subset. The test
  set plays no part in the choice.
* **Hypothesis** (section 2): conformal intervals reach 90 % ± 3 points on FD001/FD003 and degrade
  on FD002/FD004.

Phase 4 delivered: the protocol above, run on 4 subsets × 5 seeds. Results are in
`reports/uncertainty/` (`runs.csv`, `summary.json`, `test_intervals.csv` with every test interval,
`coverage_by_rul.png`, `test_intervals_FD001.png`), with unit tests in `tests/test_uncertainty.py`.

**Selection.** The selection rule picks **CP-bins**. All three conformal methods pass the coverage
condition, and CP-bins has the lowest validation Winkler score: 49.6, against 55.6 for CP, 61.1 for
CQR and 64.9 for QR.

CP-bins, mean over 5 seeds, nominal level 90 %, coverage against capped truth:

| | FD001 | FD002 | FD003 | FD004 |
| --- | --- | --- | --- | --- |
| Validation coverage | 93.4 % | 93.4 % | 90.2 % | 92.5 % |
| Test coverage [95 % CI] | 95.2 % [91.4, 98.2] | 93.7 % [90.8, 96.3] | 94.8 % [91.0, 98.0] | 94.8 % [92.1, 97.2] |
| Mean width, test (cycles) | 39.8 | 33.6 | 37.2 | 41.8 |
| Width, true RUL < 30 (validation) | 20.1 | 15.9 | 17.6 | 26.8 |
| True RUL below the lower bound, test | 1.8 % | 3.6 % | 3.8 % | 3.1 % |
| Validation engines covered < 80 % of the time | 9 % | 14 % | 18 % | 13 % |

The reference interval, which ignores the sensors, is 118 cycles wide on every subset.

* **RQ2: yes.** Calibrated intervals reach the nominal 90 % on all four subsets, on validation and
  on test.
  * They are about a third as wide as the reference interval.
  * Near failure, where decisions are made, they are 16 to 27 cycles wide.
* **Hypothesis: rejected as written, in the safe direction on both counts** (first recorded as "half
  confirmed"; corrected on 1 December 2026 when the paper was checked against the decision rule).
  * Coverage is reached on FD001/FD003, but it overshoots on test: 95 %, outside 90 ± 3, with 95 %
    intervals whose lower ends (91.4 and 91.0) sit above 90 %.
  * The predicted degradation on FD002/FD004 **does not happen**. After the per-regime
    standardisation of Phase 2, they behave like the single-condition subsets: validation coverage
    93.4 / 92.5 %.
* **Over-coverage comes from the easy ends of the test set.**
  * Test engines with true RUL < 30 are covered 95–100 % of the time, those beyond the cap 92–98 %.
    Between 30 and 125 cycles, coverage is 89–94 %, except 99 % on FD003 30–75.
  * Validation shows the same pattern: 96–98 % below 30 cycles. The guarantee is marginal over the
    calibration windows, which are spread evenly over 0–150 cycles; the test set mixes the bands in
    other proportions, so its overall coverage moves.
  * Why the ends are easier is not established. Near failure, the band "predicted RUL < 50" pools
    errors from engines that are 0 to 75 cycles from failure.
* **Calibration is necessary.** Quantile regression alone covers 68–82 % on validation (72–80 % on
  test). It also leaves the true RUL below the lower bound for 13–17 % of test engines.
* **Calibrating per band of predicted RUL halves the width near failure** (16–27 against 36–44
  cycles for CP) at the same coverage.
  * Its test Winkler score is lower than CP's on FD002 to FD004: −6.3 [−8.6, −3.8], −6.1 [−9.6,
    −3.0] and −4.4 [−6.8, −1.7]. On FD001 the difference is not significant: −3.2 [−7.9, +2.9].
    These intervals come from a bootstrap over engines with paired seeds.
  * CQR is wider (41–56 cycles) and its width varies most between seeds (standard deviation up to
    7.9 cycles). On FD004 it covers only 84 % of the near-failure test engines.
* **Coverage is marginal, not per engine.** 9–18 % of validation engines are covered on fewer than
  80 % of their windows. An engine the model misjudges is missed over many consecutive cycles,
  because its errors are correlated in time. A maintenance policy should not assume independent
  misses (Phase 5).
* **Fault modes of FD003** (validation): HPC-mode engines are covered 85 % of the time, fan-mode
  engines 96 %. Mode-wise calibration is not possible, because the mode is only known at failure.

Caveats:

* **Exchangeability.** Windows of one engine are not exchangeable with each other, so the
  finite-sample guarantee of CV+ holds only approximately. Calibration and test still use disjoint
  engines.
* **Shared test engines.** The five seeds share the test engines; the bootstrap resamples engines
  with the seeds stacked.
* **Validation variability.** The standard deviation of validation coverage between seeds is 1 to
  2 points, and 3 points on FD003 (20 validation engines).
* **Machine load.** The fit times in `runs.csv` were measured on an overloaded machine and are not
  comparable with Phase 3.

**Phase 5 protocol (RQ3), fixed on 26 November 2026 before any policy was simulated.**
Code: `src/rul/policy.py`, `scripts/decision_study.py` (`make decisions`).

* **Data.** All training engines of each subset, which run to failure, so the outcome of every
  decision is known. The test set plays no part: its engines stop before failure.
  * 5 seeds. Each seed is a 5-fold split by engine.
  * Each fold fits the Phase 2 pipeline and the point model (gradient boosting, `SELECTED`
    features, every 3rd window as in Phases 3–4) on the other folds. It then predicts every
    window of its held-out engines, from cycle 30 (the first full window) to failure.
* **Interval: CP-bins**, the method chosen in Phase 4.
  * The lower bound of an engine is its prediction minus a quantile of the absolute errors in its
    band of predicted RUL (< 50, 50–100, ≥ 100).
  * The errors come from the windows with true RUL ≤ 150 of the other four folds (cross-conformal),
    so each window needs one model instead of the five of CV+.
  * The two-sided coverage of these intervals is reported as a check against Phase 4.
* **Decision model.**
  * A replacement takes a lead time of L = 10 cycles to organise; L = 20 is reported as a
    sensitivity check.
  * At every cycle t the policy sees the current prediction. The first time its rule fires, the
    replacement happens at cycle t + L.
  * The replacement is **preventive** if the engine is still running at t + L (true RUL at t ≥ L).
    It costs C_p, and the true RUL minus L is life wasted.
  * Otherwise, or if the rule never fires, the engine **fails**: cost C_f, its whole life used.
* **Cost** (renewal reward): total cost divided by total cycles of use, multiplied by the mean
  lifetime, in units of C_p. A replacement at the last possible moment costs 1, run-to-failure
  costs C_f / C_p, and wasted life is paid through more frequent replacements, without a price per
  cycle. Ratios C_f / C_p from 5 to 100. Failures and wasted cycles per engine are reported as
  well.
* **Policies**:
  * **oracle**: fires when the true RUL reaches L (cost 1);
  * **fixed age**: replaces every engine at age a, at the age that minimises the cost rate of a
    Weibull distribution fitted to the lifetimes of the other four folds (block B);
  * **point**: fires when the prediction ≤ L + m;
  * **interval**: fires when the CP-bins lower bound at level 1 − α ≤ L.
  * Point and interval policies are run in two versions:
    * untuned: m = 0 (the naive reading of the prediction) and α = 0.1 (the Phase 4 interval);
    * tuned: m (0 to 80 cycles) or α (0.5 down to 0.005) chosen for each cost ratio to minimise the
      cost on the engines of the other four folds, with the interval recalibrated without them.
  * The outcomes of an engine never enter its own threshold. They did train the models that
    predicted the tuning engines, a weak link that is accepted to avoid nested fits.
* **Statistics.**
  * 95 % intervals from a bootstrap over engines (2,000 resamples, seeds stacked), paired
    between policies.
  * The bootstrap resamples engines, so the correlated misses of one engine stay together. Phase 4
    showed that 9–18 % of engines are missed over many consecutive cycles.
* **Comparisons**, each at C_f / C_p = 5, 10, 20, 50 and 100:
  * tuned interval against tuned point (the fair test of what the interval adds);
  * untuned interval against untuned point (what a planner gets without run-to-failure data to
    tune on);
  * the tuned interval and tuned point policies against fixed age.
* **Expectation stated before running.** Near failure, CP-bins subtracts one constant from every
  prediction in the band < 50. "Lower bound ≤ L" is then "prediction ≤ L + q(α)", a point policy
  with a margin set by α.
  * The tuned interval and point policies should therefore cost the same.
  * The value of the interval lies in the untuned comparison: α fixes the margin without tuning on
    costs. That is where the hypothesis of section 2 (the gap grows with C_f / C_p) is tested.

Phase 5 delivered: the protocol above, run on 4 subsets × 5 seeds (100 fits). Results are in
`reports/decisions/`:

* the out-of-fold predictions (`oof_*.csv.gz`);
* costs, failure rates and wasted cycles of every policy, cost ratio and lead time (`costs.csv`);
* the paired comparisons and the tuned parameters (`summary.json`);
* the cost curves (`cost_curves.png`).

Unit tests are in `tests/test_policy.py`.

**Interval check.** The out-of-fold CP-bins intervals at 90 % cover 89.8–89.9 % of windows with true
RUL ≤ 150 on every subset, 5.6–5.8 % below. Cross-conformal calibration therefore behaves like the CV+
of Phase 4.

Cost per engine life in units of C_p, lead time 10 cycles, mean over 5 seeds [95 % bootstrap
interval over engines]. Oracle = 1.

| C_f / C_p | Policy | FD001 | FD002 | FD003 | FD004 |
| --- | --- | --- | --- | --- | --- |
| 5 | fixed age | 1.65 [1.58, 1.73] | 1.65 [1.61, 1.70] | 1.78 [1.66, 1.91] | 1.85 [1.74, 1.97] |
| | point, untuned | 2.91 | 2.87 | 2.87 | 3.20 |
| | point, tuned | 1.09 [1.05, 1.18] | 1.08 [1.06, 1.11] | 1.07 [1.04, 1.12] | 1.14 [1.10, 1.18] |
| | interval 90 % | 1.07 [1.05, 1.11] | 1.12 [1.07, 1.19] | 1.08 [1.03, 1.14] | 1.17 [1.12, 1.23] |
| | interval, tuned | 1.08 [1.05, 1.15] | 1.09 [1.06, 1.12] | 1.08 [1.04, 1.15] | 1.12 [1.09, 1.15] |
| 20 | fixed age | 2.35 [2.25, 2.46] | 2.36 [2.29, 2.42] | 3.04 [2.84, 3.26] | 2.73 [2.63, 2.83] |
| | point, untuned | 10.05 | 9.85 | 9.86 | 11.40 |
| | point, tuned | 1.25 [1.05, 1.65] | 1.16 [1.06, 1.30] | 1.17 [1.04, 1.41] | 1.20 [1.11, 1.36] |
| | interval 90 % | 1.13 [1.05, 1.30] | 1.45 [1.19, 1.78] | 1.23 [1.03, 1.55] | 1.55 [1.31, 1.84] |
| | interval, tuned | 1.21 [1.05, 1.53] | 1.21 [1.08, 1.38] | 1.21 [1.05, 1.49] | 1.21 [1.14, 1.31] |
| 100 | fixed age | 3.41 [3.26, 3.57] | 3.43 [3.34, 3.52] | 5.32 [4.98, 5.70] | 4.39 [4.23, 4.56] |
| | point, untuned | 48.2 | 47.1 | 47.2 | 55.1 |
| | point, tuned | 2.09 [1.05, 4.17] | 1.55 [1.06, 2.28] | 1.67 [1.04, 2.91] | 1.56 [1.11, 2.37] |
| | interval 90 % | 1.47 [1.05, 2.31] | 3.17 [1.83, 4.91] | 2.06 [1.03, 3.70] | 3.61 [2.33, 5.13] |
| | interval, tuned | 1.88 [1.05, 3.55] | 1.64 [1.07, 2.46] | 1.88 [1.05, 3.34] | 1.53 [1.16, 2.07] |

Untuned point policy: 46–54 % of engines fail. Fixed age: no failure at C_f / C_p ≥ 20, but 120 to
200 cycles wasted per engine. Prediction policies: 0.3–2.4 % failures, 8 to 34 cycles wasted.

* **RQ3 against fixed age: yes, and the gap grows with C_f / C_p.**
  * Tuned interval minus fixed age: from −0.57 to −0.73 at C_f / C_p = 5, to −1.5 to −3.4 at 100.
    The gap is significant everywhere except FD001 at 100: −1.53 [−2.48, +0.20].
  * The tuned point policy does the same.
  * The fixed age (46 to 141 cycles depending on the ratio) has to come before most failures, so it
    throws away 40–80 % of an average life.
* **RQ3 against the point prediction: it depends on how the prediction is used.**
  * *Read as is* (act when the prediction says L cycles are left), the point policy lets about half
    the engines fail: the predictions near failure are optimistic (Phase 2).
    * The 90 % interval cuts the cost by 1.7–2.0 at C_f / C_p = 5 and by 44–52 at 100. All 20
      differences are significant, and the gap grows linearly with C_f / C_p.
    * In this sense the hypothesis of section 2 holds.
  * *With a safety margin tuned on run-to-failure engines*, the point policy costs as little as the
    tuned interval, as expected before running, and often slightly less.
    * At L = 10 the 20 differences (tuned interval − tuned point) lie between −0.21 and +0.21. Ten
      exclude zero: nine are positive (all of FD002, FD003 from C_f / C_p = 10), one negative (FD004
      at 5, −0.02).
    * The α grid moves the margin in steps of 1 to 3 cycles, the point margin in steps of 1.
    * At L = 20 the tuned interval is worse on FD001 and FD003 at every ratio (+0.03 to +0.31). It
      is better only on FD004 at C_f / C_p = 100: −0.28 [−0.64, −0.02].
    * The reason: CP-bins calibrates the band 50–100 separately and subtracts 30–48 cycles there at
      small α. The lower bound therefore drops when the prediction crosses 50, and the policy fires
      too early. A per-band interval is not monotone in the prediction; a decision rule needs one
      that is.
    * The interval adds no information beyond a margin, because its width depends only on the band
      of the prediction.
* **What the interval is worth: a margin without tuning, which is right on FD001/FD003 only.**
  * At 90 %, the interval matches the tuned point policy on FD001/FD003 (1.13 vs 1.25 and 1.23 vs
    1.17 at C_f / C_p = 20, within the noise). No run-to-failure engine had to be simulated to choose
    its margin.
  * On FD002/FD004 its margin is too small: 8 and 13 cycles, against 11–13 and 18–22 tuned. It lets
    2.1–2.4 % of engines fail and costs twice as much as the tuned policies at C_f / C_p = 100 (3.17
    and 3.61 against 1.5–1.6).
  * The tuned levels there are 95–97 %: the nominal 90 % is a statistical convention, not a level
    chosen for a cost.
* **The tuned thresholds barely depend on the cost ratio.** From C_f / C_p = 5 to 100, the median
  margin stays at 9 cycles on FD001 and FD003. It moves from 11 to 13 on FD002 and from 18 to 22 on
  FD004.
  * Failures fall to almost zero within a few cycles of margin; beyond that, a larger margin only
    wastes life.
  * The fixed age, by contrast, goes from 125–141 to 46–60 cycles.
* **Per engine, the interval fails far less often than per window.** 5.7 % of windows have their
  true RUL below the lower bound, but only 0.4–2.4 % of engines fail with the 90 % policy.
  * Only the windows near the decision count, and there the intervals are narrow and cover well
    (Phase 4: 96–98 % below 30 cycles).

Caveats:

* **Simulated data.** Every engine runs to failure and is observed at every cycle. Real fleets have
  censored lives, missing cycles and lead times that vary.
* **Cost model.** C_f includes the replacement; costs are linear; there is no inspection cost. The
  lead time is fixed.
* **Lead time 20** (`summary.json`).
  * The comparisons with fixed age and with the untuned point policy are unchanged.
  * The tuned interval loses to the tuned point policy (above).
  * The 90 % interval lets 5.3 % of FD002 engines fail.
* **Rare failures.** At C_f / C_p = 100 the cost is driven by a handful of failed engines (0.4 % of
  500 engine–seed pairs on FD001 is 2), hence the wide intervals at that ratio.
* **Tuning.** The tuning engines were predicted by models that saw the evaluated fold (stated in the
  protocol). The tuned and untuned policies come from the same predictions, so the comparison between
  them is not affected.
* **No test set.** The test engines stop before failure and cannot be costed; the results hold for
  training engines predicted out of fold.

**Decision for Phase 6.**

* The API returns the CP-bins interval.
* Its recommendation compares the prediction minus the near-failure margin (the band < 50 quantile)
  with the lead time. That rule is monotone in the prediction, so it avoids the early firing at the
  band edge.
* The level is a parameter of the rule. Its default follows the table above: 90 % is enough on
  FD001/FD003, while FD002/FD004 need about 97 %.

Phase 6 delivered (API and README): `src/rul/serve.py` (`make models`), a new `src/rul/api.py`,
`decision_bound` and `recommend` in `src/rul/policy.py`, `FeaturePipeline.to_dict`/`from_dict`,
`build_monitor` in `src/rul/drift.py`, `scripts/api_smoke.py` (CI step), and tests in
`tests/test_api.py`, `tests/test_policy.py` and `tests/test_pipeline.py`.

* **Served model.** Gradient boosting on the `SELECTED` features of each subset, fitted on all
  training engines (every 3rd window). The test set is not used.
* **Interval.**
  * CP-bins, calibrated on out-of-fold scores: 5 folds by engine, seed 0, windows with true
    RUL ≤ 150, capped truth.
  * Half-widths are stored for 12 levels from 50 % to 99.5 % (`models/<subset>/interval.json`).
  * The served model sees all engines, the fold models 80 % of them, so the interval should be
    slightly conservative. This is not measured.
* **Recommendation** (decision of Phase 5).
  * The decision bound is the prediction minus the band < 50 half-width.
  * `replace` when the bound is ≤ the lead time (the rule simulated in Phase 5).
  * `plan` when the bound is ≤ the lead time + a planning horizon (default 20). This middle state
    is a convenience for the planner and was not part of the simulation.
  * `ok` otherwise.
* **Request.** It takes the whole history of the engine (cycle number and, on FD002, the first 10
  cycles are features), plus the operational settings on FD002/FD004.
* **Drift.** The drift monitor is built for FD001/FD003 only, with the v1.0 seed, so notebook 03
  and the README keep their numbers (FD001 threshold 2.42, unchanged).
  * On FD002/FD004 the raw sensor distributions are dominated by the regime mix. RQ5 later added
    a monitor on regime-standardised sensors there (see "RQ5 delivered").
* **v1.0.** `rul.train` stays the v1.0 reference (README "Results", quality gate) and no longer
  writes API artifacts.

Built artifacts (out-of-fold, seed 0):

| | FD001 | FD002 | FD003 | FD004 |
| --- | --- | --- | --- | --- |
| Validation RMSE, true RUL ≤ 150 (Phase 2: 16.24 / 14.43 / 14.73 / 17.57) | 16.18 | 14.43 | 14.62 | 17.58 |
| Default level | 90 % | 97 % | 90 % | 97 % |
| Half-width per band < 50 / 50–100 / ≥ 100, default level | 10.2 / 28.9 / 26.3 | 12.6 / 31.8 / 35.2 | 8.3 / 26.7 / 22.6 | 24.1 / 41.4 / 38.5 |
| 90 % half-width < 50 (Phase 5, 5 seeds: 10.3 / 8.1 / 8.6 / 13.3) | 10.2 | 8.3 | 8.3 | 13.4 |
| Drift monitor | yes | no | yes | no |

On FD004 the 97 % margin near failure (24 cycles) is a little larger than the margin tuned in
Phase 5 (18–22). At the default level the API therefore errs towards replacing early on FD004.

**RQ4 protocol (extension), fixed on 26 November 2026 before any augmented model was trained.**
Code: `src/rul/augment.py`, `scripts/augmentation_study.py` (`make augmentation`).

* **Question.** Does data augmentation lower the error of a classical and of a deep model?
* **Hypotheses.**
  * H4a: it helps the CNN. The CNN sees one window in three (Phase 3 thinning) and is 0.7–1.9
    cycles worse than gradient boosting on every subset, a sign of too little data for its size.
  * H4b: it does not help gradient boosting. Its inputs are window summaries (last value, mean,
    std, slope), which noise mostly blurs, and Phase 3 found that three times more *real* windows
    (`GB-all-windows`) changes its test RMSE by −0.51 to +0.24 cycles.
* **Models.** Gradient boosting on the v1.0 summaries (`GB` of Phase 3: the same information as
  the networks) and the 1D CNN. InceptionTime, MiniRocket and DrCIF are left out: an InceptionTime
  fit takes 15 to 80 minutes on this CPU, 80 fits would take days.
* **Augmentations**, on the standardised windows. Their sizes are set from the data and fixed
  here, not tuned:
  * `jitter`: white noise with half the cycle-to-cycle noise of each sensor (std of first
    differences / √2; Phase 1 found the noise close to white);
  * `offset`: one shift per window and sensor, with half the engine-to-engine spread of the
    healthy level (std over engines of the mean of cycles 1–30; Phase 1: 56–63 % of the
    healthy-phase variance lies between engines);
  * `mixup` (Zhang et al., 2018): convex combination of two windows and their targets,
    λ ~ Beta(0.2, 0.2).
  * Both noise levels are measured on the training engines of each split only.
* **How they are applied.**
  * CNN: every training mini-batch, fresh randomness at every epoch; early stopping on clean
    validation windows.
  * Gradient boosting: offline, the windows plus 2 augmented copies, then summarised. That is
    about as many rows as all windows, so `GB-all-windows` says what as many real windows give.
* **Protocol.** That of Phase 3: same 80 / 20 split by engine, seeds 0–4, all four subsets,
  every 3rd window. 4 conditions (none + 3 augmentations) × 2 models × 20 blocks = 160 fits.
  Each run scores the official test engines once; nothing is selected on them.
* **Evaluation.**
  * Primary: change in test RMSE (augmented − none) over the 20 blocks, Wilcoxon signed-rank,
    Holm-corrected over the 6 (model, augmentation) pairs.
  * Per subset, a paired bootstrap over test engines (every seed kept), as in Phase 3.
  * Secondary: capped RMSE, late share below 30 cycles, validation RMSE (all windows and true
    RUL ≤ 50). For the CNN, the validation engines also serve for early stopping; their RMSE is
    reported, not used to decide.
  * Check: the runs without augmentation must reproduce Phase 3 (gradient boosting exactly).
* **Decision rule.** An augmentation helps a model if its test RMSE change is significant after
  Holm with a negative median, and its validation RMSE is lower as well. It would enter the
  served model only if it helps gradient boosting, and then only after the Phase 2
  cross-validation confirms it with the `SELECTED` features.
* **Limits stated in advance.** One strength per augmentation: a negative result does not rule
  out other strengths. Only one deep model.

RQ4 delivered: the protocol above, 160 fits. Results are in `reports/augmentation/`
(`summary.json`, `runs.csv`, `test_predictions.csv`, `effect.png`); notebook 08 walks through them.
The runs without augmentation reproduce Phase 3 to within 5·10⁻⁵ cycles (both models, 20 runs each).

Change in test RMSE, augmented − none, over 20 blocks (subset × seed); Wilcoxon, Holm over 6:

| | Median change | Better / worse | p (Holm) | Validation RMSE, median change |
| --- | --- | --- | --- | --- |
| CNN + jitter | −0.04 | 11 / 9 | 1 | +0.03 |
| **CNN + offset** | **−0.34** | **15 / 5** | **0.0499** | −0.14 (p_Holm 0.37) |
| CNN + mixup | +0.22 | 8 / 12 | 1 | **+0.18** (p_Holm 0.03) |
| GB + jitter | +0.21 | 8 / 12 | 1 | −0.02 |
| GB + offset | −0.10 | 13 / 7 | 0.71 | **−0.23** (p_Holm 0.003) |
| GB + mixup | +0.01 | 9 / 11 | 1 | **−0.14** (p_Holm 0.02) |

Test RMSE, mean over 5 seeds:

| | FD001 | FD002 | FD003 | FD004 |
| --- | --- | --- | --- | --- |
| GB, none (Phase 3) | 13.44 | 26.40 | 14.46 | 27.21 |
| CNN, none (Phase 3) | 15.32 | 27.14 | 16.27 | 28.97 |
| CNN + offset | 14.97 | 27.15 | 15.91 | 27.79 |
| CNN + offset − none [95 % CI, engines × seeds] | −0.35 [−0.82, +0.08] | +0.01 [−0.24, +0.26] | −0.36 [−1.21, +0.54] | **−1.17 [−1.62, −0.70]** |

* **H4a (augmentation helps the CNN): only for `offset`, and just.**
  * `offset` meets the decision rule: significant on test after Holm (p = 0.0499) and lower on
    validation (not significantly). Against the truth capped at 125 the evidence is clearer:
    −0.39 cycles, 16 / 4 blocks, p_Holm = 0.002.
  * The gain is mostly FD004 (−1.17 cycles), where the RMSE near failure (true RUL ≤ 30, pooled
    over seeds) drops from 11.2 to 8.7 and the optimistic bias there from 9.1 to 6.8 cycles. On
    the other subsets the per-subset intervals include zero, and close to failure `offset` is
    slightly worse on FD001/FD002 (4.6 → 5.0, 6.5 → 7.0) and better on FD003 (7.6 → 6.1).
  * Even with it, the CNN stays behind gradient boosting on every subset (by 0.6 to 1.5 cycles).
  * `jitter` does nothing. `mixup` makes the CNN worse on validation, mostly near failure
    (+0.71 cycles for true RUL ≤ 50, p_Holm = 0.02).
* **H4b (no help for gradient boosting): confirmed on test.** No augmentation changes its test RMSE
  significantly. `offset` and `mixup` lower its validation RMSE a little (−0.23 and −0.14 cycles),
  which the decision rule does not count without the test. The served model is unchanged.
  * Near failure they pull in opposite directions: with `offset` gradient boosting is late on 5
    points fewer engines with less than 30 cycles left (better in 14 blocks, worse in 4, p_Holm = 0.04), with
    `mixup` on 5 points more (worse in 15 blocks, better in 3, p_Holm = 0.03). Mixing a window close to failure
    with a healthy one gives a target in between, which pulls predictions near failure upwards.
* **Reading.** The one augmentation that helps is the one built from a measured property of the
  data: engines start at different levels (Phase 1). Generic noise and mixup do not help. Three
  times more real windows did not help gradient boosting either (Phase 3), so on C-MAPSS the
  error is not limited by the amount of data for that model.
* Fit times are not compared: the CNN runs shared the CPU with other work, and the same run took
  from 1 to 23 minutes.

**RQ5 protocol (extension), fixed on 27 November 2026 before any batch was scored.**
Code: `src/rul/shifts.py`, `scripts/drift_harm_study.py` (`make drift-harm`).

* **Question.** When the drift monitor raises an alarm, has the served model actually become
  worse (larger error, or an interval that covers less)? And when the model becomes worse, does
  the monitor notice?
* **What is monitored.** The monitor of Phase 6 (`build_monitor`: PSI per sensor, 55 % of the
  engines as reference, threshold from batches of 5 other engines), on the sensors the model
  uses.
  * FD001/FD003: raw sensors, as served.
  * FD002/FD004: sensors standardised within each operating regime (`FeaturePipeline.normalise`),
    since the regime mix dominates the raw distributions. This monitor is new.
* **Model and interval.** The served model of Phase 6 (gradient boosting, `SELECTED` features,
  CP-bins at the default level: 90 % on FD001/FD003, 97 % on FD002/FD004).
* **Protocol.**
  * Training engines only; the test set is not used.
  * Per subset and seed (0–4), 5 folds by engine. For each fold:
    * the model and the monitor are built on the other 4 folds;
    * the interval is calibrated on the out-of-fold scores of the other 4 folds' models
      (cross-conformal);
    * the held-out fold is scored under each scenario.
  * Phase 6 nests a second cross-validation for the interval instead. That costs 6 times more
    fits; the out-of-fold scores play the same role here.
  * Every scenario is scored on 200 batches of 5 engines per fold, which makes 5,000 batches per
    scenario and subset. Scenarios built from the held-out engines use the same batches, so they
    are paired.
* **Scenarios**, sizes fixed here, not tuned:
  * `none`: the held-out engines as they are.
  * `early life`: each held-out engine cut at a random share of its life, U(0.35, 1). The median,
    0.675, matches the test fleets (median history / median life = 0.66–0.67, Phase 1).
  * `offset`: one sensor shifted by +0.5, +1 or +2 standard deviations, for every sensor in turn
    (a calibration error). The standard deviation is that of the training engines within the
    row's regime, which is the sensor's total spread on FD001/FD003.
  * `spread`: Gaussian noise on one sensor until its spread is 3 times larger, for every sensor
    (a failing sensor), as in `scripts/drift_study.py`.
  * `other fleet`: all training engines of the subset with the other fault mode on the same
    conditions (FD001 ↔ FD003, FD002 ↔ FD004).
* **Measures per batch.** The windows are those of the interval calibration: every window with
  true RUL ≤ 150, against the truth capped at 125.
  * The alarm, from the PSI of the batch's cycles.
  * RMSE, and the coverage of the interval.
  * **Harm.** The batch is harmed if its RMSE is above the 97.5th percentile of the fold's
    `none` batches, or its coverage below their 2.5th percentile. "Worse than normal" is thus
    defined the same way as the alarm threshold, on normal batches. About 5 % of `none` batches
    count as harmed by construction.
  * For paired scenarios, the RMSE ratio and the coverage change against the same batch under
    `none` are also kept.
* **Hypotheses.**
  * H5a, alarms without harm: in `early life`, the alarm rate is at least 20 % while the harm rate
    stays at most 10 %. The drift study of v1.0 found 51 % alarms on young FD001 test engines.
  * H5b, harm without alarm: at least one `offset` or `spread` scenario harms at least 50 % of the
    batches while raising an alarm in fewer than 50 %. Reason: the threshold treats every sensor
    alike, while the model leans on a few.
  * H5c, the alarm does not rank faults by harm. For +1 std offsets, the Spearman correlation
    across sensors between the median drift score and the median RMSE ratio is below 0.5.
  * Each hypothesis is decided per subset, on the 5,000 batches. For H5a and H5b, the seed range
    is reported and the result must hold in at least 4 of 5 seeds.
* **Decision for the API.** If the monitor on standardised sensors keeps its false-alarm rate on
  `none` at or below 3 % on FD002 and FD004, `rul.serve` builds it and the API serves it. The
  FD001/FD003 monitor of v1.0 stays as it is.
* **Limits stated in advance.**
  * The scenarios are simulated, and they cover single-sensor faults only.
  * Only positive offsets are tested.
  * A batch of 5 engines is one choice of batch size.
  * Harm is relative to normal batches, so a scenario that makes the model better counts as
    harmless.

RQ5 delivered: the protocol above, 4 subsets × 5 seeds × 5 folds, 63 to 67 scenarios each, 200
batches per fold. That makes 1.3 million batches. Results are in `reports/drift_harm/`
(`summary.json`, `scenarios.csv`, `alarm_vs_harm.png`, per-engine runs in `runs/`); notebook 09
rebuilds every batch from the runs and checks the numbers.

Batches with an alarm and batches harmed, 5,000 batches per cell; RMSE ratio and coverage change
are medians against the same batch under `none`:

| | FD001 | FD002 | FD003 | FD004 |
| --- | --- | --- | --- | --- |
| `none`: alarm / harm | 1.4 % / 3.4 % | 1.2 % / 3.7 % | 2.9 % / 3.4 % | 1.4 % / 3.3 % |
| `early life`: alarm / harm | 30 % / 26 % | 50 % / 18 % | 21 % / 22 % | 30 % / 16 % |
| `early life`: RMSE ratio, coverage change | 1.11, −0.5 pt | 1.15, −0.1 pt | 1.13, −0.8 pt | 1.11, −0.3 pt |
| `other fleet` (FD003 / FD004 / FD001 / FD002 engines): alarm / harm | 94 % / 76 % | 91 % / 79 % | 24 % / 31 % | 9 % / 7 % |
| Sensor faults: harm when an alarm / when none | 13 % / 11 % | 9 % / 11 % | 17 % / 10 % | 7 % / 6 % |

* **H5a (alarms without harm on young engines): rejected on every subset**, because the young
  engines *are* predicted worse.
  * `early life` raises an alarm in 21 to 50 % of the batches. Their RMSE is also 11 to 15 %
    higher, so 16 to 26 % of them fall outside the normal range, against the 10 % allowed.
  * The cut keeps windows from earlier in life, where the truth sits at the cap of 125 or just
    below it, and the error is larger around that bend.
  * Coverage hardly moves (−0.1 to −0.8 points): the CP-bins interval, calibrated per band of
    predicted RUL, already allows for that error.
  * So the alarm does not go off for nothing. It goes off for a change in fleet composition that
    raises the error without invalidating the interval.
* **H5b (harm without alarm): holds on FD001 and FD003.**
  * FD001: s_9 three times noisier harms 59 % of the batches and raises an alarm in 16 %.
  * FD003: s_12 three times noisier harms 69 % and raises an alarm in 5 %.
  * On FD002, s_14 three times noisier harms 44 % with 1 % alarms, just under the 50 % harm
    bar, so it does not count.
  * Cause: each sensor's PSI is divided by its typical value on normal batches. s_9 and s_14
    (core speed) and s_12 (fuel flow over Ps30) differ a lot from batch to batch of normal
    engines, so the monitor is nearly blind to them.
    * FD001: the normal PSI of s_9 and s_14 is 0.87 and 1.01, against a median of 0.17 over
      sensors.
    * FD003: that of s_12 is 1.13, against 0.63.
  * The model uses the window spread of these sensors, which noise inflates.
  * In all six faults that harm at least half of the batches, the error points to early
    replacement (median bias −0.3 to −13.5 cycles).
  * The dangerous side is rarer and smaller. On FD004, s_11 three times noisier makes the model
    optimistic (+1.8 cycles), harms 26 % of the batches and raises an alarm in 14 %.
* **H5c (the alarm does not rank faults by harm): holds on FD002, FD003 and FD004** (Spearman ρ
  0.24, 0.49 and −0.43 for +1 std offsets). It fails narrowly on FD001 (0.53).
  * At +2 std the ranking agrees more on FD001/FD003 (ρ 0.66 and 0.70): most sensors then raise
    an alarm, and those that do not (s_6, which is almost constant) do not harm either.
* **Fleet change: alarm and harm agree.**
  * Engines with the second fault mode, given to a model that never saw it, raise an alarm in
    91 to 94 % of the batches, and 76 to 79 % are harmed. The predictions are 8 cycles too
    optimistic.
  * The other way round, a model trained on both fault modes handles single-mode engines. The
    monitor stays mostly quiet (9 to 24 % alarms) and the harm stays low (7 to 31 %).
* **Most alarms on sensor faults are harmless** (figure `alarm_vs_harm.png`: most points sit in
  the top left).
  * Of the 60 to 64 fault scenarios per subset, 15 / 36 / 5 / 20 (FD001 to FD004) raise an alarm
    in at least 90 % of the batches while harming at most 10 %. The model barely uses those
    sensors, or uses them redundantly.
  * Conversely, 7 / 6 / 9 / 1 scenarios harm at least 30 % of the batches. Of those, 2 / 2 / 5 / 0
    raise an alarm in fewer than half.
* **What an alarm means, pooled over the sensor faults** (each scenario weighted alike, so this
  depends on the simulated mix):
  * 7 to 17 % of the batches with an alarm are harmed, against 6 to 11 % without one.
  * On FD002 it is even slightly lower after an alarm: 9 % against 11 %.
  * A quiet monitor is no guarantee either: the largest harms above came without alarms.
* **API decision: the standardised monitor is served on FD002 and FD004.** Its false-alarm rate on
  `none` is 1.2 % and 1.4 %, under the 3 % bar. `rul.serve` now builds it (`served_monitor`).
  `/monitor/drift` on those subsets then requires the operational settings, like `/predict`, and
  standardises each cycle within its regime before the PSI. The FD001/FD003 monitor is unchanged.
* **Reading.**
  * The monitor answers "does this batch look like the training fleet?", not "is the model still
    accurate?". The two agree when the whole fleet changes. They part ways on single sensors:
    the monitor weighs sensors by how much they vary normally, the model by how much it relies on
    them.
  * A model-aware check would weight sensors by the model's sensitivity, for example the change
    in prediction under a 1 std shift. That is left for later; it was not part of the protocol.

**RQ6 protocol (extension), fixed on 27 November 2026 before any model was scored on N-CMAPSS.**
Code: `scripts/download_ncmapss.py` (`make ncmapss-data`), `src/rul/ncmapss.py`,
`scripts/ncmapss_study.py` (`make ncmapss`), tests in `tests/test_ncmapss.py`.

* **Question.** Do the answers to RQ1 to RQ3 hold on N-CMAPSS (Arias Chao et al., 2021)? That
  data set simulates whole flights under real flight profiles instead of one snapshot per cycle.
* **Data.**
  * NASA's archive (15.8 GB) is streamed. Each HDF5 file is checked against the CRC-32 stored in
    the archive, then kept at 0.1 Hz as Parquet (500 MB in total).
  * DS08d is left out. The published file is 32 bytes shorter than its HDF5 header says, and the
    archive's own CRC matches those bytes, so the file is truncated at the source. Its group table
    sits in the missing end, so it cannot be opened.
  * That leaves 9 data sets (DS01 to DS08c): 60 development engines and 39 test engines, with
    lives of 48 to 100 flights. The median development life is 74.5 flights, against 207 cycles in
    C-MAPSS.
  * Both splits run to failure. RUL = last flight − flight, checked on every engine.
  * The data sets differ in failure modes and flight classes. **They are pooled into one fleet**,
    as FD003 pools two fault modes. Per data set there are only 6 to 9 development engines.
* **One row per flight.**
  * A condition model predicts each of the 14 sensors from altitude, Mach, throttle angle and T2.
    It is a ridge regression on the polynomial terms of degree 3, fitted on the healthy flights
    (`hs = 1`) of the fitting engines only, inside every fold.
  * The degree was chosen before any RUL was looked at. On the healthy samples of held-out
    engines, the median R² is 0.99985 for degree 2, 0.99997 for degree 3 and 0.99997 for degree 4.
  * The row of a flight is the mean residual of each sensor over the flight, in the C-MAPSS
    layout. One regime, `s_1..s_14`; the rest are constant and dropped. The Phase 2 pipeline,
    models, interval and policies then run unchanged.
* **Time constants scaled by the ratio of median lives** (74.5 / 207 = 0.36), rounded:
  * window 11 flights (30 cycles);
  * per-engine baseline over the first 4 flights (10);
  * CP-bins bands at predicted RUL 18 and 36 (50, 100);
  * lead time 4 flights (10);
  * near-failure horizon 11 (30);
  * point margins from 0 to 29 (0 to 80).
* **No RUL cap.** N-CMAPSS labels are linear, and the cap of 125 lies above every life. The truth
  is the raw RUL everywhere.
* **Features.**
  * "GB+features" uses the baseline and the age, the selection of the multi-condition subset
    FD002. It is fixed here and not selected again.
  * Every window is used (no thinning): there are 3,935 development windows, and the
    reason for thinning (CPU cost) does not apply.
* **RQ1, models.**
  * The six ranked models of Phase 3, with their Phase 3 settings.
  * Per seed (0–4), the development engines are split 80 / 20. The 20 % serve for early stopping
    only. The condition model and the pipeline are fitted on the 80 %.
  * Every model predicts every window of every test engine, from flight 11 to failure (the
    N-CMAPSS convention scores all test samples).
  * Measures:
    * test RMSE;
    * paired difference with GB+features, from a cluster bootstrap over test engines with the
      seeds stacked;
    * Friedman and Wilcoxon–Holm over the blocks data set × seed (45 blocks);
    * NASA score and late share near failure, reported.
* **RQ2, interval.**
  * Per seed, GB+features is fitted in 5 folds by engine over the development engines. The
    out-of-fold scores calibrate CP-bins (cross-conformal, as in Phase 5).
  * The model fitted on all 60 development engines then predicts the test windows.
  * Measures:
    * test coverage at 90 %, with a 95 % bootstrap interval over engines;
    * mean width, against the reference width (the 5–95 % range of the calibration RULs);
    * coverage and width near failure;
    * share of engines covered less than 80 % of the time.
* **RQ3, decisions on the test engines.**
  * The test engines run to failure, so the policies of Phase 5 can be costed out of sample.
    C-MAPSS could not do this.
  * Oracle, fixed age, point (untuned and tuned), interval 90 % and interval tuned.
  * Margins, levels and the Weibull age are tuned on the development engines only. That uses
    their out-of-fold predictions with cross-conformal intervals, at C_f / C_p = 5, 10, 20, 50
    and 100.
  * Costs are pooled over seeds, with a bootstrap over test engines (seeds stacked, paired
    between policies).
* **Hypotheses** (the conclusion "holds" when all its conditions hold):
  * **H6a (RQ1):** GB+features has the lowest test RMSE, and every other ranked model is worse,
    with a 95 % interval of the difference above zero.
  * **H6b (RQ2):** test coverage of the 90 % CP-bins interval is ≥ 87 % (the Phase 4 bar), and
    its mean width is at most half the reference width (Phase 4: a third).
  * **H6c (RQ3):** all four of the following:
    * the tuned interval and tuned point policies both cost less than fixed age at every ratio
      (interval below zero);
    * the untuned point policy lets at least 25 % of engines fail (Phase 5: about half);
    * the 90 % interval costs less than the untuned point policy at every ratio;
    * the tuned interval and tuned point policies differ by at most 0.25 C_p at every ratio
      (Phase 5: −0.21 to +0.21).
* **Not tested.**
  * RQ4, RQ5, the cap and the API.
  * The within-flight time series, which published N-CMAPSS models read at 0.1 Hz. The flight
    mean may lose information.
  * Our numbers are therefore compared with our own models only, not with published N-CMAPSS
    results, which use other inputs and other scored samples.

RQ6 delivered: the protocol above, 5 seeds, 39 test engines (2,548 test windows per model and
seed). Results are in `reports/ncmapss/`:

* `summary.json`: constants, data, the three parts and the hypotheses;
* `benchmark_runs.csv` (test RMSE, NASA score, late share and fit time per model and seed);
* `costs.csv`;
* `critical_difference.png` and `cost_curves.png`;
* every prediction in `runs/`.

Notebook 10 recomputes the numbers from the runs. One whole run takes about 4 hours on two
processes of 2 threads (InceptionTime: about 18 minutes per seed).

| | C-MAPSS (Phases 3 to 5) | N-CMAPSS (RQ6) |
| --- | --- | --- |
| Best model, test RMSE | GB+features, every subset | GB+features, 6.93 flights (mean rank 1.78 over 45 blocks) |
| Runner-up | GB, v1.0 features | DrCIF, 7.70 (+0.76 [−0.26, +1.82]) |
| Last | DrCIF and MiniRocket | InceptionTime and MiniRocket, 11.8 and 10.4 |
| 90 % interval, test coverage | 94–95 % | 95.5 % [93.3, 97.4] |
| Width / reference width | 0.28–0.35 | 0.36 (24.7 / 69 flights) |
| Untuned point policy, engines failed | 46–54 % | 46 % |
| Tuned interval − fixed age, C_f / C_p = 20 | −1.1 to −1.8 | −0.53 [−0.65, −0.40] |

* **H6a (RQ1): rejected, narrowly.** GB+features again has the lowest RMSE and the best mean rank.
  * It is better than GB, the CNN, InceptionTime and MiniRocket, with every interval above zero
    (GB: +0.98 [+0.11, +1.83]; the others +3.2 to +5.0). Wilcoxon–Holm separates it from all four.
  * DrCIF is not separated: +0.76 [−0.26, +1.82], 30 blocks won by GB+features against 15,
    Holm p = 0.13. On DS02 and DS05, DrCIF and plain GB are better than GB+features.
  * The big change is DrCIF, last but one on C-MAPSS and second here. It reads the 11-flight
    window as a series and takes interval features (mean, slope, spread) over many sub-windows.
    That is close to the Phase 2 features, so the gap to GB+features shrinks. This is a likely
    reason, not a tested one.
  * The rest of the order holds. The Phase 2 features help gradient boosting. The CNN beats
    InceptionTime (37 blocks of 45, Holm p = 0.003). InceptionTime and MiniRocket tie at the bottom.
  * InceptionTime is unstable: RMSE 11.8 ± 1.5 over seeds, and a NASA score of 8 × 10⁸, because a
    few windows (19 of 12,740) are predicted 100 to 221 flights too late.
* **H6b (RQ2): holds.** Test coverage is 95.5 % [93.3, 97.4] for a nominal 90 %, and the mean
  width is 24.7 flights, 0.36 of the reference width of 69.
  * Near failure (true RUL < 11 flights) coverage is 93.9 % and the width 6.7 flights.
  * Out of fold, on the development engines, coverage is 89.6 %. The test set overshoots as on
    C-MAPSS (95 %), and for the same kind of reason: its mix of prediction bands differs from that
    of the calibration windows.
  * Coverage per data set is 92–98 %. 8 % of the test engines are covered less than 80 % of the
    time.
* **H6c (RQ3): rejected.** Two of its four conditions hold, two fail.
  * *Holds:* read as is, the point prediction lets 46 % of the engines fail, as on C-MAPSS. The
    90 % interval cuts the cost by 1.6 C_p at C_f / C_p = 5 and by 40 C_p at 100, every interval
    below zero.
  * *Fails: the tuned policies do not beat fixed age at every ratio.*
    * The tuned interval beats it from C_f / C_p = 20 (−0.53, −0.90 and −1.24 at 20, 50 and 100,
      every interval below zero), not at 5 and 10 (−0.10 and −0.21, intervals across zero).
    * The tuned point policy never beats it: −0.17 at 5, then +0.64 and +2.0 at 50 and 100, with
      intervals across zero.
    * Fixed age is a much stronger baseline here. It costs 1.54–2.69 C_p, against 1.65–5.32 on
      C-MAPSS. Lives vary less: the coefficient of variation is 0.17 on the test engines, against
      0.22–0.35 for the C-MAPSS training engines. So a fixed age wastes less. The model also errs
      more relative to a life: RMSE 6.9 flights on a median life of 77, against 13.4 cycles on a
      median of 199 for FD001. These are likely reasons, not tested ones.
  * *Fails: the tuned interval and the tuned point policies do not tie.* The difference is +0.07
    and −0.09 at 5 and 10, then −0.52, −1.54 and −3.24 at 20, 50 and 100. All five intervals
    include zero.
* **The gap at high ratios is one engine.** Engine 812 (DS08a, unit 12, life 58 flights) fails
  under the tuned point policy in every seed at C_f / C_p ≥ 10, and is the only engine that does.
  * Its prediction stops falling at 24.1 flights, 12 flights before failure, and stays there.
    The tuned point threshold is lead time + margin = 4 + 20 = 24 flights (19 in one seed), so the
    policy never fires. A margin of 21 would have caught it.
  * From C_f / C_p = 20 the tuned interval picks α = 0.01 (0.02 in one seed). In the band of
    predictions 18–36, the CP-bins half-width at α = 0.01 is 23–31 flights depending on the seed,
    so the lower bound reaches the lead time while the prediction is still at 27–35. No test engine fails, at the price of 23.5 flights
    wasted per engine against 18.6 for the tuned point policy.
  * So the interval wins through a wider effective margin, not through information that the
    point prediction lacks. The finding of Phase 5 stands: the interval works as a margin.
* **What carries over, and what does not.**
  * Carries over: gradient boosting on window features is the best or tied for best model; the
    CP-bins interval is calibrated and narrow; the prediction read as is fails half of the
    engines; a 90 % interval removes most of that cost without simulating any failure.
  * Does not carry over: the large gain over a fixed replacement age. With regular lives and only
    39 test engines, the prediction policies beat fixed age only at high failure costs, and then
    only the tuned interval does so with confidence.
* **Limits.**
  * 39 test engines; the cost intervals at high ratios are wide.
  * Only the flight means are used, not the 0.1 Hz series inside each flight. The models are
    compared with each other, not with published N-CMAPSS results.
  * The test predictions of GB+features barely change between seeds: the decision model is fitted
    on all 60 development engines. The seeds change the folds, hence the calibration and the
    tuned thresholds.
  * DS08d is missing (truncated at the source).

## 1. Problem

Version 1.0 predicts a single number ("40 cycles left") and is judged by RMSE. A maintenance
planner needs two more things:

* **how far the number can be trusted**, and
* **when to act**: too late means an in-service failure, too early wastes remaining life.

The question therefore moves from *"which model has the lowest RMSE?"* to
*"which prediction leads to the best maintenance decisions?"*

## 2. Research questions

### Core

| | Question | Hypothesis |
| --- | --- | --- |
| **RQ1** | Do time-series regressors (MiniRocket, DrCIF, InceptionTime) beat the gradient-boosting baseline and the 1D CNN on FD001 to FD004? | MiniRocket matches or beats gradient boosting at similar cost. |
| **RQ2** | Can prediction intervals reach 90 % coverage while staying narrow enough to be useful? | Conformal intervals stay within 90 % ± 3 points on FD001/FD003 and degrade on FD002/FD004. |
| **RQ3** | Does a maintenance policy that uses the interval cost less than one that uses the point prediction or a fixed replacement age? | Yes, and the gap grows with the ratio of failure cost to preventive-replacement cost. |

### Extensions (only once the core is delivered)

* **RQ4:** does data augmentation help RUL regression, for classical and for deep models?
* **RQ5:** does a drift alarm announce a real increase in error or a loss of interval coverage?
* **RQ6:** do the conclusions hold on N-CMAPSS (Arias Chao et al., 2021)?

## 3. Scope

In scope:

* Data: C-MAPSS FD001 to FD004. FD004 is added to `scripts/download_data.py` with its SHA-256.
* Models: histogram gradient boosting (point and quantile), 1D CNN (v1.0), MiniRocket and DrCIF
  regressors (aeon), InceptionTime regressor.
* Uncertainty: split conformal and conformalised quantile regression (CQR), calibrated on held-out
  **engines**, never on windows.
* Decisions: simulated maintenance policies (section 6).

**Out of scope:** chasing state-of-the-art RMSE on FD001, large Transformers, LLMs, any non-public data.

## 4. Data analysis (Phase 1)

Notebook 01 covered FD001 only: lifetimes, constant sensors, trajectories aligned at failure,
correlation with RUL and the capped target. Phase 1 extends this to all four subsets and turns
open assumptions of v1.0 (cap of 125, window of 30, global scaling) into measured decisions.

### 4.1 First measurements

Computed on the training files before writing this plan:

| Finding | FD001 | FD003 | FD002 | Consequence |
| --- | --- | --- | --- | --- |
| Missing values / duplicate (unit, cycle) | 0 / 0 | 0 / 0 | 0 / 0 | no cleaning needed; audit stays in the notebook |
| Distinct operating regimes | 1 | 1 | 6 | per-regime normalisation required for FD002/FD004 |
| Sensor variance explained by regime (median) | – | – | ≈ 100 % | without it, the degradation signal is invisible |
| Training rows at the RUL cap / with RUL < 30 | 39 % / 15 % | 49 % / 12 % | 40 % / 15 % | near-failure windows are rare; test sample weighting |
| Healthy-phase variance *between* engines (median over sensors, first 30 cycles) | 56 % | 63 % | – | engines start at different levels; test a per-engine baseline feature |
| Lag-1 autocorrelation of detrended healthy-phase noise (median) | −0.03 | – | – | the cycle-to-cycle noise is close to white |
| Most correlated sensor pairs (abs. Pearson) | s_9/s_14 0.96, s_11/s_12 0.85 | s_7/s_12 0.99, s_8/s_13 0.96 | – | redundant sensors; check effect on models |
| Median test history / median training life | 67 % | 67 % | 66 % | test engines are younger than the training fleet; matters for drift reference and calibration |

**A correction to v1.0.** `src/rul/drift.py` explains the failure of the Kolmogorov-Smirnov test
by correlation between consecutive cycles. The noise turns out to be nearly white; the dependence
comes from **engine-to-engine differences** (56 to 63 % of healthy-phase variance) and the
degradation trend. Samples are clustered by engine rather than serially correlated. The docstring
and notebook 03 are corrected in Phase 0.

### 4.2 Techniques and the decision each one informs

| Block | Technique | Question | Decision it informs |
| --- | --- | --- | --- |
| **A. Data audit** | schema, missing values, cycle continuity, history lengths, position of the test cut-off | Is the data clean, and how do test engines differ from training engines? | sanity checks, padding, evaluation protocol |
| **B. Lifetimes and labels** | Kaplan–Meier curves, Weibull fit, log-rank test FD001 vs FD003; label histogram of training windows | How do lifetimes differ between subsets, and how imbalanced is the target? | fixed-age baseline policy (section 6), survival models, sample weighting |
| **C. Operating regimes** | k-means on `setting_1..3` (k checked with silhouette), variance explained by regime, regime transitions per engine | How much of each sensor's variance is the flight condition rather than wear? | per-regime normalisation and regime features for FD002/FD004 |
| **D. Sensor quality** | monotonicity, trendability and prognosability (Coble & Hines, 2009); signal-to-noise ratio; mutual information with RUL; correlation clustering | Which sensors carry a usable degradation signal, and which are redundant? | feature selection, features for gradient boosting |
| **E. Degradation onset** | change-point detection per engine (PELT, `ruptures`); piecewise-linear fit | When does degradation become visible, measured in cycles before failure? | **an evidence-based RUL cap** instead of the literature's 125; window length |
| **F. Engine heterogeneity and noise** | variance decomposition / mixed-effects model (`statsmodels` MixedLM); ACF of detrended residuals; smoothing (EWMA, Savitzky–Golay) | How much do engines differ when healthy, and what does the noise look like? | per-engine baseline feature ("drift from own first N cycles"), smoothing, drift-monitor design |
| **G. Multivariate structure** | PCA (health index from the first components); UMAP of windows coloured by RUL and subset | Is there a low-dimensional degradation path? | health-index features, sanity check for learned representations |
| **H. Fault modes in FD003** | clustering of end-of-life signatures (sensor change between healthy baseline and failure) | Can the two unlabelled fault modes be recovered? | fault-mode features or models; explains errors on FD003 |
| **I. Distribution shift** | adversarial validation (classifier train vs test windows); comparison FD001 vs FD003 vs FD002 after normalisation | How different are test engines and other subsets from the training fleet? | calibration set design for RQ2, reference fleet for RQ5, transfer experiments |

Deliverable: `notebooks/04_data_analysis.ipynb`, with a closing table *finding → decision*, as in
notebook 01. Reusable parts (regime normalisation, sensor-quality metrics, change points) go to
`src/rul/` with unit tests.

## 5. Evaluation protocol (fixed before any experiment)

| Item | Choice |
| --- | --- |
| Model selection | 5-fold cross-validation grouped by **engine** on the training engines; the official test set is used **once**, at the end |
| Repetitions | 5 seeds per model × subset |
| Accuracy | RMSE against the raw **and** the capped true RUL (both conventions exist in the literature), MAE, NASA score (total and mean per engine) |
| Safety | share of late predictions among engines with fewer than 30 cycles left |
| Uncertainty | coverage, mean interval width, interval (Winkler) score; coverage measured per engine |
| Decisions | mean cost per engine, failures avoided, cycles of life wasted |
| Statistics | paired bootstrap over engines (95 % CI); Friedman test, then Wilcoxon signed-rank with Holm correction and a critical-difference diagram over subset × seed |

**Rule:** no claim in the README without a confidence interval or a statistical test.

Why this matters, measured on the v1.0 predictions (single seed): the 95 % bootstrap interval of the
gradient-boosting RMSE on FD001 is [11.6, 16.5], and the CNN − gradient-boosting difference
[−1.2, +3.3] is not significant. Against the capped truth, gradient boosting scores 12.9 instead of
14.1, which is within the range of published CNNs.

## 6. Decision simulation (RQ3)

* **Data:** training engines (run to failure) with out-of-fold predictions from the grouped
  cross-validation, so the true RUL is known at every cycle. Test engines stop before failure, so
  the outcome of a decision is unknown there.
* **Proposed policy:** replace when the **lower bound** of the interval drops below the planning
  horizon *H* (for example 10 cycles).
* **Compared with:** replacement at a fixed age (from the lifetime distribution, block B), a policy
  based on the point prediction, and an oracle that knows the true RUL.
* **Costs:** a failure costs *C_f*; a preventive replacement costs *C_p* plus the life wasted.
* **Output:** cost per engine as a function of *C_f / C_p* (5 to 100) for each policy, with
  bootstrap intervals.

## 7. Deliverables

1. Code in `src/rul/`: `conditions.py` (regimes), `analysis.py` (sensor quality, change points),
   `uncertainty.py`, `policy.py`, with unit tests; CI stays green.
2. Notebooks 04 to 07: data analysis, models on all subsets, uncertainty, maintenance decisions.
3. API: `/predict` returns `rul`, `lower`, `upper` and a recommendation (`ok`, `plan`, `replace`);
   it serves the best model instead of the CNN.
4. README rewritten around RQ1 to RQ3 and their measured answers.
5. A short write-up (4 to 6 pages), aimed at a PHM Society venue or a technical blog post.

## 8. Plan

About 10 hours per week.

| Phase | Content | Duration |
| --- | --- | --- |
| 0 | Rigour: bootstrap CIs, both RMSE conventions, corrected drift rationale, gradient boosting served by the API, FD004 download | 1–2 weeks |
| 1 | Data analysis on all subsets (section 4) | 2–3 weeks |
| 2 | FD002/FD004: regime normalisation, grouped cross-validation | 2 weeks |
| 3 | RQ1: aeon models, statistical comparison | 3 weeks |
| 4 | RQ2: conformal intervals, coverage and width | 2–3 weeks |
| 5 | RQ3: decision simulation, cost curves | 2 weeks |
| 6 | API, README, write-up | 2 weeks |
| | **Total** | **about 14–17 weeks** |

## 9. Success criteria

* Every result reproduces with `make` and is checked in CI.
* RQ1 answered with a critical-difference diagram, whichever model wins; a well-supported negative
  result counts.
* RQ2: coverage measured on all four subsets, with an explanation of any gap.
* RQ3: one cost curve comparing the four policies, with confidence intervals.

## 10. Risks

| Risk | Mitigation |
| --- | --- |
| InceptionTime too slow on CPU (4 subsets × 5 seeds × 5 folds) | happened in Phase 3: one 80 / 20 split instead of 5 folds, one network instead of five, every 3rd window (section "Phase 3 delivered") |
| Correlated windows break the conformal guarantee | calibrate on whole engines, report coverage per engine |
| Scope creep | RQ4 to RQ6 start only after Phase 6 is delivered |
| Evidence-based cap differs a lot between subsets | report both the fixed (125) and the measured cap, decide on validation folds |

## 11. New dependencies

Phase 1 needed none: lifetimes have no censoring (Kaplan–Meier reduces to the empirical survival
curve, the log-rank test is in SciPy), degradation onset uses a hinge fit in `src/rul/analysis.py`
instead of `ruptures`, heterogeneity is measured with a variance decomposition instead of a mixed
model, and PCA replaced UMAP. Phase 3 adds `aeon`, in an optional extra of `pyproject.toml` so the
API image stays small.

## References

* A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage propagation modeling for aircraft engine run-to-failure simulation", PHM 2008.
* X. Li, Q. Ding, J.-Q. Sun, "Remaining useful life estimation in prognostics using deep convolution neural networks", Reliability Engineering & System Safety, 2018.
* J. Coble, J. W. Hines, "Identifying optimal prognostic parameters from data: a genetic algorithms approach", Annual Conference of the PHM Society, 2009.
* Y. Romano, E. Patterson, E. Candès, "Conformalized quantile regression", NeurIPS 2019.
* A. Dempster, D. F. Schmidt, G. I. Webb, "MiniRocket: a very fast (almost) deterministic transform for time series classification", KDD 2021.
* M. Middlehurst, J. Large, M. Flynn, J. Lines, A. Bostrom, A. Bagnall, "HIVE-COTE 2.0: a new meta ensemble for time series classification", Machine Learning, 2021 (introduces DrCIF).
* R. F. Barber, E. J. Candès, A. Ramdas, R. J. Tibshirani, "Predictive inference with the jackknife+", Annals of Statistics, 2021.
* H. Ismail Fawaz et al., "InceptionTime: finding AlexNet for time series classification", Data Mining and Knowledge Discovery, 2020.
* J. Demšar, "Statistical comparisons of classifiers over multiple data sets", Journal of Machine Learning Research, 2006.
* M. Arias Chao, C. Kulkarni, K. Goebel, O. Fink, "Aircraft engine run-to-failure dataset under real flight conditions for prognostics and diagnostics", Data, 2021.
