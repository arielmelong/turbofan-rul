# Is the prediction interval worth it? Remaining useful life, conformal intervals and maintenance cost on C-MAPSS

Ariel Tresor Djiola Melong · [PDF version](paper/paper.pdf) ·
[live demo](https://huggingface.co/spaces/arielmelong/turbofan-rul)

## Abstract

Work on remaining useful life (RUL) is usually ranked by RMSE. A maintenance planner needs to know
two more things: how far the number can be trusted, and when to act. This study asks three questions
on all four subsets of NASA C-MAPSS. The protocol of each was fixed before the experiment.

1. Do time-series regressors beat gradient boosting?
2. Can conformal prediction intervals reach their nominal coverage while staying narrow?
3. Does a replacement policy driven by the interval cost less than one driven by the point
   prediction or by a fixed replacement age?

Gradient boosting on window statistics and three engine-level features ranks first on every subset.
The critical-difference test separates it from MiniRocket, DrCIF, InceptionTime and a 1D CNN, and
MiniRocket is 5 to 8 cycles worse. Conformal intervals calibrated per band of predicted RUL reach
90 % coverage on all four subsets and are 16 to 27 cycles wide close to failure.

In a simulation on run-to-failure engines, acting on the prediction costs about half as much as a
Weibull-optimal fixed age when a failure costs 20 preventive replacements. Read as is, however, the
prediction lets half the engines fail. The interval fixes this, but only as a safety margin: a margin
tuned on past engines does as well. The interval's value is to set that margin without tuning, and
90 % is the right level on two subsets only.

On N-CMAPSS, whose test engines run to failure, the model ranking and the interval largely hold.
The prediction read as is again lets half the engines fail. The gain over a fixed age, however,
shrinks a lot (appendix C).

## 1. Introduction

Prognostics papers on C-MAPSS (Saxena et al., 2008) compare models by RMSE on the official test
engines, often from a single run. Three things limit what such a comparison can say.

* **Noise.** With 100 test engines, the 95 % bootstrap interval of one model's RMSE spans about five
  cycles. That is more than the gap between many published models.
* **Trust.** A point prediction says nothing about how far it can be trusted.
* **Cost.** RMSE does not measure what a maintenance decision costs.

This study replaces the single ranking with three research questions, each with a hypothesis, a
protocol and a decision rule written down before the experiment:

* **RQ1:** do time-series regressors (MiniRocket, DrCIF, InceptionTime) beat gradient boosting and a
  1D CNN on FD001 to FD004? *Hypothesis:* MiniRocket matches or beats gradient boosting at similar
  cost.
* **RQ2:** can prediction intervals reach 90 % coverage while staying narrow enough to be useful?
  *Hypothesis:* conformal intervals stay within 90 ± 3 points on FD001/FD003 and degrade on
  FD002/FD004.
* **RQ3:** does a policy that uses the interval cost less than one that uses the point prediction or
  a fixed replacement age? *Hypothesis:* yes, and the gap grows with the ratio of failure cost to
  preventive-replacement cost.

Every claim below comes with a bootstrap interval over engines or a statistical test. Every result is
rebuilt by one `make` target of the accompanying repository, and the C-MAPSS studies are checked by a
short run in CI (the N-CMAPSS data, 16 GB, are too large for CI). The final model, its interval and
the decision rule are served by a REST API.

## 2. Data and protocol

C-MAPSS simulates turbofan engines that degrade until failure.

* **Subsets.** FD001 and FD003 run under one operating condition; FD002 and FD004 switch between
  six. FD001 and FD002 have one fault mode (HPC degradation); FD003 and FD004 have two (HPC and fan).
* **Size.** There are 100 to 260 training engines and 100 to 259 test engines per subset.
* **Training engines** run to failure, so their true RUL is known at every cycle.
* **Test engines** stop at an unknown point before failure, and only the RUL at their last cycle is
  given.

**Selection never uses the test set.** All choices are made by 5-fold cross-validation grouped by
engine: windows of one engine overlap, so a split by window would leak. The feature pipeline
(regime clustering, scaling, sensor selection) is refitted inside every fold.

**Test engines are used once**, for the final numbers of RQ1 and RQ2. RQ3 cannot use them at all,
because the outcome of a decision is unknown for an engine that stops before failure.

**Validation errors are measured on windows with true RUL ≤ 150.** Test RULs stop at 145 (FD001/FD003)
and 195 (FD002/FD004), while 27–39 % of training windows lie beyond 150 cycles.

**Statistics.**

* Differences between models or policies are paired on the same engines.
* Their 95 % intervals come from a bootstrap that resamples whole engines (2,000 resamples, seeds
  stacked).
* The model ranking uses a Friedman test over subset × seed blocks, then Wilcoxon signed-rank tests
  with Holm correction (Demšar, 2006).

**Target.** The RUL is capped at 125 cycles, as is common (Li et al., 2018). The cap was tested
against 100 and 150 in cross-validation: both were worse on every subset (+1.0 to +4.1 cycles of
RMSE). RMSE is reported against both the raw and the capped truth, since the literature uses both.

## 3. Features

A data analysis on all four subsets set the pipeline.

* **Operating regimes.** On FD002/FD004, k-means on the three operational settings recovers the six
  regimes exactly. The regime explains ≥ 99.9 % (median) of sensor variance, and it changes between
  82–83 % of consecutive cycles. Each sensor is therefore standardised within its regime, row by row.
* **Base features.** Over a 30-cycle window, each informative sensor gives four statistics: last
  value, mean, standard deviation and slope.
* **Candidate features**, each tested alone against this default on the same out-of-fold windows:
  * *baseline*: the window mean minus the mean of the engine's first 10 cycles;
  * *age*: the cycle number;
  * *weighting*: windows near failure weigh more in training;
  * dropping the near-constant sensor `s_6`;
  * regime history.

A candidate was kept for a subset only if its 95 % interval for the change in RMSE lay entirely below
zero.

* **FD001:** nothing was kept.
* **FD002:** baseline and age, for 18.4 → 14.4 cycles (−3.97 [−4.54, −3.35]).
* **FD003:** age, for 16.0 → 14.7.
* **FD004:** age and weighting, for 18.4 → 17.6.

## 4. RQ1: model comparison

**Protocol.**

* **Data.** For each subset and seed, the training engines are split 80/20 by engine; the 20 % serve
  only for early stopping. Every model sees the same standardised windows and the same capped target,
  and is scored once on the official test engines.
* **Models.** Six regressors, five seeds each:
  * histogram gradient boosting (GB) with the selected features, and with the plain window
    statistics only;
  * a 1D CNN after Li et al. (2018);
  * InceptionTime (Ismail Fawaz et al., 2020);
  * MiniRocket (Dempster et al., 2021) and DrCIF (Middlehurst et al., 2021), from aeon.
* **Control.** GB on the plain window statistics, trained on every window instead of every third,
  measures what the thinning below costs.
* **Compute.** To fit a laptop CPU (about 26 hours in all), every model trains on every 3rd window.
  DrCIF uses 50 trees instead of 200, and InceptionTime is one network instead of an ensemble of five.

**Table 1.** Test RMSE against raw / capped truth, mean over five seeds. Standard deviation ≤ 0.9
cycles, except MiniRocket on FD001 (1.6).

| Model | FD001 | FD002 | FD003 | FD004 | Mean rank |
| --- | --- | --- | --- | --- | --- |
| GB, selected features | **13.4 / 12.2** | **23.9 / 11.3** | **14.1 / 12.5** | **26.4 / 13.7** | 1.12 |
| GB, window statistics only | 13.4 / 12.2 | 26.4 / 13.7 | 14.5 / 13.0 | 27.2 / 14.8 | 1.98 |
| 1D CNN | 15.3 / 14.2 | 27.1 / 15.2 | 16.3 / 15.2 | 29.0 / 17.6 | 3.10 |
| InceptionTime | 17.2 / 15.9 | 29.4 / 16.6 | 17.7 / 16.5 | 28.9 / 17.5 | 3.85 |
| DrCIF | 18.8 / 17.4 | 30.9 / 17.6 | 19.8 / 18.3 | 31.0 / 18.9 | 5.40 |
| MiniRocket | 18.4 / 17.2 | 32.1 / 20.7 | 19.1 / 17.5 | 33.5 / 22.3 | 5.55 |

![Critical-difference diagram over 4 subsets × 5 seeds](../reports/benchmark/critical_difference.png)

**RQ1: no; the hypothesis is rejected.**

* **The ranking.** The Friedman test over the 20 blocks gives p = 2 × 10⁻¹⁸. The Wilcoxon–Holm tests
  separate every pair except DrCIF and MiniRocket. The order is the same against capped truth and on
  validation RMSE; on the NASA score only that inseparable pair swaps.
* **MiniRocket**, expected to match gradient boosting, is 5.0 to 8.2 cycles worse. Its 95 % interval
  lies above zero on all four subsets, and on FD002/FD004 its median fit takes more than 100 times
  longer.
* **The gap is not only the extra features.** With the same information as the sequence models,
  gradient boosting still ranks second and beats the CNN in 18 of 20 blocks.
* **The selected features add a significant test gain** on FD002 (−2.52 [−3.71, −1.39]) and FD004
  (−0.77 [−1.41, −0.11]). On FD003 the cross-validation gain of −1.30 shrinks to −0.32 [−1.48, +0.95].
* **Thinning costs little.** The control trained on every window is 0.1–0.2 cycles worse than the
  thinned GB on FD001, FD002 and FD004, and 0.5 cycles better on FD003 (13.6, 26.6, 14.0 and 27.1
  cycles).
* **The simpler CNN beats InceptionTime** on FD001 to FD003 and ties on FD004, at a sixth to a
  fourteenth of the median fit time.
  * InceptionTime ends in global average pooling, which discards where in the window a pattern
    occurs. An earlier pooled version of the CNN was 3 cycles worse on validation.
  * This is a likely explanation, not a tested one.
* **No model removes the optimistic bias near failure.** Among test engines with fewer than 30
  cycles left, gradient boosting over-estimates the RUL of 56–72 %, and the CNN of 88–95 % on FD002
  to FD004. This bias drives RQ3.

The five seeds share the same test engines, so the Friedman and Wilcoxon p-values are optimistic. The
bootstrap intervals, which resample test engines with the seeds stacked, separate GB with the
selected features from every sequence model on every subset but one case: the CNN on FD003
(+2.13 [−0.08, +4.35]).

## 5. RQ2: prediction intervals

**Calibration with CV+** (Barber et al., 2021).

* The fitting engines are split into 5 folds by engine.
* Every held-out window with true RUL ≤ 150 is scored by the fold model that did not see its engine.
* A new window is predicted by all five fold models.

The intervals are for the capped RUL and are clipped to [0, 125]. The dangerous miss, a true RUL
below the lower bound, does not depend on this convention.

**Methods**, at a nominal level of 90 %:

* **QR:** quantile regression with gradient boosting, uncalibrated;
* **CP:** conformal prediction on the absolute residual;
* **CP-bins:** CP calibrated separately for predicted RUL < 50, 50–100 and ≥ 100 (a Mondrian
  variant);
* **CQR:** conformalised quantile regression (Romano et al., 2019).

**Selection rule.** The lowest validation Winkler score among the methods with mean validation
coverage ≥ 87 % on every subset. It picks CP-bins: 49.6, against 55.6 for CP, 61.1 for CQR and 64.9
for QR.

**Table 2.** CP-bins at 90 %, mean over five seeds, coverage against capped truth. The reference
interval, the 5–95 % range of the targets, ignores the sensors and is 118 cycles wide.

| | FD001 | FD002 | FD003 | FD004 |
| --- | --- | --- | --- | --- |
| Validation coverage | 93.4 % | 93.4 % | 90.2 % | 92.5 % |
| Test coverage [95 % CI] | 95.2 % [91.4, 98.2] | 93.7 % [90.8, 96.3] | 94.8 % [91.0, 98.0] | 94.8 % [92.1, 97.2] |
| Mean width, test (cycles) | 39.8 | 33.6 | 37.2 | 41.8 |
| Width with true RUL < 30, validation | 20.1 | 15.9 | 17.6 | 26.8 |
| True RUL below the lower bound, test | 1.8 % | 3.6 % | 3.8 % | 3.1 % |
| Validation engines covered < 80 % of the time | 9 % | 14 % | 18 % | 13 % |

**RQ2: yes. The hypothesis, as written, is rejected, in the safe direction on both counts:**
test coverage overshoots the 90 ± 3 band on FD001/FD003 (95.2 % and 94.8 %), and FD002/FD004 do
not degrade.

* **Coverage and width.** Calibrated intervals reach 90 % on all four subsets, on validation and on
  test, at about a third of the reference width.
* **Calibration is necessary.** QR alone covers 68–82 % on validation and leaves the true RUL below
  the lower bound for 13–17 % of test engines.
* **Calibrating per band halves the width near failure** (16–27 against 36–44 cycles for CP) at the
  same coverage. Its test Winkler score is lower than CP's on FD002 to FD004; on FD001 the difference
  is not significant.
* **The expected degradation on FD002/FD004 does not happen.** After per-regime standardisation,
  they behave like the single-condition subsets.
* **The test coverage overshoots** to about 95 % on FD001, FD003 and FD004 (93.7 % on FD002).
  * The guarantee is marginal over calibration windows spread evenly over 0–150 cycles. The test set
    mixes the bands in other proportions.
  * Its easy ends (true RUL < 30, and beyond the cap) are covered 92–100 % of the time.
  * Between 30 and 125 cycles, coverage is 89–94 %, except one band of FD003.
* **Coverage is marginal, not per engine.** 9–18 % of validation engines are covered on fewer than
  80 % of their windows. When the model misjudges an engine, it misjudges it for many consecutive
  cycles. A maintenance simulation therefore has to resample engines, not windows.

Windows of one engine are not exchangeable, so the finite-sample guarantee of CV+ holds only
approximately. Calibration and test still use disjoint engines.

## 6. RQ3: maintenance decisions

**Data.**

* The simulation runs on all training engines, which run to failure, with out-of-fold predictions:
  5 seeds × 5 folds by engine, every window from cycle 30 to failure.
* The CP-bins quantiles of an engine come from the windows of the other four folds
  (cross-conformal). Their 90 % intervals cover 89.8–89.9 % of windows on every subset.

**Decision model.**

* A replacement takes a lead time of L = 10 cycles to organise; L = 20 is a sensitivity check.
* At every cycle t, the policy sees the current prediction. The first time its rule fires, the
  replacement happens at t + L.
* It is **preventive** if the engine still runs at t + L, and costs C_p. Otherwise, or if the rule
  never fires, the engine **fails** and costs C_f.

**Cost** is a renewal-reward rate: total cost over total cycles of use, times the mean life, in units
of C_p. Replacing at the last possible moment costs 1, and running to failure costs C_f / C_p. Wasted
life is paid through more frequent replacements, so it needs no price per cycle.

**Policies.**

* **Oracle:** knows the true RUL; costs 1.
* **Fixed age:** the age that minimises the cost rate of a Weibull distribution fitted to the
  lifetimes of the other folds.
* **Point:** fires when the prediction ≤ L + m.
* **Interval:** fires when the CP-bins lower bound at level 1 − α ≤ L.

The point and interval policies run in two versions:

* **Untuned:** m = 0 (the prediction read as is) and α = 0.1 (the 90 % interval of RQ2).
* **Tuned:** m or α chosen, for each cost ratio, to minimise the cost on the engines of the other
  four folds, with the interval recalibrated without them.

**Expectation stated before running.** Near failure, CP-bins subtracts one constant from every
prediction in the band < 50. "Lower bound ≤ L" is then a point rule with a margin set by α, so the
tuned interval and tuned point policies should cost the same.

**Table 3.** Cost per engine life, L = 10, mean over 5 seeds [95 % bootstrap interval over engines].
Oracle = 1.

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

![Cost per engine life against C_f / C_p, lead time 10 cycles](../reports/decisions/cost_curves.png)

**Against a fixed age: yes, and the gap grows with C_f / C_p.**

* The tuned interval policy saves 0.57–0.73 C_p per life at C_f / C_p = 5, and 1.5–3.4 at 100. The
  gap is significant everywhere except FD001 at 100 (−1.53 [−2.48, +0.20]).
* The tuned point policy does the same.
* A fixed age has to come before most failures, so it wastes 80 to 110 cycles per engine at
  C_f / C_p = 5 (40–44 % of an average life) and 145 to 200 at 100 (71–81 %). The prediction
  policies waste 8 to 34 cycles and let 0.3–2.4 % of engines fail.

**Against the point prediction: it depends on how the prediction is used.**

* **Read as is**, the point policy lets 46–54 % of engines fail, because the predictions are
  optimistic near failure (section 4).
  * The 90 % interval cuts its cost by 1.7–2.0 at C_f / C_p = 5 and by 44–52 at 100. All 20
    differences are significant.
  * In this narrow sense the hypothesis holds.
* **With a safety margin tuned on past engines**, the point policy costs as little as the tuned
  interval, as expected, and often slightly less.
  * The 20 differences at L = 10 lie between −0.21 and +0.21.
  * Ten of them exclude zero: nine favour the point policy, and one favours the interval (−0.02).

**The per-band interval is not monotone in the prediction.**

* At L = 20, the tuned interval loses to the tuned point policy on FD001/FD003 at every ratio.
* CP-bins calibrates the band 50–100 separately and subtracts 30–48 cycles there at small α. The lower
  bound therefore drops when the prediction crosses 50, and the policy fires too early.
* A decision rule needs a bound that falls with the prediction.

**What the interval is worth: a margin chosen without tuning.**

* **Where 90 % is right.** On FD001/FD003, the 90 % interval matches the tuned point policy within
  the noise, and no run-to-failure engine had to be simulated to choose its margin.
* **Where it is too small.** On FD002/FD004, its near-failure margin (8 and 13 cycles) is smaller
  than the tuned one (11–13 and 18–22).
  * It lets 2.1–2.4 % of engines fail, and costs twice as much as the tuned policies at
    C_f / C_p = 100.
  * The tuned level there is 95–97 %.

The tuned margins barely depend on the cost ratio: 9 cycles on FD001/FD003 from C_f / C_p = 5 to 100.
Failures fall to almost zero within a few cycles of margin, and a larger margin only wastes life. A
fixed age, by contrast, has to move from about 130 to about 55 cycles over the same range.

**Misses are rarer per engine than per window.** 5.7 % of windows fall below the 90 % lower bound,
but only 0.4–2.4 % of engines fail with the 90 % policy. Only the windows near the decision matter,
and there the intervals are narrow and cover 96–98 % of the time.

## 7. From study to service

The served model combines the three answers.

* **Model:** gradient boosting with the selected features, fitted on all training engines.
* **Interval:** CP-bins, calibrated on out-of-fold scores and stored for levels from 50 % to 99.5 %.
* **Recommendation:** a monotone version of the RQ3 rule.
  * The decision bound is the prediction minus the near-failure half-width.
  * `replace` when the bound is at or below the lead time.
  * `plan` when it will be within a planning horizon if it keeps falling one per cycle. This state
    was not simulated.
  * `ok` otherwise.
* **Default level:** 90 % on FD001/FD003 and 97 % on FD002/FD004, from the tuned levels of RQ3.
* **Drift monitor:** a PSI per sensor against the training fleet, with a threshold learned on normal
  batches. On FD002/FD004 it reads sensors standardised within each regime. Appendix B measures
  what its alarm says about the model.

The rebuilt models reproduce the cross-validation RMSE of section 3 within 0.11 cycles. They also
reproduce the five-seed near-failure margins of RQ3 within 0.25 cycles.

## 8. Limitations

* **Simulated data.** Every engine runs to failure and is observed at every cycle. Real fleets have
  censored lives, missing cycles, inspections and lead times that vary. The RQ3 costs hold for the
  out-of-fold training engines; the C-MAPSS test engines cannot be costed. Appendix C costs the
  N-CMAPSS test engines, which run to failure, and the gain over a fixed age is much smaller there.
* **Cost model.** Costs are linear, C_f includes the replacement, and there is no inspection cost.
* **Rare failures.** At C_f / C_p = 100, the cost rests on a handful of failed engines, hence the
  wide intervals.
* **Tuning link.** The tuning engines of RQ3 were predicted by models that had seen the evaluated
  fold. The tuned and untuned policies share the same predictions, so their comparison is not
  affected.
* **Reduced compute budget.** RQ1 ran each model once per subset and seed, without tuning, on a
  thinned training set. A GPU and the full published setups could narrow the gaps. The CNN beating
  InceptionTime and gaps of 5–8 cycles make it unlikely that they would close them. Data
  augmentation does not close them either (appendix A).
* **Shared test engines.** The five seeds share the test engines; this is handled by the bootstrap,
  not by the rank tests.
* **Fault modes.** On FD003, HPC-mode engines are covered 85 % of the time and fan-mode engines 96 %.
  The mode is known only at failure, so the interval cannot be calibrated per mode.
* **Monitoring.** The drift alarm does not tell whether the model has become worse. For single-sensor
  faults, harm is about as likely after an alarm as without one: 7–17 % against 6–11 % of batches
  (appendix B).

## 9. Conclusion

* **A tuned tabular model is a strong baseline.** On C-MAPSS, gradient boosting with a few
  engine-level features beats four time-series models and a CNN. The rank tests agree, and so does
  the engine bootstrap except against the CNN on FD003.
* **Calibrated intervals hold** on all four subsets, including those with six operating conditions,
  and they are narrow where decisions are made.
* **The prediction pays only with a margin.** Acting on it halves the cost of a fixed replacement age
  at moderate failure costs, but only with a safety margin: read as is, the prediction lets half the
  engines fail.
* **The interval is that margin, not extra information.** A margin tuned on past engines does as
  well. The interval's contribution is a margin set by a level instead of by tuning.
  * The usual 90 % level is a convention, not a cost-optimal choice.
  * A decision rule should use a bound that is monotone in the prediction.

Reporting decisions next to RMSE, with intervals over engines, changes what counts as a better
model.

## References

* M. Arias Chao, C. Kulkarni, K. Goebel, O. Fink, "Aircraft engine run-to-failure dataset under real
  flight conditions for prognostics and diagnostics", Data, 2021.
* R. F. Barber, E. J. Candès, A. Ramdas, R. J. Tibshirani, "Predictive inference with the
  jackknife+", Annals of Statistics, 2021.
* J. Demšar, "Statistical comparisons of classifiers over multiple data sets", Journal of Machine
  Learning Research, 2006.
* A. Dempster, D. F. Schmidt, G. I. Webb, "MiniRocket: a very fast (almost) deterministic transform
  for time series classification", KDD 2021.
* H. Ismail Fawaz et al., "InceptionTime: finding AlexNet for time series classification", Data
  Mining and Knowledge Discovery, 2020.
* X. Li, Q. Ding, J.-Q. Sun, "Remaining useful life estimation in prognostics using deep convolution
  neural networks", Reliability Engineering & System Safety, 2018.
* M. Middlehurst, J. Large, M. Flynn, J. Lines, A. Bostrom, A. Bagnall, "HIVE-COTE 2.0: a new meta
  ensemble for time series classification", Machine Learning, 2021.
* Y. Romano, E. Patterson, E. Candès, "Conformalized quantile regression", NeurIPS 2019.
* A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage propagation modeling for aircraft engine
  run-to-failure simulation", PHM 2008.
* H. Zhang, M. Cisse, Y. N. Dauphin, D. Lopez-Paz, "mixup: beyond empirical risk minimization",
  ICLR 2018.

## Appendix A. Does data augmentation help? (RQ4)

The CNN of section 4 sees one training window in three and trails gradient boosting on the same
window statistics by 0.7 to 1.9 cycles. Too little data is a natural suspect. We tested three augmentations of the standardised
windows. Their sizes were measured on the training engines of each split and fixed before any run:

* **jitter:** white noise with half the cycle-to-cycle noise of each sensor;
* **offset:** one shift per window and sensor, with half the spread of the healthy level between
  engines. It imitates a new engine: when new, engines already differ, and 56–63 % of the healthy-phase
  variance of a sensor lies between engines (FD001/FD003; the reason for the *baseline* feature of
  section 3);
* **mixup** (Zhang et al., 2018): a convex combination of two windows and of their targets,
  λ ~ Beta(0.2, 0.2).

The CNN receives fresh augmentations at every epoch; early stopping uses clean validation windows.
Gradient boosting (plain window statistics, the same information as the CNN) receives its training windows
plus two augmented copies. The split, seeds and thinning are those of section 4. Without
augmentation, the runs reproduce section 4 to within 5·10⁻⁵ cycles.

**Table A1.** Change in test RMSE (cycles), augmented minus none, median over 20 blocks
(subset × seed), with blocks better / worse and the Wilcoxon p-value, Holm-corrected over the six
comparisons.

| | jitter | offset | mixup |
| --- | --- | --- | --- |
| CNN | −0.04 (11 / 9, p = 1) | **−0.34 (15 / 5, p = 0.0499)** | +0.22 (8 / 12, p = 1) |
| Gradient boosting | +0.21 (8 / 12, p = 1) | −0.10 (13 / 7, p = 0.71) | +0.01 (9 / 11, p = 1) |

* **Only `offset` helps the CNN, and barely.** It passes the decision rule fixed in advance:
  significant on test after Holm, and lower on validation (−0.14 cycles, not significant). Against
  the truth capped at 125 the evidence is clearer (−0.39 cycles, 16 / 4 blocks, p = 0.002).
  * Most of the gain is on FD004: −1.17 cycles [−1.62, −0.70], bootstrap over engines and seeds.
    There, the error close to failure (true RUL ≤ 30) drops from 11.2 to 8.7 cycles and the
    optimistic bias from 9.1 to 6.8.
  * On the three other subsets the intervals include zero.
  * With `offset`, the CNN still trails gradient boosting on every subset, by 0.6 to 1.5 cycles.
* **Generic augmentations do not help.** `jitter` changes nothing overall (p = 1); per subset its
  largest effect is −0.28 cycles on FD004. `mixup` raises the CNN's
  validation error close to failure by 0.71 cycles (p = 0.02).
* **Gradient boosting gains nothing on test.** `offset` and `mixup` lower its validation error by
  0.23 and 0.14 cycles (significant), too little to show on 100 to 259 test engines. Three times
  more real windows did not help it either (section 4), so its error is not limited by the amount
  of data.
* **`mixup` is unsafe near failure.** Blending a window close to failure with a healthy one produces
  a target in between, so predictions close to failure move up. Among test engines with fewer than
  30 cycles left, gradient boosting with `mixup` is late on 5 points more of them (worse in 15
  blocks, better in 3, p = 0.03); with `offset`, on 5 points fewer (better in 14, p = 0.04).

In short, the useful augmentation encodes a measured property of the fleet, and even it does not
change the ranking of section 4. The study tests one strength per augmentation and one deep model.

## Appendix B. Does a drift alarm announce a worse model? (RQ5)

A drift monitor compares incoming data with the training fleet. The question that matters in
service is different: has the model become worse? We simulated shifts of the incoming engines and
measured both the alarm and the model's error and coverage on the same batches.

**Set-up.**

* **Folds.** Training engines only. Per subset and seed (0–4), 5 folds by engine. The served model,
  its CP-bins interval (default level) and the monitor are built on 4 folds. The interval is
  calibrated on the out-of-fold scores of the other folds' models.
* **Monitor.** Per sensor, the PSI against a reference fleet (55 % of the engines), divided by that
  sensor's 95th percentile on normal batches. It raises an alarm when the largest normalised value
  exceeds a threshold set on batches of 5 normal engines. On FD002/FD004 it reads sensors
  standardised within each operating regime.
* **Scenarios** for the held-out fold:
  * the engines as they are;
  * each engine cut at a random share of its life, U(0.35, 1), which matches the test fleets;
  * one sensor shifted by +0.5, +1 or +2 standard deviations, or made three times noisier, every
    sensor in turn;
  * the training engines of the other fault mode (FD001 ↔ FD003, FD002 ↔ FD004).
* **Harm.** Each scenario is scored on 200 batches of 5 engines per fold, 5,000 per subset. A batch
  is *harmed* if its RMSE (windows with true RUL ≤ 150) exceeds the 97.5th percentile of the
  fold's normal batches, or its coverage falls below their 2.5th percentile.
* Hypotheses and thresholds were fixed before any batch was scored.

**Table B1.** Share of batches with an alarm and share harmed.

| | FD001 | FD002 | FD003 | FD004 |
| --- | --- | --- | --- | --- |
| Normal engines | 1.4 / 3.4 % | 1.2 / 3.7 % | 2.9 / 3.4 % | 1.4 / 3.3 % |
| Engines cut early in life | 30 / 26 % | 50 / 18 % | 21 / 22 % | 30 / 16 % |
| Other fault mode | 94 / 76 % | 91 / 79 % | 24 / 31 % | 9 / 7 % |
| Sensor faults: harmed after an alarm / without | 13 / 11 % | 9 / 11 % | 17 / 10 % | 7 / 6 % |

* **H5a, young engines raise alarms without harm: rejected on every subset.**
  * Cut engines raise alarms in 21–50 % of the batches. Their RMSE is also 11–15 % higher, near the
    cap of 125 where the target bends.
  * Coverage changes by less than 1 point: the per-band calibration absorbs the larger error.
* **H5b, faults harm without an alarm: holds on FD001 and FD003.**
  * A three times noisier s_9 (FD001) harms 59 % of the batches and raises an alarm in 16 %.
  * A three times noisier s_12 (FD003) harms 69 % and raises an alarm in 5 %.
  * s_14 on FD002 (44 % harmed, 1 % alarms) narrowly misses the 50 % bar.
  * The per-sensor scaling of the PSI is the cause. Sensors that differ a lot between normal
    batches get a large divisor, and the monitor becomes nearly blind to them. The model, on the
    other hand, uses their window spread.
* **H5c, the alarm does not rank sensors by harm: holds on FD002–FD004.** For +1 std offsets,
  Spearman's ρ is 0.24, 0.49 and −0.43 there. It fails narrowly on FD001 (0.53).
* **Many alarms are harmless.**
  * 5 to 36 of the 60–64 fault scenarios per subset raise an alarm in at least 90 % of the batches
    while harming at most 10 %.
  * Pooled over the faults, a batch is harmed in 7–17 % of the cases after an alarm and in 6–11 %
    without one.
* **A whole fleet change is the case the monitor handles.** A model that never saw the second
  fault mode is harmed on 76–79 % of the batches, and the alarm fires on 91–94 % of them.
* **Direction of the harm.** Where single-sensor faults do harm, the model mostly predicts less life
  than is left, which leads to early replacement rather than in-service failure.

On FD002/FD004 the standardised monitor raises false alarms on 1.2 % and 1.4 % of normal batches,
under the 3 % fixed in advance, so the API serves it there too.

**Reading.** A data-drift monitor answers "does this batch look like the training fleet?". That
coincides with "is the model still accurate?" only when the whole fleet changes. For single
sensors, the monitor weighs them by their normal variability and the model by its reliance on them.

A check weighted by the model's sensitivity to each sensor is the natural next step. Its
threshold would have to be learned on normal batches, as here. The study is limited to simulated,
positive, single-sensor faults and to batches of 5 engines.

## Appendix C. Do the answers hold on N-CMAPSS? (RQ6)

N-CMAPSS (Arias Chao et al., 2021) simulates whole flights under real flight profiles. Lives are
counted in flights, the operating conditions change all the time, and the test engines run to
failure. That last point allows what C-MAPSS did not: costing the policies on held-out engines.

**Set-up.**

* **Data.** 9 data sets (DS01–DS08c): 60 development and 39 test engines, lives of 48–100 flights.
  The data sets are pooled into one fleet. DS08d is left out because the published file is
  truncated.
* **Rows.** Each sensor is regressed on degree-3 polynomial terms of altitude, Mach, throttle angle
  and inlet temperature. The fit uses the healthy flights of the fitting engines and is repeated
  inside every fold. A flight becomes one row: the mean residual of each of its 14 sensors. The
  pipeline, models, interval and policies of sections 3–6 then run unchanged.
* **Constants.** The time constants are those of C-MAPSS scaled by the ratio of median lives
  (74.5 / 207 = 0.36): window 11 flights, lead time 4, interval bands at predicted RUL 18 and 36.
  There is no RUL cap, and GB+features uses FD002's feature selection.
* **Runs.**
  * RQ1: per seed (0–4), an 80 / 20 split of the development engines; every model predicts every
    test window.
  * RQ2 and RQ3: 5-fold out-of-fold predictions of GB+features calibrate the interval and tune the
    policies. A model fitted on all development engines is then scored on the test engines.
* Hypotheses and thresholds were fixed before any model was scored.

**Table C1.** Test results, five seeds; differences with 95 % bootstrap intervals over test
engines.

| | C-MAPSS | N-CMAPSS |
| --- | --- | --- |
| GB+features, test RMSE | 13.4–26.4 cycles (raw truth) | 6.93 flights |
| Runner-up, minus GB+features | GB, window statistics only | DrCIF, +0.76 [−0.26, +1.82] |
| Mean rank of GB+features (blocks) | 1.12 (20) | 1.78 (45) |
| 90 % interval: test coverage | 94–95 % | 95.5 % [93.3, 97.4] |
| Width / reference width | 0.28–0.35 | 0.36 |
| Untuned point policy: engines failed | 46–54 % | 46 % |
| Tuned interval − fixed age, C_f / C_p = 20 | −1.1 to −1.8 | −0.53 [−0.65, −0.40] |
| Tuned point − fixed age, C_f / C_p = 20 | −1.1 to −1.9 | −0.01 [−0.74, +1.74] |

* **H6a, GB+features beats every other model: rejected, narrowly.**
  * GB+features has the lowest RMSE and the best mean rank. Wilcoxon–Holm and the bootstrap
    separate it from GB (+0.98), the CNN, InceptionTime and MiniRocket (+3.2 to +5.0).
  * DrCIF is not separated: it wins 15 of 45 blocks, Holm p = 0.13. It was last but one on C-MAPSS.
    Its interval statistics over sub-windows resemble the window features of section 3, a likely but
    untested reason.
* **H6b, the interval covers at least 87 % and is at most half the reference width: holds.**
  * Coverage is 95.5 % for a nominal 90 %. It overshoots as on C-MAPSS; out of fold it is 89.6 %.
  * Near failure the interval is 6.7 flights wide.
* **H6c, the RQ3 conclusions carry over: rejected.**
  * Two of its four conditions hold. Read as is, the prediction lets 46 % of the engines fail. The
    90 % interval costs 1.6 C_p less at C_f / C_p = 5 and 40 C_p less at 100.
  * Fixed age is much harder to beat. The tuned interval beats it only from C_f / C_p = 20 (−0.53
    to −1.24). The tuned point policy never does with confidence.
  * Lives vary less than on C-MAPSS (coefficient of variation 0.17 against 0.22–0.35), and the
    model's error is larger relative to a life.
  * The tuned interval and the tuned point policy differ by up to 3.2 C_p at C_f / C_p = 100, with
    every interval including zero.
* **One engine separates interval and point.**
  * From 12 flights before failure onwards, the prediction for engine 812 (DS08a) stays at 24.1
    flights. The tuned point threshold is 4 + 20 = 24 flights, so the point policy never fires and
    the engine fails in every seed.
  * At α = 0.01 the interval subtracts 23–31 flights in that prediction band, so it fires in time.
    The price is 5 more flights wasted per engine.
  * The section 6 reading stands: the interval acts as a wider margin, not as extra information.

**Reading.** The ranking of models and the calibration of the interval carry over to a data set
with continuously changing conditions, after a simple per-flight reduction. The value of acting on
predictions does not carry over automatically. It depends on how much lives vary and on how
precise the prediction is relative to a life. With regular lives, a fixed age is a strong policy,
and a test fleet of 39 engines cannot separate the alternatives except at high failure costs. The
study uses flight means only, not the 0.1 Hz series within a flight. It compares our models with
each other, not with published N-CMAPSS results.
