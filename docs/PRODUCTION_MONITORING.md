# Production Monitoring, Calibration, and Drift Guide

The saved random-forest model is a strong ranking model, but its raw scores are
not formally calibrated probabilities and historical booking behaviour can
shift. This guide documents the production checks that were added to close that
gap:

1. validation-fitted probability calibration (raw vs Platt vs isotonic);
2. feature-level PSI drift monitoring between the training reference and the
   2017 arrival-year holdout;
3. score drift and temporal performance drift reporting;
4. a machine-readable health report with explicit retraining triggers.

All values below come from the real Hotel Booking Demand CSV, the saved pipeline
(`models/hotel_cancellation_pipeline.joblib`), and the untouched test split.

---

## Scripts and artifacts

```bash
# Run the calibration + drift monitor.
python scripts/run_monitoring.py

# Fail with exit code 2 when the overall monitoring status is alert.
python scripts/run_monitoring.py --fail-on-alert
```

Both commands read `data/hotel_bookings.csv`, the saved pipeline, and
`models/model_metadata.json`. The dashboard does **not** need the CSV; it reads
the generated reports and figures from the repository.

| Artifact | Contents |
|---|---|
| `src/monitoring.py` | Reusable calibration, PSI, temporal-check, and health-report code |
| `scripts/run_monitoring.py` | CLI entry point; optional `--fail-on-alert`, `--no-figure` |
| `models/monitoring_report.json` | Health status, thresholds, calibration table, drift table, score drift, temporal deltas, findings, retraining triggers |
| `models/risk_calibrator.joblib` | Fitted Platt and isotonic calibrators plus validation CV scores |
| `assets/production_monitoring.png` | Reliability curves on the test set and PSI bar chart |

The monitor verifies that the reproduced test ROC-AUC equals the metadata value
(within `1e-6`) and that the reproduced 2017 temporal ROC-AUC matches metadata
(within `1e-4`) before writing a report. A mismatch raises an error rather than
silently reporting inconsistent numbers.

---

## 1. Probability calibration

### Protocol

- **Fit partition:** the validation split only (23,712 bookings from the grouped
  60/20/20 split, seed 42).
- **Methods compared:**
  - `raw`: no transformation;
  - `platt`: logistic regression on the raw-score log-odds;
  - `isotonic`: monotone isotonic regression over raw scores.
- **Selection rule:** lowest 5-fold out-of-fold Brier score inside the
  validation split. The test set is never used for selection.
- **Reporting:** the selected method and the alternatives are scored once on
  the untouched test set (23,715 bookings). Each method's operating threshold is
  the calibrated probability corresponding to the saved raw threshold of
  `0.38`.

### Results

Validation CV Brier scores:

| Method | Validation CV Brier |
|---|---:|
| Raw | 0.10585 |
| Platt | 0.10288 |
| Isotonic (selected) | 0.10264 |

Untouched-test calibration diagnostics:

| Method | Operating threshold | Brier | Log loss | ECE | Mean predicted | Observed rate | Calibration slope | Calibration intercept |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw | 0.3800 | 0.10868 | 0.33906 | 0.04033 | 0.3703 | 0.3726 | 1.453 | 0.269 |
| Platt | 0.3918 | 0.10676 | 0.32711 | 0.01733 | 0.3728 | 0.3726 | 0.967 | -0.017 |
| Isotonic | 0.3965 | 0.10649 | 0.32611 | 0.01438 | 0.3730 | 0.3726 | 0.950 | -0.029 |

At the saved raw threshold `0.38`, the fitted calibrators map to `0.3918`
(Platt) and `0.3965` (isotonic).

### Interpretation

- Calibration reduces ECE substantially: raw `0.0403` -> Platt `0.0173` ->
  isotonic `0.0144` (about a 64% reduction for the selected isotonic layer).
- Brier and log loss improve modestly because the raw scores already rank well;
  the main gain is that predicted risk becomes closer to observed cancellation
  frequency in each probability band.
- ROC-AUC is essentially unchanged (`0.92383` raw, `0.92384` isotonic), as
  expected: any monotone calibration preserves ranking.
- At each method's mapped operating threshold, isotonic reaches recall `0.8182`
  and precision `0.7609` (F1 `0.7885`) versus raw `0.8027` recall, `0.7690`
  precision, and `0.7855` F1. The small difference comes from flat regions and
  boundary ties in the isotonic mapping, not from a different ranking.
- **Current dashboard behaviour:** Risk Prediction validates the booking,
  scores it with the saved pipeline, maps the raw ranking score through the
  saved isotonic calibrator, and displays the calibrated probability alongside
  the raw score and the raw `0.38` threshold (equivalent isotonic `0.3965`). If
  the calibrator is missing or invalid, it falls back to a clearly labelled raw
  score. The Production page surfaces the calibration diagnostics and drift
  evidence. Calibration was fitted on historical validation data, so monitor
  the diagnostics and recalibrate as booking behaviour drifts.

---

## 2. Drift monitoring

### Protocol

- **Reference:** all training rows in the grouped split (71,136 bookings from
  2015-2017).
- **Current:** 2017 arrival-year bookings (40,509 rows).
- **Covariate drift:** Population Stability Index (PSI) for 11 numeric and 9
  categorical features (20 monitored features). Numeric features use quantile
  bins; categorical features use the top categories in the reference.
- **Bands:** stable `< 0.10`, watch `0.10-0.25`, alert `>= 0.25`.
- **Score drift:** PSI comparing the saved model's scores on validation rows
  with its scores on 2017 rows, plus mean score, alert share at threshold
  `0.38`, and observed cancellation-rate change.
- **Temporal performance:** the section 16.5 temporal holdout (train 2015-2016,
  test 2017) refit with the selected estimator.
- **Health status:** the worst finding across covariate drift, temporal
  performance, calibration gap, and score drift.

### Covariate drift results

Counts: **1 alert, 0 watch, 19 stable**.

| Feature | Type | PSI | Status | Reference | Current |
|---|---|---:|---|---:|---:|
| `arrival_date_month` | categorical | 3.419 | ALERT | 11.7%* | 15.5%* |
| `adr` | numeric | 0.0866 | stable | 102.30 | 115.13 |
| `market_segment` | categorical | 0.0448 | stable | 47.1%* | 55.7%* |
| `customer_type` | categorical | 0.0445 | stable | 74.9%* | 83.1%* |
| `country` | categorical | 0.0411 | stable | 40.4%* | 31.7%* |
| `meal` | categorical | 0.0196 | stable | 77.8%* | 75.1%* |
| `total_of_special_requests` | numeric | 0.0173 | stable | 0.57 | 0.68 |
| `lead_time` | numeric | 0.0151 | stable | 103.38 | 109.62 |

\* Categorical reference/current values show the most common category share.
Remaining monitored features are stable with PSI below `0.015`.

### Score and outcome drift

| Signal | Reference | 2017 | Change |
|---|---:|---:|---:|
| Score PSI | — | — | 0.0108 (stable) |
| Mean predicted score | 0.3699 | 0.3736 | +0.0036 |
| Alert share (score >= 0.38) | 38.9% | 41.1% | +2.2 pp |
| Observed cancellation rate | 37.26% | 38.83% | +1.57 pp |

### Temporal performance drift

| Metric | Untouched random test | 2017 temporal holdout | Gap |
|---|---:|---:|---:|
| ROC-AUC | 0.9238 | 0.8686 | -0.0552 |
| Accuracy | 0.8366 | 0.7888 | -0.0479 |
| Precision | 0.7690 | 0.7690 | ~0.0000 |
| Recall | 0.8027 | 0.6518 | -0.1509 |
| F1 | 0.7855 | 0.7056 | -0.0799 |
| Brier | 0.1087 | 0.1478 | +0.0391 |

### Overall health status and findings

The generated report status is **alert** with two findings:

1. **Covariate drift alert:** `arrival_date_month` PSI `3.419` exceeds `0.25`.
2. **Temporal performance alert:** 2017 ROC-AUC is `0.0552` below the random
   test estimate (alert threshold `0.04`); recall drops `0.1509`.

**Interpretation of the month alert.** The dataset spans July 2015 through
August 2017. The 2017 holdout contains only January-August, whereas the training
reference includes months from all three years (including September-December
from 2015-2016). The large month PSI is therefore a calendar-coverage artifact
rather than evidence of a behavioural change in month preference. The next
largest feature PSI is ADR at `0.0866`, still stable. Production monitoring
should compare equal calendar windows (for example, year-over-year January-August
or rolling weekly cohorts) before paging on the month feature; the raw report
deliberately keeps the honest comparison and documents the caveat.

**Interpretation of the temporal alert.** This is the real drift signal: the
ranking remains reasonable (`ROC-AUC 0.8686`) but the threshold-based recall
falls sharply (`0.8027` -> `0.6518`) and calibration worsens (Brier `0.1087` ->
`0.1478`). Score PSI is stable (`0.0108`) and mean predicted risk is close to
observed, so the ranking is still usable for prioritisation with human review,
but recalibration/retraining review is triggered before claiming production
performance at the same operating point.

### Retraining triggers

The monitoring report records these rules:

- Any feature PSI `>= 0.25` for two consecutive weekly monitoring runs.
- 2017-style holdout ROC-AUC drop `>= 0.04` or recall drop `>= 0.05` versus the
  test baseline.
- Calibrated ECE `>= 0.05` or mean predicted vs observed gap `>= 0.05` on recent
  resolved bookings.
- Alert share (score `>= 0.38`) drifting by more than 10 percentage points from
  its reference.

Recommended cadence: run `python scripts/run_monitoring.py --fail-on-alert` on a
weekly schedule against resolved recent bookings, compare equal-length calendar
windows, retrain or recalibrate on a rolling window when a trigger holds, and
keep a human in the loop with the guardrails in the User Guide.

---

## 3. How this relates to the notebook and dashboard

- The notebook provides the grouped split, selected pipeline, untouched-test
  evaluation, temporal holdout, bootstrap intervals, and notebook-generated
  metadata.
- `src/monitoring.py` reuses the same shared preprocessing/split definitions
  (`src/preprocessing.py`) so calibration and drift checks match the notebook
  split and configuration.
- The **Production** page in `app.py` displays the report status, calibration
  table, reliability/drift figure, score drift, findings, retraining triggers,
  randomized replay results, and power analysis.
- The app never loads user-uploaded pickles and does not need the CSV; the
  monitoring scripts are run locally or in a scheduled job with the CSV.

---

## Limitations

- PSI thresholds (`0.10` watch, `0.25` alert) are conventional heuristics, not
  universal guarantees; choose them with the hotel's monitoring history.
- The 2017 comparison is a single historical holdout, not continuous production
  telemetry; calendar coverage confounds the month feature.
- Calibration was fit on validation rows from the historical split and may need
  refitting on recent resolved bookings.
- Features lack inventory, competitor pricing, weather, contact-centre data, and
  booking-pace/pace-of-sales signals.
- The monitoring layer does not replace a live field experiment; see
  [`LIVE_PILOT_PROTOCOL.md`](LIVE_PILOT_PROTOCOL.md).
