# Hotel Cancellation Risk Manager - Project Guide

This guide explains what the project uses and why, what it produces, how to read
the outputs, what changed, who should use it and how, and where the limits are.
It is written for both technical and non-technical readers.

- Repository: <https://github.com/OmarHanii-bit/Hotel-Cancellation-Risk-Manager>
- Live dashboard: <https://hotel-cancellation-risk-manager-m7zhrkvpsgx9hsvdevkoes.streamlit.app/>
- Notebook: `notebooks/hotel_cancellation_analysis.ipynb`
- Dashboard: `app.py` (six pages)
- Model artifact: `models/hotel_cancellation_pipeline.joblib`
- Metadata: `models/model_metadata.json`
- Monitoring report: `models/monitoring_report.json`
- Monitoring guide: [`PRODUCTION_MONITORING.md`](PRODUCTION_MONITORING.md)
- Live pilot protocol: [`LIVE_PILOT_PROTOCOL.md`](LIVE_PILOT_PROTOCOL.md)

---

## 1. What this project is

A supervised binary-classification project that estimates the risk that a hotel
reservation will be canceled, using only information known when the booking is
created. Raw random-forest scores are mapped through a validation-fitted
isotonic calibrator to a calibrated cancellation probability, and the app
returns that probability, the raw ranking score, a low / medium / high band, and
an explanation of the factors that moved the score.

The project is not a cancellation guarantee and not a causal model. It is a
decision-support tool for prioritising confirmation conversations, reviewing
terms, and planning overbooking.

### Task definition

| Item | Value |
|---|---|
| Task | Supervised binary classification |
| Target | `is_canceled` (0 = completed, 1 = canceled) |
| Prediction moment | When the reservation is created |
| Intended users | Revenue, reservations, commercial, analytics, and teaching audiences |
| Output | Estimated cancellation risk, predicted class at a saved threshold, and local SHAP drivers |

---

## 2. What was used and why

### 2.1 Dataset

- **Hotel Booking Demand** from Kaggle:
  <https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand>
- Original research: Antonio, Almeida and Nunes (2019), *Hotel booking demand
  datasets*, Data in Brief 22.
- License: CC BY 4.0.
- Raw data: 119,390 reservations and 32 columns from a city hotel and a resort
  hotel, 2015-2017.
- SHA-256 of the real CSV:
  `7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06`

The CSV is **not committed**. It is 17.3 MB and is easy to download from Kaggle.
Keeping it out of Git makes the repository reproducible without shipping data.

### 2.2 Cleaning decisions

| Issue | Decision | Why |
|---|---|---|
| Missing `children` | Fill with 0 | Only 4 rows; missing means no children recorded |
| Missing `country` | Fill with `Unknown` | Preserve the booking; country is not always captured |
| Missing `agent` / `company` | Keep presence flags, drop IDs | Missingness is informative; IDs are high-cardinality |
| Zero guests or zero nights | Remove | Not a valid stay |
| Negative ADR or ADR above 1,000 | Remove | Invalid or extreme data-entry error |
| Exact duplicate rows | Retain; group-aware split | No booking ID; likely separate rooms in group bookings |
| Post-outcome fields | Remove | Not available at booking time |

Cleaning removes 827 rows. The final analysis set contains **118,563 bookings**
with a **37.26%** cancellation rate. The 31,994 exact duplicate profiles are
retained because dropping them would remove 46% of all cancellations and lower
the target rate from 37.0% to 27.5%.

### 2.3 Leakage controls

These fields are excluded because they reveal the outcome or accumulate after
booking:

- `reservation_status`, `reservation_status_date`
- `assigned_room_type`, `booking_changes`, `days_in_waiting_list`
- `arrival_date_year`, `arrival_date_week_number`, `arrival_date_day_of_month`
- `agent` and `company` IDs (presence is captured by `has_agent` / `has_company`)

The preprocessing pipeline is fitted on the training partition only.

### 2.4 Split protocol

- Group-aware stratified 60/20/20 split using `StratifiedGroupKFold`, seed 42.
- Identical booking profiles are kept in exactly one partition.
- Training: 71,136 rows; validation: 23,712; test: 23,715.
- The test set is used once, after model choice and threshold selection are fixed.
- A separate temporal check trains on 2015-2016 and tests on 2017.

### 2.5 Models compared

| Model | Why it is included |
|---|---|
| DummyClassifier (majority class) | Establishes the accuracy floor and shows why accuracy alone is misleading |
| Logistic Regression | Linear, fast, interpretable benchmark |
| Random Forest | Non-linear bagging; captures interactions and is robust to outliers |
| Gradient Boosting | Sequential error correction with a different inductive bias |

The selected model is a **tuned Random Forest** with 400 trees, maximum depth 30,
2,048 leaves per tree, and a validation-selected operating threshold of **0.38**.
The compact search grid keeps the artifact deployable (about 14.4 MB).

### 2.6 Why this evaluation design

- **Grouped split:** prevents the same booking profile from appearing in training
  and test data.
- **Validation-only tuning and threshold selection:** keeps the test set honest.
- **ROC-AUC and F1:** appropriate for a moderately imbalanced target where both
  false alarms and missed cancellations matter.
- **Brier score and reliability curve:** checks whether scores behave like
  probabilities.
- **Temporal holdout:** estimates the cost of time shift, which a random split
  cannot show.
- **Bootstrap intervals:** separates a point estimate from sampling uncertainty.
- **SHAP:** explains global and individual model behaviour.

---

## 3. What the project produces

### 3.1 Headline test metrics

| Metric | Validation | Untouched test |
|---|---:|---:|
| Accuracy | 0.8478 | 0.8366 |
| Precision | 0.7832 | 0.7690 |
| Recall | 0.8179 | 0.8027 |
| F1 | 0.8002 | 0.7855 |
| ROC-AUC | 0.9277 | 0.9238 |
| Brier score | 0.1059 | 0.1087 |

Temporal holdout (train 2015-2016, test 2017): ROC-AUC 0.8686, F1 0.7056,
recall 0.6518. The drop is the time-shift signal a production team should
monitor.

### 3.2 Production evidence

**Probability calibration (validation-fit, test-scored).** Platt and isotonic
calibrators were fit on the validation split only, compared by 5-fold
out-of-fold Brier score, and the selected isotonic layer was scored once on the
untouched test set:

| Method | Validation CV Brier | Test Brier | Test log loss | Test ECE | Test ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Raw | 0.10585 | 0.10868 | 0.33906 | 0.04033 | 0.92383 |
| Platt | 0.10288 | 0.10676 | 0.32711 | 0.01733 | 0.92383 |
| Isotonic (selected) | 0.10264 | 0.10649 | 0.32611 | 0.01438 | 0.92384 |

At the saved raw threshold `0.38`, the calibrators map to `0.3918` (Platt) and
`0.3965` (isotonic). Isotonic cuts ECE by about 64% while preserving ranking.
The fitted calibrators and validation CV scores are saved in
`models/risk_calibrator.joblib`.

**Drift monitoring (training reference vs 2017 holdout).** PSI was computed for
20 features (numeric quantile bins; categorical top-category shares) with bands
stable `< 0.10`, watch `0.10-0.25`, alert `>= 0.25`. Result: **1 alert, 0 watch,
19 stable**. The single alert is `arrival_date_month` PSI `3.419`, a
calendar-coverage artifact because the 2017 holdout covers January-August while
the reference includes all months; the next highest feature is `adr` at `0.0866`
(stable). Score PSI is `0.0108` (stable); mean score moves `0.3699` → `0.3736`,
alert share `38.9%` → `41.1%`, observed cancellation rate `37.26%` → `38.83%`.

**Temporal performance and health status.** The 2017 temporal holdout lowers
ROC-AUC by `0.0552` (alert threshold `0.04`), recall by `0.1509`, F1 by `0.0799`,
and raises Brier by `0.0391`. The report therefore stores status **alert** with
two findings (month PSI artifact; temporal performance drop) and explicit
retraining triggers. This is an honest review trigger, not a claim that the
model is production-ready without recalibration.

**Randomized replay and power analysis.** On the untouched test set (23,715
bookings, 8,836 cancellations), contacting the top 20% by model score (4,743
bookings) captures `51.06%` of cancellations (bootstrap 95% CI `50.32%-51.77%`)
versus `20.00%` expected under random contact (95% replay interval
`19.34%-20.68%`), an absolute lift of `+31.06 pp` (`2.55x`; hypergeometric
replay p-value `0.0002` from 5,000 allocations). The model also captures `13.4%`
at 5% budget, `26.8%` at 10%, `69.1%` at 30%, and `90.3%` at 50%. A 1:1 live
pilot at baseline `37.26%`, alpha `0.05`, power `0.80` needs `4,055` bookings per
arm (`8,110` total) to detect a 3 pp reduction, `1,454` per arm for 5 pp, and
`9,142` per arm for 2 pp. This measures targeting efficiency only; **live
experimental validation has not been executed** and requires a hotel partner
(see [`LIVE_PILOT_PROTOCOL.md`](LIVE_PILOT_PROTOCOL.md)).

### 3.3 New classification evidence

**Cost-sensitive thresholds (validation only).** The saved F1 threshold of 0.38
is one policy, not a universal optimum. If a missed cancellation and a false
alarm cost the same, the cost-optimal threshold is about 0.46. At a 2:1 cost
ratio it is about 0.34; at 3:1 about 0.25; at 5:1 about 0.23. The full table is
in notebook Section 15.2 and dashboard Model Insights.

**Cumulative gains and lift (test set).** Ranking bookings by the saved score:

| Share contacted | Cancellations captured | Lift vs random |
|---|---:|---:|
| 5% | 13.4% | 2.68x |
| 10% | 26.8% | 2.68x |
| 20% | 51.1% | 2.55x |
| 30% | 69.1% | 2.30x |

This is the operational case for prioritisation: a limited team can capture a
large share of cancellations by focusing on the highest-risk bookings.

**Bootstrap 95% intervals (test set, 500 resamples).**

| Metric | Estimate | 95% interval |
|---|---:|---:|
| Accuracy | 0.8366 | 0.8318 - 0.8410 |
| Precision | 0.7690 | 0.7598 - 0.7764 |
| Recall | 0.8027 | 0.7947 - 0.8113 |
| F1 | 0.7855 | 0.7789 - 0.7923 |
| ROC-AUC | 0.9238 | 0.9205 - 0.9271 |

The intervals describe sampling uncertainty within this test set. They do not
include temporal drift.

**Segment x lead-time matrix.** Segments with at least 50 test bookings are
shown and cells with fewer than 10 bookings are masked (Aviation, 49 bookings,
and Undefined, 1 booking, are excluded; four tiny cells are hidden). The highest
stable cell is Groups at 366+ days (85.5% cancellation, n=449). Groups and
Online TA become markedly riskier as the booking horizon lengthens, while Direct
bookings at 0-7 days are much lower (6.0%, n=1,021). The matrix is descriptive
and should be read with the booking counts.

**Collinearity and feature value (Sections 7 and 12.1).** VIF computed from the
inverse correlation matrix is effectively infinite for `total_nights`,
`total_guests`, and their component night and guest counts because the
aggregates are exact sums. `is_family` has VIF 7.67; every other feature is
between 1.04 and 1.69. Tree ensembles are unaffected by linear collinearity and
logistic regression is regularized. A validation ablation holding the split and
estimator constant shows that removing the five engineered features changes
ROC-AUC from 0.8932 to 0.8931 and F1 from 0.7242 to 0.7240. The aggregates are
kept for business readability, not because they lift a linear model.

### 3.4 Figures and files

The notebook writes figures to `assets/`, including:

- validation confusion matrices, ROC and precision-recall curves
- model comparison and threshold sweep
- final test evaluation and calibration
- SHAP global, dependence, and local explanations
- cost-sensitive threshold analysis (`cost_threshold_analysis.png`)
- segment risk matrix (`segment_risk_matrix.png`)
- cumulative gains (`test_cumulative_gains.png`)
- bootstrap confidence intervals (`test_metric_confidence_intervals.png`)

The production scripts additionally write:

- `models/monitoring_report.json` and `models/risk_calibrator.joblib`
- `assets/production_monitoring.png` (calibration curve and PSI)
- `reports/experiment_report.json` and `assets/experiment_replay.png`

The notebook writes:

- `models/hotel_cancellation_pipeline.joblib` - complete fitted pipeline,
  LZMA-compressed.
- `models/model_metadata.json` - metrics, split provenance, feature importance,
  form options, dashboard aggregates, cost sensitivity, targeting value, and
  confidence intervals. No raw booking rows are embedded.

The dashboard reads these artifacts. It never loads user-uploaded pickles,
because `joblib.load` can execute arbitrary code.

---

## 4. How to read the outputs

### 4.1 The score

- Risk Prediction shows a **calibrated cancellation probability** produced by
  mapping the raw model score through the validation-fitted isotonic calibrator
  (test ECE `0.0144` vs raw `0.0403`). The raw ranking score remains visible;
  if the calibrator artifact is missing or invalid, the page clearly labels a
  fallback raw score as uncalibrated.
- The saved raw-score threshold is **0.38** (equivalent isotonic probability
  `0.3965`). At or above it, the dashboard labels the booking **High risk**.
- Medium risk runs from about 0.21 to 0.38; low risk is below about 0.21.
- The bands are communication aids derived from the threshold. They are not a
  second model.

### 4.2 Metrics

- **Accuracy** is the share of all bookings classified correctly. It can hide
  poor minority-class performance; the baseline reaches 62.7% by always
  predicting "not canceled".
- **Precision** answers: of bookings flagged as likely to cancel, how many
  actually canceled?
- **Recall** answers: of bookings that canceled, how many did the model flag?
- **F1** balances precision and recall.
- **ROC-AUC** measures ranking quality across all thresholds.
- **Brier score** measures probability error; lower is better.
- **Lift** compares capture rate with random contact.

### 4.3 Charts

- **ROC curve:** higher and closer to the top-left is better. The diagonal is
  chance.
- **Precision-recall curve:** useful when the positive class is less common.
- **Calibration curve:** points near the diagonal mean predicted risk matches
  observed cancellation frequency.
- **Confusion matrix:** counts of true positives, true negatives, false
  positives, and false negatives.
- **Gains curve:** how much of the cancellation population is captured as more
  bookings are contacted.
- **SHAP summary:** direction and size of each feature's contribution. Positive
  values push toward cancellation.
- **Segment matrix:** observed cancellation rate for each segment and lead-time
  band; read with the counts.

### 4.4 Interpretation cautions

- SHAP explains this model on this dataset, not the true causal effect of a
  policy change.
- Correlated features share credit.
- Country and channel effects may reflect market mix rather than guest behaviour.
- The model is observational. It does not prove that changing a feature would
  change cancellation.
- The threshold is a policy choice. The cost table shows how it should move when
  the business cost of errors changes.

---

## 5. What was added, changed, or removed, and why

### Added

| Addition | Why |
|---|---|
| Cost-sensitive threshold analysis | F1 treats both error types as equally costly; hotel operations do not |
| Cumulative gains and lift | Shows the value of a limited contact list |
| Bootstrap confidence intervals | Communicates sampling uncertainty instead of single numbers |
| Segment x lead-time matrix | Finds where risk concentrates; segments under 50 test bookings excluded and cells under 10 masked |
| VIF collinearity check | Documents structural collinearity from engineered sums |
| Validation feature ablation | Shows engineered features add negligible linear-model lift (ROC-AUC 0.8932 vs 0.8931) |
| Role-based User Guide page | Makes the dashboard usable by seven distinct audiences |
| Requirement-to-evidence map | Makes the classification brief auditable |
| Production calibration layer | Converts raw ranking scores into calibrated risk and reports ECE/Brier on test |
| Drift monitoring and health report | Detects feature/score/performance drift with explicit retraining triggers |
| Randomized replay and power analysis | Quantifies outreach targeting lift and live-pilot sample size |
| Production dashboard page | Makes calibration, drift, replay, and pilot readiness visible |
| Obsidian-black design system | A calmer, more professional console than the previous navy theme |

### Changed

| Change | Why |
|---|---|
| Dashboard palette from navy to obsidian black | Requested professional visual direction; improved contrast and focus |
| Documentation expanded | Users need rationale, outputs, interpretation, benefits, and limits |
| README repaired and restructured | Earlier edits had corrupted punctuation; the new version is clean and complete |
| Launcher supports an external virtual environment | The 667 MB `.venv` was moved out of the project to fix the folder-size problem |
| Pipeline repickled under scikit-learn 1.9.1 and version pinned | Fixes the Streamlit Community Cloud Python 3.14 unpickle crash; the public app is verified |

### Removed

| Removal | Why |
|---|---|
| Dataset from version control | Keeps the repository small; the CSV is downloadable and ignored |
| `.venv` from the project folder | It was 667 MB and dominated the 725 MB footprint |
| Post-outcome fields from the model | They leak the target and are unavailable at booking time |
| Naive deduplication | It would change the business population and remove 46% of cancellations |

### Retained

- Exact duplicate booking profiles, with a group-aware split.
- Outliers, after investigation. The forest is robust, and extreme values can be
  legitimate.
- The 0.38 threshold, because it balances precision and recall better than 0.50.
- Calibrated probabilities on the Risk Prediction page via the validation-fitted
  isotonic calibrator, with the raw ranking score kept visible and a labelled
  fallback if the calibrator artifact is unavailable.

### Footprint outcome

The 667 MB `.venv` was moved outside the project. Tracked files total about
**20 MB** and the GitHub repository reported about **18.6 MB** before the final
commits, comfortably under the 50 MB constraint. The local folder still holds
the ignored 17.3 MB CSV and the Git object history.

---

## 6. Benefits

- **Operational focus:** the gains curve converts a ranking into a contact plan.
- **Transparent policy:** the cost table shows how the threshold should move with
  business costs.
- **Honest evidence:** grouped splitting, a one-time test set, bootstrap
  intervals, and a temporal holdout reduce the risk of inflated claims.
- **Explainability:** SHAP supports a conversation about drivers rather than a
  black-box verdict.
- **Reproducibility:** the saved pipeline contains feature engineering,
  imputation, scaling, encoding, and the classifier.
- **Small footprint:** the dataset and the 667 MB virtual environment are not
  versioned.
- **Production readiness evidence:** calibration, PSI drift, a health report
  with retraining triggers, and a randomized replay with power analysis show
  what to monitor before a live pilot.
- **Audience fit:** the notebook serves analysts and instructors; the dashboard
  serves operators and managers.

---

## 7. How each type of user should use the dashboard

### 7.1 Revenue manager

**Question:** where should retention effort go, and how much capacity do we need?

1. Open **Overview**. Read the cancellation rate, property mix, seasonality,
   lead-time exposure, and channel risk.
2. Open **Model Insights -> Targeting value**. Compare 10%, 20%, and 30% contact
   capacity. At 10% contact, the test set captures about 26.8% of cancellations
   (2.68x lift); at 20%, about 51.1%.
3. Read **Threshold policy**. If missed cancellations are much more expensive
   than false alarms, a lower threshold may be justified. If guest goodwill and
   contact cost dominate, a higher threshold may be better.
4. Combine the score with rate, inventory, and demand context. Do not change a
   pricing or overbooking policy on the score alone.

**Decision supported:** campaign size, segment priority, and threshold policy.

**Guardrail:** the gains table estimates capture, not retention. A campaign still
needs an offer, a channel, and a measurement plan.

### 7.2 Reservations or contact-centre agent

**Question:** which booking should I call first, and what should I say?

1. Open **Risk Prediction**.
2. Enter the booking details known at reservation time.
3. Read the risk estimate and band. High risk starts at the saved threshold of
   0.38.
4. Review the strongest SHAP factors. They explain the score, not the guest's
   character.
5. Use the suggested action as a conversation guide: confirm the stay, check
   flexibility, and offer a relevant option. Record the outcome.

**Decision supported:** call order and conversation framing.

**Guardrail:** do not deny service, apply a punitive price, or make a
deterministic claim about the guest. Verify the booking details first; data-entry
errors can dominate the score.

### 7.3 Hotel general manager

**Question:** what is my exposure this season, and where is it concentrated?

1. Open **Overview**. Review the portfolio rate and the property comparison.
2. Open **Model Insights -> Segment risk matrix**. Look for cells with high rates
   and enough bookings to be stable; low-count cells are masked automatically.
3. Check the **Time-shift** table. A lower 2017 score is the expected cost of
   changing booking behaviour.
4. Review staffing, overbooking policy, and the guest-impact plan before
   escalating.

**Decision supported:** staffing and overbooking review, segment monitoring, and
when to ask for a model refresh.

**Guardrail:** the model covers two Portuguese hotels from 2015-2017. Do not
transfer its coefficients or threshold to another market without validation.

### 7.4 Data scientist or analyst

**Question:** is the model stable enough for a controlled pilot?

1. Open the notebook. Reproduce the grouped 60/20/20 split and confirm that no
   booking profile crosses partitions.
2. Review validation versus untouched-test metrics, calibration, and the
   bootstrap intervals.
3. Inspect the cost-sensitive threshold table and the cumulative gains curve.
4. Check the 2015-2016 to 2017 temporal holdout, calibration layer, PSI drift
   report, and the SHAP dependence plots.
5. Open **Production** for calibration diagnostics, drift findings, retraining
   triggers, and randomized replay results.
6. Before a pilot, review the live-pilot protocol, endpoints, power analysis,
   and rollback rule in
   [`LIVE_PILOT_PROTOCOL.md`](LIVE_PILOT_PROTOCOL.md).

**Decision supported:** whether the evidence supports a controlled pilot, and
what to monitor once it starts.

**Guardrail:** Risk Prediction's calibrated probability relies on a calibrator
fitted to historical validation data; track Brier score, ECE, and reliability,
and treat the 2017 temporal gap as a trigger for recalibration review. A
random-split score is not a production guarantee.

### 7.5 Operations or MLOps analyst

**Question:** is the model still healthy, and when should we retrain or roll
back?

1. Run `python scripts/run_monitoring.py --fail-on-alert` on a scheduled cadence
   against recent resolved bookings (the current report status is **alert**:
   temporal ROC-AUC drop `0.0552`, recall drop `0.1509`).
2. Open **Production** to review calibration metrics, PSI drift, findings, and
   retraining triggers.
3. Recompare equal calendar windows before paging on the month PSI artifact;
   compare against recent resolved cohorts for genuine behaviour change.
4. Re-run `python scripts/run_experiment.py` if budgets or contact capacity
   change, and size any live pilot from the partner's own baseline rate.

**Decision supported:** monitoring cadence, recalibration/retraining, rollback,
and pilot sizing.

**Guardrail:** the monitoring report is based on one historical holdout, not
continuous telemetry. Alerting thresholds are heuristics that should be tuned
with the hotel's monitoring history.

### 7.6 Student or instructor

**Question:** how do I read this as a complete classification project?

1. Open the notebook and follow sections 01-21.
2. Use the requirement-to-evidence table in Section 21.
3. Read each interpretation against the actual output.
4. Trace one decision from EDA to preprocessing, model selection, threshold
   choice, and SHAP.
5. Rerun the notebook from the real CSV to verify reproducibility.

**Decision supported:** demonstrating an end-to-end, leakage-controlled
classification project with honest evaluation and a deployed interface.

**Guardrail:** do not report the test metrics as universal performance. The
temporal gap and the two-hotel sample are part of the result.

### 7.7 Executive or non-technical stakeholder

**Question:** what does the model add, and what should I not conclude?

1. Read the **Overview** headline metrics and the **Model Insights** target-value
   callout.
2. Treat the score as a prioritisation aid, not an automated decision.
3. Ask for the cost assumptions behind any threshold change.
4. Ask for the temporal result and the monitoring plan before a production
   commitment.

**Decision supported:** whether to fund a pilot, and what evidence to request.

**Guardrail:** a high test ROC-AUC does not guarantee future performance. The
temporal and calibration evidence matters.

---

## 8. Limitations and responsible use

- Historical data from 2015-2017 and two Portuguese hotels; external validity is
  limited.
- Observational associations, not causal effects.
- The Risk Prediction probability uses a validation-fitted isotonic calibrator
  trained on historical data; calibration needs monitoring and recalibration as
  booking behaviour drifts.
- No inventory, competitor pricing, weather, or contact-centre data.
- The threshold is a documented operating choice, not a universal optimum.
- Exact duplicate profiles are retained and grouped; repeated patterns can still
  influence the forest.
- The model does not include booking-pace or as-of-date snapshot features.
- The 2017 temporal holdout drops ROC-AUC by `0.0552` and recall by `0.1509`;
  weekly monitoring, recalibration, and a human in the loop are required.
- The randomized replay measures targeting efficiency on historical data, not
  causal retention uplift. A live randomized field pilot has not been executed
  and requires a hotel partner.

The score must not be used to deny service or penalise an individual guest. It is
a decision-support estimate for a human process.

---

## 9. Reproduce and run

### Notebook

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
# download hotel_bookings.csv to data/hotel_bookings.csv
python -m jupyter nbconvert --to notebook --execute --inplace ^
  --ExecutePreprocessor.timeout=5400 ^
  notebooks/hotel_cancellation_analysis.ipynb
```

On macOS/Linux, use `source .venv/bin/activate` and `\` line continuation.

### Production monitoring and experiment replication

```bash
# Requires data/hotel_bookings.csv
python scripts/run_monitoring.py --fail-on-alert
python scripts/run_experiment.py
```

The monitoring command writes `models/monitoring_report.json`,
`models/risk_calibrator.joblib`, and `assets/production_monitoring.png`. The
experiment command writes `reports/experiment_report.json` and
`assets/experiment_replay.png`. See
[`docs/PRODUCTION_MONITORING.md`](PRODUCTION_MONITORING.md) and
[`docs/LIVE_PILOT_PROTOCOL.md`](LIVE_PILOT_PROTOCOL.md).

### Dashboard

```bash
streamlit run app.py
```

Windows users can also run `run_app.bat`. The launcher checks the project
`.venv` first, then the external environment at
`%USERPROFILE%\.venvs\hotel-cancellation-risk-manager`.

### Public deployment

The dashboard needs only `app.py`, `src/`, `models/`, `reports/`, `assets/`,
and `.streamlit/`. It does **not** need the Kaggle CSV to run.

The verified public app is:
<https://hotel-cancellation-risk-manager-m7zhrkvpsgx9hsvdevkoes.streamlit.app/>

For a permanent public deployment, use Streamlit Community Cloud:

1. Push the repository to GitHub.
2. Sign in to <https://share.streamlit.io> with GitHub.
3. Create an app from the repository, branch `main`, entry point `app.py`.
4. Deploy. `requirements.txt` pins `scikit-learn==1.9.1` to match the saved
   pipeline pickled under that version; no dataset upload is required.

A temporary public tunnel can be used for a live demo, but it stays online only
while the local Streamlit server and tunnel process are running.

---

## 10. Project map

```text
Hotel-Cancellation-Risk-Manager/
|-- app.py                         # Streamlit dashboard (six pages)
|-- run_app.bat                    # Windows launcher
|-- notebooks/
|   `-- hotel_cancellation_analysis.ipynb
|-- src/
|   |-- __init__.py
|   |-- preprocessing.py           # shared feature engineering + pipeline
|   |-- monitoring.py              # calibration, PSI drift, health report
|   `-- experiment.py              # randomized replay + power analysis
|-- scripts/
|   |-- run_monitoring.py          # CLI for calibration + drift monitoring
|   `-- run_experiment.py          # CLI for randomized replay experiment
|-- models/                        # pipeline, metadata, monitoring, calibrator
|-- reports/                       # experiment replay report
|-- assets/                        # generated EDA, model, SHAP, production figures
|   `-- screenshots/               # real dashboard captures
|-- docs/
|   |-- PROJECT_GUIDE.md           # this guide
|   |-- PRODUCTION_MONITORING.md   # calibration, drift, retraining triggers
|   |-- LIVE_PILOT_PROTOCOL.md     # live experiment design, power, guardrails
|   `-- DEPLOYMENT.md              # permanent and temporary hosting steps
|-- data/                          # local dataset, ignored by Git
|-- .streamlit/config.toml         # obsidian theme
|-- .gitignore
|-- README.md
`-- requirements.txt
```

### Evidence checklist

- [x] Real dataset loaded and hashed.
- [x] Missingness, duplicates, invalid values, and outliers investigated.
- [x] Leakage fields excluded.
- [x] Group-aware train / validation / test split.
- [x] Baseline plus three classifier families.
- [x] Validation-only tuning and threshold selection.
- [x] One-time test evaluation.
- [x] Calibration and Brier score reported.
- [x] Cost-sensitive threshold analysis.
- [x] Cumulative gains and lift.
- [x] Bootstrap confidence intervals.
- [x] Segment x lead-time risk matrix (low-count cells masked).
- [x] Multicollinearity (VIF) and feature ablation checked.
- [x] Temporal holdout.
- [x] Global and local SHAP.
- [x] Validation-fitted probability calibration (raw vs Platt vs isotonic).
- [x] Feature/score PSI drift monitoring and health report with retraining triggers.
- [x] Offline randomized outreach replay with bootstrap intervals and power analysis.
- [ ] Live randomized field pilot (protocol ready; pending a hotel partner).
- [x] Saved pipeline and metadata with reload test.
- [x] Working six-page dashboard with role-based guidance.
- [x] Streamlit Cloud deployment verified live (scikit-learn 1.9.1 pin).
- [x] Repository footprint under 50 MB.

---

## 11. Quick answers

**Why not drop duplicates?**
Because they look like separate rooms in group bookings, not data-entry errors.
Dropping them would remove 46% of cancellations and change the population.

**Why is the threshold 0.38?**
It was selected on validation F1, not on the test set. It balances missed
cancellations and false alarms better than 0.50 for this use case. The cost table
shows how it should move under different business costs.

**Why is the test ROC-AUC lower than validation?**
A small gap is normal. The larger drop in the 2017 temporal check is the more
important signal: booking behaviour changes over time.

**Are the probabilities calibrated?**
Yes on the Risk Prediction page, where the raw forest score is mapped through
the validation-fitted isotonic calibrator (test ECE `0.0144` vs raw `0.0403`)
and the raw score is shown alongside. The calibrator is fit on historical
validation data and should be rechecked as behaviour drifts; the app falls back
to a clearly labelled raw score if the artifact is missing or invalid.

**Can I use this for another hotel?**
Not without validation. The model covers two Portuguese hotels from 2015-2017.
Retrain and recalibrate on the target property before making decisions.

**Why does the dashboard not need the CSV?**
The saved pipeline, metadata, and generated monitoring/experiment reports
contain everything needed to display the dashboard. The CSV is only needed to
reproduce training, monitoring, and the offline experiment.
