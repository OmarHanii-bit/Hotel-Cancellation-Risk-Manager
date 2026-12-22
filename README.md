# Hotel Cancellation Risk Manager

**Booking-time cancellation risk, explained.**

An end-to-end machine learning classification project on the real
[Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)
dataset: leakage-controlled preparation, exploratory analysis, three classifier
families, grouped cross-validation, cost-sensitive threshold analysis,
TreeSHAP explanations, a temporal robustness check, validation-fitted probability
calibration, PSI drift monitoring, an offline randomized outreach replay with
power analysis, and a working Streamlit decision-support dashboard.

> **Repository:** <https://github.com/OmarHanii-bit/Hotel-Cancellation-Risk-Manager>
>
> **Live dashboard:** <https://hotel-cancellation-risk-manager-m7zhrkvpsgx9hsvdevkoes.streamlit.app/>
>
> **Full project guide:** [`docs/PROJECT_GUIDE.md`](docs/PROJECT_GUIDE.md)
>
> **Production monitoring guide:** [`docs/PRODUCTION_MONITORING.md`](docs/PRODUCTION_MONITORING.md)
>
> **Live pilot protocol:** [`docs/LIVE_PILOT_PROTOCOL.md`](docs/LIVE_PILOT_PROTOCOL.md)
>
> **Deployment guide:** [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md)

---

## Results at a glance

The selected model is a compact tuned **Random Forest**. It is scored at a
validation-selected operating threshold of **0.38**, not the default 0.50.

| Metric | Validation | Untouched test |
|---|---:|---:|
| Accuracy | 0.8478 | 0.8366 |
| Precision | 0.7832 | 0.7690 |
| Recall | 0.8179 | 0.8027 |
| F1 | 0.8002 | 0.7855 |
| ROC-AUC | 0.9277 | 0.9238 |
| Brier score | 0.1059 | 0.1087 |

**Temporal holdout** (train 2015-2016, test 2017): ROC-AUC **0.8686**,
F1 **0.7056**, recall **0.6518**. The gap from the random test split is the
time-shift signal a production team should monitor.

### Production checks (real artifacts)

| Check | Result |
|---|---|
| Calibrator selection (validation 5-fold CV Brier) | **Isotonic** selected (`0.10264` vs Platt `0.10288`, raw `0.10585`) |
| Test calibration (isotonic) | Brier **0.10649**, log loss **0.32611**, ECE **0.01438** (raw ECE `0.04033`); ROC-AUC `0.92384` |
| Calibrated probability at saved raw threshold 0.38 | Platt `0.3918`, isotonic `0.3965` |
| PSI drift (training reference vs 2017, 20 features) | **1 alert, 0 watch, 19 stable**; `arrival_date_month` PSI `3.419` is a calendar-coverage artifact (2017 has Jan-Aug only); next highest ADR `0.0866` |
| Score drift (validation vs 2017) | PSI **0.0108 stable**; mean score `0.3699` → `0.3736`; alert share `38.9%` → `41.1%` |
| Temporal performance gap (2017 vs random test) | ROC-AUC **-0.0552**, recall **-0.1509**, F1 **-0.0799**, Brier **+0.0391** |
| Overall monitoring status | **alert** (temporal performance review triggered) |
| Randomized replay @20% budget (4,743 contacts) | Model captures **51.1%** of 8,836 cancellations (bootstrap 95% CI `50.3%-51.8%`) vs random **20.0%** (95% replay interval `19.3%-20.7%`), **+31.1 pp**, p `0.0002` |
| Live pilot power (baseline 37.26%, alpha 0.05, power 0.80) | 3 pp reduction needs **4,055 bookings/arm** (8,110 total); 5 pp needs **1,454/arm**; 4,743/arm gives **85.8%** power for 3 pp |
| Live experimental validation | **Protocol and power analysis ready; not executed** — requires a hotel partner and live guest traffic |

### Model comparison (validation, default 0.50)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8143 | 0.8107 | 0.6544 | 0.7242 | 0.8932 |
| Random Forest (default) | 0.8483 | 0.8348 | 0.7392 | 0.7841 | 0.9246 |
| Gradient Boosting | 0.8322 | 0.8145 | 0.7118 | 0.7597 | 0.9148 |

The baseline that always predicts "not canceled" reaches 0.6274 accuracy with
zero F1 and an ROC-AUC of 0.50, which is why accuracy alone is not used for model
selection.

### What drives the risk

- **Lead time:** cancellation rises from **9.7%** for bookings made 0-7 days
  before arrival to **67.7%** for bookings made more than a year ahead.
- **Channel:** Groups cancel at **61.2%** and Online TA at **36.9%**, versus
  **15.5%** for Direct bookings.
- **Property:** City Hotel cancels at **41.9%**, Resort Hotel at **28.0%**.
- **Deposit policy:** "Non Refund" records a **99.4%** cancellation rate. This is
  an operational policy field, not a causal lever, and is treated cautiously.
- **ADR:** only a weak linear association with cancellation (**r = 0.04**); price
  matters in context, not as a simple linear driver.

---

## What is new in the classification edition

The original project already covered cleaning, EDA, three classifiers, tuning,
SHAP, and deployment. This edition adds evidence that a classification brief
usually expects:

- **Cost-sensitive threshold analysis.** The saved F1 threshold is compared with
  cost-optimal thresholds for 1:1 through 10:1 missed-cancellation costs. This
  makes the false-negative / false-positive trade-off explicit.
- **Cumulative gains and lift.** Ranking test bookings by risk captures **26.8%**
  of cancellations by contacting the top **10%** (2.68x lift) and **51.1%** by
  contacting the top **20%**.
- **Bootstrap confidence intervals.** The test metrics are reported with 95%
  intervals from 500 resamples: ROC-AUC **0.9205-0.9271**, F1
  **0.7789-0.7923**.
- **Segment x lead-time risk matrix.** Shows where cancellations concentrate
  across the six market segments with at least 50 test bookings and six lead-time
  bands. Cells with fewer than 10 bookings are masked so a handful of bookings
  cannot appear as a stable 100% rate.
- **Feature-value checks.** A VIF table documents the structural collinearity
  created by the engineered sums, and a validation ablation compares logistic
  regression with and without the engineered features (ROC-AUC 0.8932 vs 0.8931).
- **Role-based User Guide page.** Workflows for revenue managers, reservations
  agents, general managers, data scientists, operations/MLOps analysts,
  students, and executives.
- **Probability calibration layer.** Platt and isotonic calibrators are fit on
  validation data, selected by out-of-fold validation Brier, and scored once on
  the test set: isotonic cuts ECE from `0.0403` to `0.0144`. The saved isotonic
  calibrator is applied in **Risk Prediction** alongside the raw ranking score,
  with a safe fallback to a clearly labelled raw score if the artifact is
  missing or invalid.
- **Drift monitoring and health report.** `src/monitoring.py` computes PSI for
  20 features, score drift, and temporal deltas, writes
  `models/monitoring_report.json`, and records retraining triggers. The
  generated status is **alert** because 2017 ROC-AUC falls `0.0552` below the
  random-test estimate; the month PSI alert is documented as a calendar-coverage
  artifact.
- **Randomized replay, power analysis, and live-pilot protocol.** An offline
  replay compares model-ranked outreach with random contact on the untouched
  test set; protocol details are in
  [`docs/LIVE_PILOT_PROTOCOL.md`](docs/LIVE_PILOT_PROTOCOL.md).
- **Production dashboard page.** Surfaces calibration, drift health, replay
  results, findings, retraining triggers, and power analysis.
- **Obsidian-black dashboard.** A calmer, more professional console with gold
  accents, replacing the previous navy palette.
- **Streamlit Cloud artifact fix.** The saved pipeline is repickled with
  scikit-learn 1.9.1 and pinned in `requirements.txt`, fixing the Python 3.14
  Community Cloud unpickle crash; the live app is verified.
- **Footprint repair.** The 667 MB local virtual environment was moved outside
  the project; tracked files total about 20 MB and the GitHub repository
  reported about 18.6 MB before the final commits, well under the 50 MB limit.

The full rationale, outputs, interpretation, change log, benefits, and limits are
in [`docs/PROJECT_GUIDE.md`](docs/PROJECT_GUIDE.md).

---

## Dashboard

Screenshots below are captured from the running application with the saved model.
No mock-ups or invented outputs are used.

### Overview

![Cancellation overview](assets/screenshots/dashboard_overview.png)

### Risk prediction with local SHAP explanation

![Risk prediction](assets/screenshots/risk_prediction.png)

### Model evidence

![Model insights](assets/screenshots/model_insights.png)

### Threshold policy and masked segment risk matrix

![Threshold policy and segment risk matrix](assets/screenshots/model_insights_targeting.png)

### Production readiness and randomized replay

![Production readiness](assets/screenshots/production_readiness.png)

![Randomized replay](assets/screenshots/production_replay.png)

### Role-based user guide

![User guide](assets/screenshots/user_guide.png)

### Problem, method, and change log

![About page](assets/screenshots/about.png)

The dashboard has six pages:

- **Overview:** cancellation rate by property, season, lead-time band, market
  segment, and headline model metrics.
- **Risk Prediction:** a booking-time form that validates inputs, calls the
  saved pipeline, maps the raw ranking score through the validation-fitted
  isotonic calibrator, shows the calibrated probability and raw score at the
  saved operating threshold, and explains the individual score with grouped SHAP
  contributions.
- **Model Insights:** validation comparison, untouched-test metrics, targeting
  value, threshold policy, segment risk matrix, bootstrap intervals, global SHAP
  importance, tuning summary, temporal check, and calibration notes.
- **Production:** monitoring status, calibration reliability and metrics, PSI
  drift, score drift, temporal findings, retraining triggers, randomized replay
  results, power analysis, and live-pilot status.
- **User Guide:** role-based workflows and guidance on reading the score.
- **About:** method, leakage controls, project facts, change log, benefits, and
  limitations.

The app loads only its own trusted artifacts. It never loads user-uploaded pickle
files, because `joblib.load` can execute arbitrary code.

### Run the dashboard locally

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Windows users can also run `run_app.bat`. The launcher checks the project
`.venv` first, then the external environment at
`%USERPROFILE%\.venvs\hotel-cancellation-risk-manager`.

The notebook and dashboard do **not** need `data/hotel_bookings.csv`; the
committed model and metadata are sufficient for inference. The production
monitoring and randomized replay scripts do require the CSV:

```bash
python scripts/run_monitoring.py --fail-on-alert
python scripts/run_experiment.py
```

These regenerate `models/monitoring_report.json`,
`models/risk_calibrator.joblib`, `assets/production_monitoring.png`,
`reports/experiment_report.json`, and `assets/experiment_replay.png`. See
[`docs/PRODUCTION_MONITORING.md`](docs/PRODUCTION_MONITORING.md).

---

### Public deployment

The verified public link is:

<https://hotel-cancellation-risk-manager-m7zhrkvpsgx9hsvdevkoes.streamlit.app/>

For a permanent public link, deploy on
[Streamlit Community Cloud](https://share.streamlit.io):

1. Push this repository to GitHub.
2. Sign in with GitHub and create an app from the repository.
3. Use branch `main`, entry point `app.py`, Python 3.14 runtime.
4. Deploy. `requirements.txt` pins `scikit-learn==1.9.1` to match the saved
   artifact; the model and metadata are enough, with no dataset upload or
   secrets required.

A temporary public tunnel can also be used for a live demo, but it stays online
only while the local server and tunnel process are running. See
[`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md).

---

## Dataset

- **Source:** [Hotel Booking Demand on Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)
- **Original research:** Antonio, Almeida & Nunes (2019), *Hotel booking demand
  datasets*, Data in Brief 22.
- **License:** CC BY 4.0.
- **Raw data:** 119,390 reservations x 32 columns from a city hotel and a resort
  hotel, 2015-2017.
- **Target:** `is_canceled` (0 = completed, 1 = canceled).
- **SHA-256:** `7c2ae42a7353905ea136e5c2287f17c92c5435826598bfbb8491c6f0c7b1fc06`

The dataset is a public secondary source released by the original researchers;
this project did not collect new hotel reservations.

The CSV is **not committed**. Download `hotel_bookings.csv` from Kaggle and place
it at `data/hotel_bookings.csv`. The notebook also supports an environment
variable override and a Colab upload dialog.

### Cleaning and duplicate policy

The raw file contains 31,994 exact duplicate rows. Dropping them would remove 46%
of all cancellations and lower the target rate from 37.0% to 27.5%, because the
duplicates look like separate rooms in group reservations rather than data-entry
errors. They are therefore **retained**, and the modelling split is **group-aware**
so identical booking profiles cannot appear in both training and test data.

Cleaning removes 827 rows with zero guests, zero nights, or an ADR below 0 or above
1,000. The final analysis set contains **118,563 bookings** with a **37.26%**
cancellation rate.

### Leakage controls

The model predicts from information available when the booking is created. The
following fields are excluded:

| Field | Why it is excluded |
|---|---|
| `reservation_status` | Directly reveals the outcome |
| `reservation_status_date` | Timestamp of the outcome |
| `assigned_room_type` | Assigned at or near check-in |
| `booking_changes` | Accumulates after the booking is created |
| `days_in_waiting_list` | Accumulates after the booking is created |
| `arrival_date_year` | Temporal extrapolation risk |
| `arrival_date_week_number`, `arrival_date_day_of_month` | Redundant date detail |
| `agent`, `company` | High-cardinality IDs; presence is captured by `has_agent` / `has_company` |

---

## Methodology

1. **Data quality assessment:** schema, missingness, exact duplicates, impossible
   stays, negative ADR, and outlier inspection.
2. **Cleaning:** documented row-level rules; missing `children` treated as zero;
   `country` missing values labelled `Unknown`.
3. **Feature engineering:** `total_guests`, `total_nights`, `is_family`,
   `has_agent`, and `has_company` are created inside the saved pipeline. The
   notebook documents their structural VIF and runs a validation ablation with
   and without them.
4. **Preprocessing:** median imputation and `RobustScaler` for numeric fields;
   constant imputation and one-hot encoding for categorical fields. Rare
   categories below 100 training rows are grouped, and unseen categories are
   handled safely.
5. **Split:** grouped stratified 60/20/20 train/validation/test split using
   `StratifiedGroupKFold`, seed 42. Final sizes: 71,136 / 23,712 / 23,715.
6. **Models:** DummyClassifier baseline, logistic regression, random forest, and
   gradient boosting, all inside the same pipeline.
7. **Tuning:** `RandomizedSearchCV` with 3-fold grouped cross-validation on the
   training partition only. The compact search grid caps the forest at 400 trees
   and 2,048 leaves per tree to keep the saved artifact deployable.
8. **Threshold:** a validation-only sweep from 0.30 to 0.70 selects the operating
   threshold that maximises F1. A separate cost-sensitive analysis shows how the
   threshold moves under different error costs.
9. **Final evaluation:** the locked test partition is scored once for final
   model metrics, followed by a 2015-2016 to 2017 temporal holdout, bootstrap
   intervals, and a masked segment matrix (segments with at least 50 test
   bookings; cells with fewer than 10 bookings hidden). Calibration comparison
   and replay reports later score the same locked test partition descriptively;
   none of those reports feed back into feature, model, calibration-method, or
   threshold selection.
10. **Explainability:** TreeSHAP global importance, lead-time/price dependence,
    and local explanations for high- and low-risk bookings.
11. **Operational value:** cumulative gains and lift show how much cancellation
    risk a limited contact team can capture.
12. **Production calibration and monitoring:** fit Platt and isotonic calibrators
    on validation data, select by out-of-fold Brier, score once on test, compute
    PSI for 20 features against the 2017 holdout, compare score drift and
    temporal performance, and write a health report with retraining triggers.
13. **Randomized replay and pilot design:** replay model-ranked versus random
    contact over 5,000 allocations at fixed budgets, bootstrap the primary
    capture rate, compute live-pilot sample sizes for 1/2/3/5 pp reductions, and
    publish a guardrailed live-pilot protocol.

The complete narrative, code, figures, and outputs are in
[`notebooks/hotel_cancellation_analysis.ipynb`](notebooks/hotel_cancellation_analysis.ipynb).
The production calibration, drift, and replay scripts are documented in
[`docs/PRODUCTION_MONITORING.md`](docs/PRODUCTION_MONITORING.md) and
[`docs/LIVE_PILOT_PROTOCOL.md`](docs/LIVE_PILOT_PROTOCOL.md).

---

## Project structure

```text
Hotel-Cancellation-Risk-Manager/
|-- app.py                         # Streamlit dashboard (6 pages)
|-- run_app.bat                    # Windows launcher
|-- notebooks/
|   `-- hotel_cancellation_analysis.ipynb
|-- src/
|   |-- __init__.py
|   |-- inference.py              # booking validation, calibrated scoring, fallback
|   |-- preprocessing.py           # shared feature engineering + pipeline
|   |-- monitoring.py              # calibration, PSI drift, health report
|   `-- experiment.py              # randomized replay + power analysis
|-- scripts/
|   |-- run_monitoring.py          # CLI for calibration + drift monitoring
|   `-- run_experiment.py          # CLI for randomized replay experiment
|-- models/
|   |-- hotel_cancellation_pipeline.joblib
|   |-- model_metadata.json
|   |-- monitoring_report.json
|   `-- risk_calibrator.joblib
|-- reports/
|   `-- experiment_report.json
|-- assets/                        # generated EDA, model, SHAP, monitoring figures
|   `-- screenshots/               # real dashboard captures
|-- docs/
|   |-- PROJECT_GUIDE.md           # detailed rationale and user guide
|   |-- PRODUCTION_MONITORING.md   # calibration, drift, retraining triggers
|   |-- LIVE_PILOT_PROTOCOL.md     # live experiment design, endpoints, power
|   `-- DEPLOYMENT.md              # permanent and temporary hosting steps
|-- data/                          # local dataset, ignored by Git
|-- tests/
|   `-- test_inference.py          # 18 validation + calibration unit tests
|-- .streamlit/config.toml         # obsidian theme
|-- .gitignore
|-- README.md
`-- requirements.txt
```

---

## Setup

Requires Python 3.11+ (scikit-learn 1.9.1 requires it; developed on Python 3.13,
public Streamlit Cloud runs Python 3.14). `requirements.txt` pins
`scikit-learn==1.9.1` to match the pickle version of
`models/hotel_cancellation_pipeline.joblib`; if you upgrade scikit-learn, reload
and re-save the pipeline and re-verify predictions.

```bash
git clone https://github.com/OmarHanii-bit/Hotel-Cancellation-Risk-Manager.git
cd Hotel-Cancellation-Risk-Manager
python -m venv .venv

# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Windows Command Prompt
.venv\Scripts\activate.bat
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

Download `hotel_bookings.csv` from Kaggle and save it as
`data/hotel_bookings.csv`. The dataset is deliberately not versioned.

### Repository footprint

The dataset (17.3 MB), `.venv`, and caches are excluded from Git. Tracked
files total about 23 MB, well under the 50 MB constraint. Keep the virtual
environment outside the project (the external environment at
`%USERPROFILE%\.venvs\hotel-cancellation-risk-manager` is used by
`run_app.bat` and the `hotel-venv` Jupyter kernel). The full Git history,
including earlier model versions, is kept outside the working folder via the
`.git` pointer file so the local project folder stays about 40 MB.

---

## Run the notebook

Open `notebooks/hotel_cancellation_analysis.ipynb` in VS Code or Jupyter, select
the `hotel-venv` kernel (external project environment), and run all cells. The notebook discovers the repository root
from the working directory, so no machine-specific path is required.

From a terminal:

```bash
python -m jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=5400 \
  notebooks/hotel_cancellation_analysis.ipynb
```

In **Google Colab**, open the notebook and run all cells. The first code cell
installs SHAP when the Colab runtime does not provide it. If the repository files
are not present, the notebook clones this repository; if the CSV is still missing,
it opens the standard Colab upload dialog.

The final notebook cells write:

- `models/hotel_cancellation_pipeline.joblib`: complete fitted pipeline,
  LZMA-compressed.
- `models/model_metadata.json`: metrics, split provenance, feature importance,
  form options, dashboard aggregates, cost sensitivity, targeting value, and
  confidence intervals. No raw booking rows are embedded.

---

## Run the tests

```bash
python -m unittest discover -s tests -v
```

The 18 tests in `tests/test_inference.py` exercise the shared scoring helper
used by the dashboard: required-field, range, and numeric-type validation
(including zero guests/nights), mapping of unknown categories to the encoder's
infrequent bucket, isotonic and Platt calibrated scoring, raw-score risk bands,
and safe fallback when the calibrator artifact is missing or broken.

---

## Role-based use

| User | Start here | Decision supported |
|---|---|---|
| Revenue manager | Overview -> Model Insights | Campaign size, segment priority, threshold policy |
| Reservations agent | Risk Prediction | Call order and conversation framing |
| Hotel general manager | Overview -> Model Insights | Staffing, overbooking review, escalation |
| Data scientist | Notebook 10-21 -> Model Insights -> Production | Pilot readiness, calibration, drift, recalibration |
| Operations / MLOps analyst | Production -> weekly monitoring job | Model health, retraining/rollback, live pilot power |
| Student or instructor | Notebook 01-21 | End-to-end classification demonstration |
| Executive | Overview -> Model Insights -> Production | Whether to fund a pilot and what evidence to request |

The dashboard's **User Guide** page expands each workflow. The full version is in
[`docs/PROJECT_GUIDE.md`](docs/PROJECT_GUIDE.md).

---

## Benefits and limitations

**Benefits**

- Operational prioritisation: the gains curve and randomized replay turn a ranking
  into a contact plan.
- Transparent trade-offs: the cost table makes the threshold policy explicit.
- Honest evidence: grouped splitting, one-time test evaluation, bootstrap
  intervals, and a temporal holdout.
- Explainability: SHAP supports a human conversation about the drivers.
- Operational readiness: validation-fitted calibration, PSI drift monitoring
  with retraining triggers, and a live-pilot protocol with power analysis.
- Reproducibility: one saved pipeline contains every preprocessing step.
- Small footprint: the dataset and the virtual environment are not versioned.

**Limitations**

- Historical, two-hotel sample (2015-2017); external validity is limited.
- Observational associations, not causal effects.
- Risk Prediction shows the validation-fitted isotonic calibrated probability
  alongside the raw ranking score; calibration was fitted on historical
  validation data and requires recalibration review as booking behaviour drifts.
  The saved raw-score threshold of `0.38` still drives the risk band and review
  flag (equivalent isotonic probability `0.3965`).
- No inventory, competitor pricing, weather, or contact-centre data.
- The threshold is a documented operating choice, not a universal optimum.
- Exact duplicate profiles are retained and grouped; repeated patterns can still
  influence the forest.
- The 2017 holdout lowers ROC-AUC by `0.0552` and recall by `0.1509`; weekly
  monitoring, recalibration, and a human in the loop are required.
- The randomized replay measures targeting efficiency only; live experimental
  validation requires a hotel partner and has not been executed.

The score must not be used to deny service or penalise an individual guest. It is
a decision-support estimate for a human process.

---

## Credits

- Dataset: Antonio, Almeida and Nunes (2019), CC BY 4.0.
- Built with Python, pandas, scikit-learn, SHAP, matplotlib, seaborn, Altair, and
  Streamlit.
- Repository maintained by Omar Hanii.
