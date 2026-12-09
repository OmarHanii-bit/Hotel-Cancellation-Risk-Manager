# Hotel Cancellation Risk Manager

**Booking-time cancellation risk, explained.**

An end-to-end machine learning project on the real [Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)
dataset: leakage-controlled data preparation, exploratory analysis, three
classifier families, grouped cross-validation, threshold selection, TreeSHAP
explanations, a temporal robustness check, and a working Streamlit decision-support
dashboard.

> **Repository:** <https://github.com/OmarHanii-bit/Hotel-Cancellation-Risk-Manager>

---

## Results at a glance

The selected model is a **compact tuned Random Forest**. It is scored at a
validation-selected operating threshold of **0.38**, not the default 0.50.

| Metric | Validation | Untouched test |
|---|---:|---:|
| Accuracy | 0.8478 | 0.8366 |
| Precision | 0.7832 | 0.7690 |
| Recall | 0.8179 | 0.8027 |
| F1 | 0.8002 | 0.7855 |
| ROC-AUC | 0.9277 | 0.9238 |
| Brier score | 0.1059 | 0.1087 |

**Temporal holdout** (train 2015–2016, test 2017): ROC-AUC 0.8686,
F1 0.7056, recall 0.6518. The gap from the random test split
is the time-shift signal a production team should monitor.

### Model comparison (validation, default 0.50)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.8143 | 0.8107 | 0.6544 | 0.7242 | 0.8932 |
| Random Forest (default) | 0.8483 | 0.8348 | 0.7392 | 0.7841 | 0.9246 |
| Gradient Boosting | 0.8322 | 0.8145 | 0.7118 | 0.7597 | 0.9148 |

The baseline that always predicts “not canceled” reaches 0.6274 accuracy with
zero F1 and an ROC-AUC of 0.50 (chance level), which is why accuracy alone is not
used for model selection.

### What drives the risk

- **Lead time:** cancellation rises from **9.7%** for bookings made 0–7 days
  before arrival to **67.7%** for bookings made more than a year ahead.
- **Channel:** Groups cancel at **61.2%** and Online TA at **36.9%**, versus
  **15.5%** for Direct bookings.
- **Property:** City Hotel cancels at **41.9%**, Resort Hotel at **28.0%**.
- **Deposit policy:** “Non Refund” records a **99.4%** cancellation rate. This is
  an operational policy field, not a causal lever, and is treated cautiously.
- **ADR:** only a weak linear association with cancellation (**r = 0.04**); price
  matters in context, not as a simple linear driver.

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

The dashboard has three analytical pages:

- **Overview** — cancellation rate by property, season, lead-time band, and market
  segment, plus headline model metrics.
- **Risk Prediction** — a booking-time form that calls the saved pipeline, shows
  the estimated risk at the operating threshold, and explains the individual score
  with grouped SHAP contributions.
- **Model Insights** — validation comparison, untouched-test metrics, global SHAP
  importance, tuning summary, temporal check, and calibration notes.

The app loads only its own trusted artifacts. It never loads user-uploaded pickle
files, because `joblib.load` can execute arbitrary code.

---

## Dataset

- **Source:** [Hotel Booking Demand on Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)
- **Original research:** Antonio, Almeida & Nunes (2019), *Hotel booking demand
  datasets*, Data in Brief 22.
- **License:** CC BY 4.0.
- **Raw data:** 119,390 reservations × 32 columns from a city hotel and a resort
  hotel, 2015–2017.
- **Target:** `is_canceled` (0 = completed, 1 = canceled).

The CSV is **not committed**. Download `hotel_bookings.csv` from Kaggle and place
it at `data/hotel_bookings.csv`. The notebook also supports an environment-variable
override and a Colab upload dialog.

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

1. **Data quality assessment** — schema, missingness, exact duplicates, impossible
   stays, negative ADR, and outlier inspection.
2. **Cleaning** — documented row-level rules; missing `children` treated as zero;
   `country` missing values labelled `Unknown`.
3. **Feature engineering** — `total_guests`, `total_nights`, `is_family`,
   `has_agent`, and `has_company` are created inside the saved pipeline.
4. **Preprocessing** — median imputation and `RobustScaler` for numeric fields;
   constant imputation and one-hot encoding for categorical fields. Rare categories
   below 100 training rows are grouped, and unseen categories are handled safely.
5. **Split** — grouped stratified 60/20/20 train/validation/test split using
   `StratifiedGroupKFold`, seed 42. Final sizes: 71,136 / 23,712 / 23,715.
6. **Models** — DummyClassifier baseline, logistic regression, random forest, and
   gradient boosting, all inside the same pipeline.
7. **Tuning** — `RandomizedSearchCV` with 3-fold grouped cross-validation on the
   training partition only. The compact search grid caps the forest at 400 trees
   and 2,048 leaves per tree to keep the saved artifact deployable.
8. **Threshold** — a validation-only sweep from 0.30 to 0.70 selects the operating
   threshold that maximises F1.
9. **Final evaluation** — the untouched test set is scored once, followed by a
   2015–2016 → 2017 temporal holdout.
10. **Explainability** — TreeSHAP global importance, lead-time/price dependence, and
    local explanations for high- and low-risk bookings.

The complete narrative, code, figures, and outputs are in
[`notebooks/hotel_cancellation_analysis.ipynb`](notebooks/hotel_cancellation_analysis.ipynb).

---

## Project structure

```text
Hotel-Cancellation-Risk-Manager/
├── app.py                         # Streamlit dashboard
├── run_app.bat                    # Windows launcher for the dashboard
├── notebooks/
│   └── hotel_cancellation_analysis.ipynb
├── src/
│   ├── __init__.py
│   └── preprocessing.py           # shared feature engineering + pipeline
├── models/                        # generated pipeline and metadata
├── assets/                        # generated EDA, model, SHAP figures
│   └── screenshots/               # real dashboard captures
├── data/                          # local dataset, ignored by Git
├── .streamlit/config.toml         # dark theme
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Setup

Requires Python 3.10+ (developed on Python 3.13).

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

## Run the notebook

Open `notebooks/hotel_cancellation_analysis.ipynb` in VS Code or Jupyter, select
the `.venv` kernel, and run all cells. The notebook discovers the repository root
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

- `models/hotel_cancellation_pipeline.joblib` — complete fitted pipeline,
  LZMA-compressed.
- `models/model_metadata.json` — metrics, split provenance, feature importance,
  form options, and dashboard aggregates. No raw booking rows are embedded.

## Run the dashboard

Use the project virtual environment. The simplest Windows option is the launcher:

```bash
run_app.bat
```

Or start it directly without activating the environment:

```bash
# Windows
.\.venv\Scripts\python.exe -m streamlit run app.py

# macOS / Linux
.venv/bin/python -m streamlit run app.py
```

If you prefer an activated environment, run `streamlit run app.py` after
activation. Running `streamlit` from a different Python installation will show a
missing-dependency message rather than a traceback.

Open <http://localhost:8501>. The dashboard requires the two model artifacts above;
if they are missing, it shows setup instructions instead of inventing predictions.

---

## Reproducibility and artifacts

- Random seed: 42 for splitting, model fitting, tuning, and SHAP sampling.
- Full Python and package versions are printed in Section 02 of the notebook.
- SHA-256 of the dataset is computed and recorded in the metadata.
- Model selection and thresholding use only training/validation data; the test set
  is scored once in Section 16.
- The saved pipeline includes feature engineering, imputers, scaler, encoder, and
  classifier, so inference matches training exactly.

---

## Limitations

- The data covers 2015–2017 and two Portuguese hotels. External validity is
  limited; validate on a current portfolio before operational use.
- The model learns associations, not causal effects. SHAP explanations describe
  model behaviour and can share credit among correlated features.
- Random-forest scores are uncalibrated. They rank risk well, but the dashboard
  labels them as estimates and reports Brier score; the notebook adds the
  validation reliability curve.
- The operating threshold is a documented business choice, not a universal
  optimum. It should be revisited against the real cost of a missed cancellation
  versus an unnecessary intervention.
- No inventory, competitor pricing, weather, contact-centre, or booking-pace data
  is used.
- Exact duplicate profiles are retained and grouped. This preserves the observed
  group-booking structure but means the effective sample size is smaller than the
  row count suggests.

## Future improvements

1. Calibrate probabilities (isotonic or Platt) and monitor calibration drift.
2. Validate on a current hotel portfolio and retrain on a rolling schedule.
3. Add as-of-date booking-pace, inventory, and competitor-price features.
4. Optimise the threshold against an explicit cost matrix for retention campaigns.
5. Add a human-in-the-loop workflow and measure retention uplift from confirmation
   campaigns.

---

## Acknowledgements

Dataset: Antonio, Almeida & Nunes (2019), distributed by Kaggle under CC BY 4.0.
Built with pandas, scikit-learn, SHAP, Altair, and Streamlit.
