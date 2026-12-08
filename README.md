# Hotel Cancellation Risk Manager

A machine learning project that predicts hotel booking cancellations using the
**Hotel Booking Demand** dataset. It covers data quality assessment, cleaning,
exploratory data analysis, feature engineering, model comparison, hyperparameter
tuning, explainable AI, and an interactive Streamlit dashboard.

> **Repository:** <https://github.com/OmarHanii-bit/Hotel-Cancellation-Risk-Manager>

## Problem statement

Hotel cancellations create revenue uncertainty and operational disruption.
Using only information that is available when a booking is created, the project
estimates the probability that a reservation will be canceled. The dashboard is
intended for revenue, reservations, and commercial teams who need to prioritise
confirmations, deposits, and overbooking decisions.

## Dataset

- **Source:** [Hotel Booking Demand on Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)
- **Original research:** Antonio, Almeida & Nunes (2019), *Hotel booking demand
  datasets*, Data in Brief 22.
- **License:** CC BY 4.0.
- **Target:** `is_canceled` (0 = completed, 1 = canceled).

Download `hotel_bookings.csv` from Kaggle and place it in `data/`. The dataset is
not committed to Git. The notebook also supports uploading the file in Google
Colab.

### Leakage controls

`reservation_status` and `reservation_status_date` directly reveal the outcome and
are excluded. `assigned_room_type` (assigned at check-in), `booking_changes`, and
`days_in_waiting_list` (which accumulate after booking) are also excluded so the
model uses only booking-time information.

## Project structure

```text
Hotel-Cancellation-Risk-Manager/
├── app.py
├── notebooks/
│   └── hotel_cancellation_analysis.ipynb
├── src/
│   ├── __init__.py
│   └── preprocessing.py
├── models/                  # generated artifacts
├── assets/                  # generated charts and screenshots
├── .streamlit/
│   └── config.toml
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup

```bash
git clone https://github.com/OmarHanii-bit/Hotel-Cancellation-Risk-Manager.git
cd Hotel-Cancellation-Risk-Manager
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the notebook

1. Download the dataset from Kaggle and save it as `data/hotel_bookings.csv`.
2. Open `notebooks/hotel_cancellation_analysis.ipynb` in VS Code or Jupyter and
   run all cells. In Google Colab, the notebook clones the repository if needed
   and prompts for a file upload when the dataset is not present.
3. The final cells save the trained pipeline and metadata under `models/`.

## Run the dashboard

```bash
streamlit run app.py
```

The dashboard loads the fitted pipeline from
`models/hotel_cancellation_pipeline.joblib` and the supporting statistics from
`models/model_metadata.json`. If these artifacts are missing, the notebook must
be run first to regenerate them.

## Methodology

- Group-aware stratified 60/20/20 train/validation/test split.
- Shared scikit-learn pipeline for feature engineering, imputation, scaling, and
  one-hot encoding; fitted on training data only.
- Baseline plus three classifiers: logistic regression, random forest, and
  gradient boosting.
- Evaluation with accuracy, precision, recall, F1, ROC-AUC, confusion matrices,
  calibration checks, and error analysis.
- Random forest tuning with cross-validated randomized search.
- SHAP explanations for global and individual predictions.
- Temporal holdout check to assess performance under time shift.

## Limitations

- The data covers 2015–2017 and reflects two Portuguese hotels; results may not
  transfer directly to other markets.
- The model predicts association, not causation.
- Exact duplicate booking profiles are retained and grouped across splits
  because the anonymised data has no booking identifier.
- Random forest probability estimates are not formally calibrated; the dashboard
  labels them as model-estimated risk scores.
- No inventory, competitor pricing, weather, or customer-contact data is used.

## Future improvements

- Calibrate probabilities and monitor drift after deployment.
- Add as-of-date snapshot features and booking-pace signals.
- Validate on a current hotel portfolio and retrain on a rolling schedule.
- Add cost-sensitive thresholds for retention campaigns.

## Screenshots

Screenshots of the finished dashboard will be added after the application is
validated. No screenshots are invented or mocked.
