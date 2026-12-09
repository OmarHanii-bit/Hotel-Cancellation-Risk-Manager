"""Shared feature engineering and preprocessing for training and inference.

The notebook and the Streamlit application both use this module, so the exact
same transformations are applied during model training and prediction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

TARGET = "is_canceled"

# Columns that are recorded after the booking is made or that reveal the outcome.
LEAKAGE_COLUMNS = [
    "reservation_status",
    "reservation_status_date",
    "assigned_room_type",   # room assigned at check-in
    "booking_changes",      # accumulates after the booking is created
    "days_in_waiting_list", # accumulates after the booking is created
]

# Raw fields required from the user / dataset before feature engineering.
RAW_REQUIRED_COLUMNS = [
    "hotel",
    "lead_time",
    "arrival_date_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "reserved_room_type",
    "deposit_type",
    "agent",
    "company",
    "customer_type",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
]

MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

CATEGORICAL_FEATURES = [
    "hotel",
    "arrival_date_month",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "customer_type",
]

NUMERIC_FEATURES = [
    "lead_time",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
    "total_guests",
    "total_nights",
]

BINARY_FEATURES = [
    "is_repeated_guest",
    "is_family",
    "has_agent",
    "has_company",
]

MODEL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

FEATURE_LABELS = {
    "lead_time": "Lead time (days)",
    "stays_in_weekend_nights": "Weekend nights",
    "stays_in_week_nights": "Week nights",
    "adults": "Adults",
    "children": "Children",
    "babies": "Babies",
    "previous_cancellations": "Previous cancellations",
    "previous_bookings_not_canceled": "Previous completed bookings",
    "adr": "Average daily rate (ADR)",
    "required_car_parking_spaces": "Car parking spaces",
    "total_of_special_requests": "Special requests",
    "total_guests": "Total guests",
    "total_nights": "Total nights",
    "is_repeated_guest": "Repeated guest",
    "is_family": "Family booking",
    "has_agent": "Booked through an agent",
    "has_company": "Company booking",
    "hotel": "Hotel type",
    "arrival_date_month": "Arrival month",
    "meal": "Meal plan",
    "country": "Country",
    "market_segment": "Market segment",
    "distribution_channel": "Distribution channel",
    "reserved_room_type": "Reserved room type",
    "deposit_type": "Deposit type",
    "customer_type": "Customer type",
}


def _as_dataframe(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
    """Return a DataFrame and check that all required raw fields exist."""
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X)
    missing = [column for column in RAW_REQUIRED_COLUMNS if column not in X.columns]
    if missing:
        raise ValueError(f"Missing required booking fields: {', '.join(missing)}")
    return X.copy()


class BookingFeatureEngineer(BaseEstimator, TransformerMixin):
    """Create booking-time features and select the model input columns.

    Deliberately excludes post-booking and outcome fields (see LEAKAGE_COLUMNS).
    This transformer is part of the saved scikit-learn pipeline, which keeps
    training and inference behaviour identical.
    """

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "BookingFeatureEngineer":
        _as_dataframe(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = _as_dataframe(X)

        for column in [
            "lead_time", "stays_in_weekend_nights", "stays_in_week_nights",
            "adults", "children", "babies", "previous_cancellations",
            "previous_bookings_not_canceled", "adr",
            "required_car_parking_spaces", "total_of_special_requests",
            "is_repeated_guest",
        ]:
            df[column] = pd.to_numeric(df[column], errors="coerce")

        # Children are genuinely absent when the value is missing in this dataset.
        df["children"] = df["children"].fillna(0)
        for column in ["adults", "babies"]:
            df[column] = df[column].fillna(0)

        df["country"] = df["country"].fillna("Unknown").astype(str)
        for column in ["hotel", "arrival_date_month", "meal", "market_segment",
                       "distribution_channel", "reserved_room_type",
                       "deposit_type", "customer_type"]:
            df[column] = df[column].astype("object")

        df["total_guests"] = df["adults"] + df["children"] + df["babies"]
        df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
        df["is_family"] = ((df["children"] + df["babies"]) > 0).astype(int)
        df["has_agent"] = df["agent"].notna().astype(int)
        df["has_company"] = df["company"].notna().astype(int)

        return df[MODEL_FEATURES].copy()


def build_preprocessor() -> ColumnTransformer:
    """Build the fitted preprocessing block used by every candidate model."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=100,
                    sparse_output=False,
                    dtype=np.float64,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES + BINARY_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_model_pipeline(estimator) -> Pipeline:
    """Combine feature engineering, preprocessing, and a classifier."""
    return Pipeline(
        steps=[
            ("features", BookingFeatureEngineer()),
            ("preprocess", build_preprocessor()),
            ("model", estimator),
        ]
    )


def clean_bookings(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply documented data-cleaning rules and return a before/after report.

    Exact duplicate rows are intentionally retained: there is no booking ID, and
    the duplicates look like separate rooms in group reservations. The modelling
    split is group-aware instead (see the notebook).
    """
    report = {
        "rows_original": int(len(df)),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_before": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
    }
    cleaned = df.copy()

    guests = (
        pd.to_numeric(cleaned["adults"], errors="coerce").fillna(0)
        + pd.to_numeric(cleaned["children"], errors="coerce").fillna(0)
        + pd.to_numeric(cleaned["babies"], errors="coerce").fillna(0)
    )
    nights = (
        pd.to_numeric(cleaned["stays_in_weekend_nights"], errors="coerce").fillna(0)
        + pd.to_numeric(cleaned["stays_in_week_nights"], errors="coerce").fillna(0)
    )
    invalid_guests = guests <= 0
    invalid_nights = nights <= 0
    invalid_adr = (pd.to_numeric(cleaned["adr"], errors="coerce") < 0) | (
        pd.to_numeric(cleaned["adr"], errors="coerce") > 1000
    )

    report["removed_zero_guests"] = int(invalid_guests.sum())
    report["removed_zero_nights"] = int(invalid_nights.sum())
    report["removed_invalid_adr"] = int(invalid_adr.sum())
    keep = ~(invalid_guests | invalid_nights | invalid_adr)
    cleaned = cleaned.loc[keep].copy()

    cleaned["children"] = cleaned["children"].fillna(0).astype(int)
    cleaned["country"] = cleaned["country"].fillna("Unknown")
    cleaned = cleaned.reset_index(drop=True)

    report["rows_clean"] = int(len(cleaned))
    report["rows_removed_total"] = int(report["rows_original"] - report["rows_clean"])
    report["missing_after"] = {
        k: int(v) for k, v in cleaned.isna().sum().items() if v > 0
    }
    return cleaned, report


def make_group_key(df: pd.DataFrame) -> pd.Series:
    """Identify identical booking profiles for group-aware splitting.

    Rows that share every model-relevant raw characteristic are kept in the same
    train/validation/test partition to avoid optimistic leakage from exact
    duplicates (for example, several rooms in one group reservation).
    """
    columns = [column for column in RAW_REQUIRED_COLUMNS if column in df.columns]
    return df[columns].fillna("NA").astype(str).agg("||".join, axis=1)


def encoded_feature_source(name: str) -> str:
    """Map an encoded column back to its original model feature.

    Examples: ``deposit_type_Non Refund`` -> ``deposit_type``;
    ``lead_time`` -> ``lead_time``.
    """
    for feature in sorted(CATEGORICAL_FEATURES, key=len, reverse=True):
        prefix = f"{feature}_"
        if name.startswith(prefix):
            return feature
    return name


def display_feature_name(name: str) -> str:
    """Human-friendly label for an encoded feature name."""
    base = encoded_feature_source(name)
    label = FEATURE_LABELS.get(base, base.replace("_", " ").title())
    if base != name and name.startswith(f"{base}_"):
        value = name[len(base) + 1:]
        if value == "infrequent_sklearn":
            value = "Other / rare"
        return f"{label}: {value}"
    return label


def aggregate_contributions(feature_names, values) -> list[tuple[str, float]]:
    """Sum encoded (one-hot) contributions back to the original feature.

    Returns pairs sorted by absolute contribution, largest first.
    """
    totals: dict[str, float] = {}
    for name, value in zip(feature_names, values):
        source = encoded_feature_source(name)
        totals[source] = totals.get(source, 0.0) + float(value)
    return sorted(totals.items(), key=lambda item: abs(item[1]), reverse=True)
