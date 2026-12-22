"""Shared feature engineering and preprocessing for training and inference."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

TARGET = "is_canceled"

# Post-booking or outcome-revealing fields excluded to prevent leakage.
LEAKAGE_COLUMNS = [
    "reservation_status", "reservation_status_date", "assigned_room_type",
    "booking_changes", "days_in_waiting_list",
]

RAW_REQUIRED_COLUMNS = [
    "hotel", "lead_time", "arrival_date_month", "stays_in_weekend_nights",
    "stays_in_week_nights", "adults", "children", "babies", "meal", "country",
    "market_segment", "distribution_channel", "is_repeated_guest",
    "previous_cancellations", "previous_bookings_not_canceled",
    "reserved_room_type", "deposit_type", "agent", "company", "customer_type",
    "adr", "required_car_parking_spaces", "total_of_special_requests",
]

MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
]

CATEGORICAL_FEATURES = [
    "hotel", "arrival_date_month", "meal", "country", "market_segment",
    "distribution_channel", "reserved_room_type", "deposit_type", "customer_type",
]

NUMERIC_FEATURES = [
    "lead_time", "stays_in_weekend_nights", "stays_in_week_nights", "adults",
    "children", "babies", "previous_cancellations", "previous_bookings_not_canceled",
    "adr", "required_car_parking_spaces", "total_of_special_requests",
    "total_guests", "total_nights",
]

BINARY_FEATURES = ["is_repeated_guest", "is_family", "has_agent", "has_company"]
MODEL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + CATEGORICAL_FEATURES

_RAW_NUMERIC = NUMERIC_FEATURES[:-2] + ["is_repeated_guest"]
_OTHER_CATS = [c for c in CATEGORICAL_FEATURES if c != "country"]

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


def _to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _as_dataframe(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
    df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    missing = [col for col in RAW_REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required booking fields: {', '.join(missing)}")
    return df.copy()


class BookingFeatureEngineer(BaseEstimator, TransformerMixin):
    """Build booking-time features and keep only non-leaky model inputs."""

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "BookingFeatureEngineer":
        _as_dataframe(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = _as_dataframe(X)
        for col in _RAW_NUMERIC:
            df[col] = _to_numeric(df[col])
        for col in ("adults", "children", "babies"):
            df[col] = df[col].fillna(0)
        df["country"] = df["country"].fillna("Unknown").astype(str)
        for col in _OTHER_CATS:
            df[col] = df[col].astype("object")

        df["total_guests"] = df["adults"] + df["children"] + df["babies"]
        df["total_nights"] = df["stays_in_weekend_nights"] + df["stays_in_week_nights"]
        df["is_family"] = ((df["children"] + df["babies"]) > 0).astype(int)
        df["has_agent"] = df["agent"].notna().astype(int)
        df["has_company"] = df["company"].notna().astype(int)
        return df[MODEL_FEATURES].copy()


def build_preprocessor() -> ColumnTransformer:
    """Create the shared imputation, scaling, and one-hot encoding block."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("onehot", OneHotEncoder(
            handle_unknown="infrequent_if_exist", min_frequency=100,
            sparse_output=False, dtype=np.float64,
        )),
    ])
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES + BINARY_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_model_pipeline(estimator) -> Pipeline:
    """Combine feature engineering, preprocessing, and a classifier."""
    return Pipeline([
        ("features", BookingFeatureEngineer()),
        ("preprocess", build_preprocessor()),
        ("model", estimator),
    ])


def clean_bookings(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove impossible stays/ADRs, impute children/country, and retain duplicates."""
    cleaned = df.copy()
    guests = sum(_to_numeric(cleaned[c]).fillna(0) for c in ("adults", "children", "babies"))
    nights = sum(_to_numeric(cleaned[c]).fillna(0) for c in ("stays_in_weekend_nights", "stays_in_week_nights"))
    adr = _to_numeric(cleaned["adr"])
    bad_guests, bad_nights, bad_adr = guests <= 0, nights <= 0, (adr < 0) | (adr > 1000)

    report = {
        "rows_original": int(len(df)),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_before": {k: int(v) for k, v in df.isna().sum().items() if v > 0},
        "removed_zero_guests": int(bad_guests.sum()),
        "removed_zero_nights": int(bad_nights.sum()),
        "removed_invalid_adr": int(bad_adr.sum()),
    }
    cleaned = cleaned.loc[~(bad_guests | bad_nights | bad_adr)].copy()
    cleaned["children"] = cleaned["children"].fillna(0).astype(int)
    cleaned["country"] = cleaned["country"].fillna("Unknown")
    cleaned = cleaned.reset_index(drop=True)

    report["rows_clean"] = int(len(cleaned))
    report["rows_removed_total"] = int(report["rows_original"] - report["rows_clean"])
    report["missing_after"] = {k: int(v) for k, v in cleaned.isna().sum().items() if v > 0}
    return cleaned, report


def make_group_key(df: pd.DataFrame) -> pd.Series:
    """Group identical raw booking profiles so splits never leak exact duplicates."""
    cols = [c for c in RAW_REQUIRED_COLUMNS if c in df.columns]
    raw = df[cols]
    frame = raw.astype(str).where(raw.notna(), "NA")
    keys = frame.iloc[:, 0]
    for col in frame.columns[1:]:
        keys = keys + "||" + frame[col]
    return keys


def encoded_feature_source(name: str) -> str:
    """Map an encoded column name back to its original model feature."""
    for feature in sorted(CATEGORICAL_FEATURES, key=len, reverse=True):
        if name.startswith(f"{feature}_"):
            return feature
    return name


def display_feature_name(name: str) -> str:
    """Format an encoded feature name for human-readable charts."""
    base = encoded_feature_source(name)
    label = FEATURE_LABELS.get(base, base.replace("_", " ").title())
    if base != name and name.startswith(f"{base}_"):
        value = name[len(base) + 1:]
        return f"{label}: {'Other / rare' if value == 'infrequent_sklearn' else value}"
    return label


def aggregate_contributions(feature_names, values) -> list[tuple[str, float]]:
    """Sum one-hot SHAP contributions per source feature, sorted by magnitude."""
    totals: dict[str, float] = {}
    for name, value in zip(feature_names, values):
        source = encoded_feature_source(name)
        totals[source] = totals.get(source, 0.0) + float(value)
    return sorted(totals.items(), key=lambda item: abs(item[1]), reverse=True)
