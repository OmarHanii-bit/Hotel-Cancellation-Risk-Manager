"""Booking-time input validation and calibrated scoring shared by app and tests."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.monitoring import apply_calibrator
from src.preprocessing import CATEGORICAL_FEATURES, RAW_REQUIRED_COLUMNS

# Bounds match the Streamlit booking form widgets in app.py.
NUMERIC_INPUT_RANGES = {
    "lead_time": (0.0, 730.0),
    "stays_in_weekend_nights": (0.0, 20.0),
    "stays_in_week_nights": (0.0, 50.0),
    "adults": (0.0, 20.0),
    "children": (0.0, 10.0),
    "babies": (0.0, 10.0),
    "is_repeated_guest": (0.0, 1.0),
    "previous_cancellations": (0.0, 30.0),
    "previous_bookings_not_canceled": (0.0, 100.0),
    "adr": (0.0, 1000.0),
    "required_car_parking_spaces": (0.0, 8.0),
    "total_of_special_requests": (0.0, 5.0),
}
NUMERIC_BOOKING_FIELDS = list(NUMERIC_INPUT_RANGES)

FIELD_LABELS = {
    "lead_time": "Lead time",
    "stays_in_weekend_nights": "Weekend nights",
    "stays_in_week_nights": "Week nights",
    "adults": "Adults",
    "children": "Children",
    "babies": "Babies",
    "is_repeated_guest": "Repeated guest",
    "previous_cancellations": "Previous cancellations",
    "previous_bookings_not_canceled": "Previous completed bookings",
    "adr": "Average daily rate",
    "required_car_parking_spaces": "Required parking spaces",
    "total_of_special_requests": "Special requests",
    "hotel": "Hotel type",
    "arrival_date_month": "Arrival month",
    "meal": "Meal plan",
    "country": "Country / market",
    "market_segment": "Market segment",
    "distribution_channel": "Distribution channel",
    "reserved_room_type": "Reserved room type",
    "deposit_type": "Deposit type",
    "customer_type": "Customer type",
}

VALID_CALIBRATION_METHODS = {"platt", "isotonic"}


def _coerce_number(value: Any) -> float | None:
    if isinstance(value, (bool, np.bool_)):
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if np.isfinite(num) else None


def _is_missing_scalar(value: Any) -> bool:
    try:
        missing = bool(pd.isna(value))
    except (TypeError, ValueError):
        missing = False
    return missing or not str(value).strip()


def validate_booking_inputs(booking: dict[str, Any]) -> list[str]:
    """Return plain-language errors for a raw booking record (empty list if valid)."""
    if not isinstance(booking, dict):
        return ["Booking input must be a dictionary of required fields."]
    missing = [f for f in RAW_REQUIRED_COLUMNS if f not in booking]
    if missing:
        return [f"Missing required booking field(s): {', '.join(missing)}."]

    errors = [f"{FIELD_LABELS[f]} is required." for f in CATEGORICAL_FEATURES if _is_missing_scalar(booking[f])]
    values: dict[str, float] = {}
    for field, (low, high) in NUMERIC_INPUT_RANGES.items():
        num = _coerce_number(booking[field])
        if num is None:
            errors.append(f"{FIELD_LABELS[field]} must be a valid number.")
            continue
        values[field] = num
        if field in {"previous_cancellations", "previous_bookings_not_canceled"}:
            if num < 0:
                errors.append("Previous booking counts cannot be negative.")
            elif num > high:
                errors.append(f"{FIELD_LABELS[field]} must be {high:.0f} or fewer.")
        elif not (low <= num <= high):
            if field == "lead_time":
                errors.append(f"Lead time must be between {low:.0f} and {high:.0f} days.")
            elif field == "adr":
                errors.append(f"Average daily rate must be between €{low:,.0f} and €{high:,.0f}.")
            else:
                errors.append(f"{FIELD_LABELS[field]} must be between {low:.0f} and {high:.0f}.")

    if sum(values.get(f, 0.0) for f in ("adults", "children", "babies")) <= 0:
        errors.append("At least one guest is required.")
    if sum(values.get(f, 0.0) for f in ("stays_in_weekend_nights", "stays_in_week_nights")) <= 0:
        errors.append("The stay must include at least one night.")
    return errors


def risk_band(raw_probability: float, threshold: float = 0.38) -> dict[str, Any]:
    """Map raw ranking score and saved threshold to a display risk band."""
    raw, thr = float(raw_probability), float(threshold)
    if raw < thr * 0.55:
        return {"key": "low", "label": "Low risk", "color": "#2A9D8F"}
    if raw < thr:
        return {"key": "medium", "label": "Medium risk", "color": "#C9A86A"}
    return {"key": "high", "label": "High risk", "color": "#E76F51"}


def score_booking(
    model,
    booking: dict[str, Any],
    threshold: float = 0.38,
    calibrator: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate and score one booking, applying calibration with safe raw fallback."""
    errors = validate_booking_inputs(booking)
    if errors:
        raise ValueError(" ".join(errors))

    raw = float(model.predict_proba(pd.DataFrame([booking]))[:, 1][0])
    if not np.isfinite(raw):
        raise ValueError("The model returned a non-finite cancellation score.")

    cal_prob = cal_method = cal_thr = None
    if isinstance(calibrator, dict):
        method = str(calibrator.get("selected_method", "")).lower()
        if method in VALID_CALIBRATION_METHODS:
            try:
                val = float(apply_calibrator(calibrator, np.array([raw], dtype=float), method)[0])
                if np.isfinite(val) and 0.0 <= val <= 1.0:
                    cal_prob, cal_method = val, method
                    mapped = (calibrator.get("calibrated_probability_at_raw_threshold") or {}).get(method)
                    if mapped is not None and np.isfinite(float(mapped)):
                        cal_thr = float(mapped)
            except Exception:
                cal_prob = cal_method = cal_thr = None

    thr = float(threshold)
    is_cal = cal_prob is not None
    return {
        "raw_probability": raw,
        "calibrated_probability": cal_prob,
        "display_probability": cal_prob if is_cal else raw,
        "is_calibrated": is_cal,
        "calibrator_method": cal_method,
        "calibrated_threshold": cal_thr,
        "threshold": thr,
        "predicted_cancel": bool(raw >= thr),
        "risk_band": risk_band(raw, thr),
    }
