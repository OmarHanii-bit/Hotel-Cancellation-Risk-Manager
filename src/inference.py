"""Booking-time inference helpers shared by the dashboard and tests.

Keeping validation and calibrated scoring in one place means the Streamlit app
and the committed tests exercise the same code path:

* required raw booking fields are checked before inference;
* numeric input types and documented form ranges are validated;
* the saved pipeline scores the booking;
* the optional validation-fitted calibrator maps the raw ranking score to a
  calibrated probability, with a safe fallback to the labelled raw score.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.monitoring import apply_calibrator
from src.preprocessing import CATEGORICAL_FEATURES, RAW_REQUIRED_COLUMNS

NUMERIC_BOOKING_FIELDS = [
    "lead_time",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
]

# Ranges match the booking form widgets in app.py.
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
    """Return a finite float for numeric form input, otherwise None."""
    if isinstance(value, (bool, np.bool_)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _is_missing_scalar(value: Any) -> bool:
    """True for None, NaN, or an empty string in a required categorical field."""
    try:
        missing = bool(pd.isna(value))
    except (TypeError, ValueError):
        missing = False
    return missing or not str(value).strip()


def validate_booking_inputs(booking: dict[str, Any]) -> list[str]:
    """Validate a raw booking record before scoring.

    Returns a list of plain-language errors. An empty list means the booking
    has every required field, numeric values are finite and within the form
    ranges, and the stay includes at least one guest and one night. Unknown
    categorical values are intentionally accepted: the fitted one-hot encoder
    maps them to its infrequent bucket.
    """
    errors: list[str] = []
    if not isinstance(booking, dict):
        return ["Booking input must be a dictionary of required fields."]

    missing = [field for field in RAW_REQUIRED_COLUMNS if field not in booking]
    if missing:
        errors.append(f"Missing required booking field(s): {', '.join(missing)}.")
        return errors

    for field in CATEGORICAL_FEATURES:
        if _is_missing_scalar(booking[field]):
            errors.append(f"{FIELD_LABELS[field]} is required.")

    numeric_values: dict[str, float] = {}
    for field in NUMERIC_BOOKING_FIELDS:
        if field not in booking:
            continue
        number = _coerce_number(booking[field])
        if number is None:
            errors.append(f"{FIELD_LABELS[field]} must be a valid number.")
            continue
        numeric_values[field] = number
        low, high = NUMERIC_INPUT_RANGES[field]
        if field == "lead_time" and not (low <= number <= high):
            errors.append(
                f"Lead time must be between {low:.0f} and {high:.0f} days."
            )
        elif field == "adr" and not (low <= number <= high):
            errors.append(
                f"Average daily rate must be between €{low:,.0f} and €{high:,.0f}."
            )
        elif field in {"previous_cancellations", "previous_bookings_not_canceled"}:
            if number < 0:
                errors.append("Previous booking counts cannot be negative.")
            elif number > high:
                errors.append(
                    f"{FIELD_LABELS[field]} must be {high:.0f} or fewer."
                )
        elif not (low <= number <= high):
            errors.append(
                f"{FIELD_LABELS[field]} must be between {low:.0f} and {high:.0f}."
            )

    guests = sum(
        numeric_values.get(field, 0.0) for field in ("adults", "children", "babies")
    )
    nights = sum(
        numeric_values.get(field, 0.0)
        for field in ("stays_in_weekend_nights", "stays_in_week_nights")
    )
    if guests <= 0:
        errors.append("At least one guest is required.")
    if nights <= 0:
        errors.append("The stay must include at least one night.")

    return errors


def risk_band(raw_probability: float, threshold: float = 0.38) -> dict[str, Any]:
    """Return the display risk band derived from the raw score and saved threshold.

    Bands intentionally follow the raw ranking score (not the calibrated
    probability) so they stay aligned with the saved ``0.38`` operating
    threshold and its mapped calibrated boundary.
    """
    raw = float(raw_probability)
    threshold = float(threshold)
    if raw < threshold * 0.55:
        return {"key": "low", "label": "Low risk", "color": "#2A9D8F"}
    if raw < threshold:
        return {"key": "medium", "label": "Medium risk", "color": "#C9A86A"}
    return {"key": "high", "label": "High risk", "color": "#E76F51"}


def score_booking(
    model,
    booking: dict[str, Any],
    threshold: float = 0.38,
    calibrator: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Score one validated booking with the saved pipeline and calibrator.

    The saved operating threshold applies to the raw ranking score. When a
    valid calibration artifact is supplied, the calibrated probability is
    returned as ``display_probability`` alongside the raw ranking score. A
    missing, malformed, or failing calibrator safely falls back to the raw
    score with ``is_calibrated`` set to False.
    """
    errors = validate_booking_inputs(booking)
    if errors:
        raise ValueError(" ".join(errors))

    booking_frame = pd.DataFrame([booking])
    raw_probability = float(model.predict_proba(booking_frame)[:, 1][0])
    if not np.isfinite(raw_probability):
        raise ValueError("The model returned a non-finite cancellation score.")

    calibrated_probability: float | None = None
    calibrator_method: str | None = None
    calibrated_threshold: float | None = None
    if isinstance(calibrator, dict):
        method = str(calibrator.get("selected_method", "")).lower()
        if method in VALID_CALIBRATION_METHODS:
            try:
                value = apply_calibrator(
                    calibrator, np.array([raw_probability], dtype=float), method
                )[0]
                value = float(value)
                if np.isfinite(value) and 0.0 <= value <= 1.0:
                    calibrated_probability = value
                    calibrator_method = method
                    mapped = (
                        calibrator.get("calibrated_probability_at_raw_threshold") or {}
                    ).get(method)
                    if mapped is not None:
                        mapped_float = float(mapped)
                        if np.isfinite(mapped_float):
                            calibrated_threshold = mapped_float
            except Exception:
                calibrated_probability = None
                calibrator_method = None
                calibrated_threshold = None

    is_calibrated = calibrated_probability is not None
    predicted_cancel = bool(raw_probability >= float(threshold))
    band = risk_band(raw_probability, float(threshold))
    return {
        "raw_probability": raw_probability,
        "calibrated_probability": calibrated_probability,
        "display_probability": (
            calibrated_probability if is_calibrated else raw_probability
        ),
        "is_calibrated": is_calibrated,
        "calibrator_method": calibrator_method,
        "calibrated_threshold": calibrated_threshold,
        "threshold": float(threshold),
        "predicted_cancel": predicted_cancel,
        "risk_band": band,
    }
