"""Tests for booking validation, scoring, calibration, and safe fallbacks.

These tests exercise the same helper functions the Streamlit Risk Prediction
page calls, so invalid form submissions and calibrated scoring are covered
without launching a browser.
"""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference import (  # noqa: E402
    risk_band,
    score_booking,
    validate_booking_inputs,
)
from src.monitoring import apply_calibrator  # noqa: E402
from src.preprocessing import RAW_REQUIRED_COLUMNS  # noqa: E402

MODEL_PATH = ROOT / "models" / "hotel_cancellation_pipeline.joblib"
CALIBRATOR_PATH = ROOT / "models" / "risk_calibrator.joblib"
THRESHOLD = 0.38


def make_booking(**overrides) -> dict:
    """Return a complete valid booking; override fields per test."""
    booking = {
        "hotel": "City Hotel",
        "lead_time": 30,
        "arrival_date_month": "July",
        "stays_in_weekend_nights": 1,
        "stays_in_week_nights": 2,
        "adults": 2,
        "children": 0,
        "babies": 0,
        "meal": "BB",
        "country": "PRT",
        "market_segment": "Online TA",
        "distribution_channel": "TA/TO",
        "is_repeated_guest": 0,
        "previous_cancellations": 0,
        "previous_bookings_not_canceled": 0,
        "reserved_room_type": "A",
        "deposit_type": "No Deposit",
        "agent": 1.0,
        "company": np.nan,
        "customer_type": "Transient",
        "adr": 95.0,
        "required_car_parking_spaces": 0,
        "total_of_special_requests": 1,
    }
    booking.update(overrides)
    return booking


class BrokenCalibrator:
    """Calibrator stub whose prediction fails."""

    def predict(self, values):
        raise RuntimeError("corrupt calibrator")


class InferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not MODEL_PATH.exists():
            raise unittest.SkipTest(f"Saved model not found: {MODEL_PATH}")
        cls.model = joblib.load(MODEL_PATH)
        cls.calibrator = (
            joblib.load(CALIBRATOR_PATH) if CALIBRATOR_PATH.exists() else None
        )
        cls.valid_booking = make_booking()

    def test_valid_booking_passes_validation(self) -> None:
        self.assertEqual(validate_booking_inputs(self.valid_booking), [])

    def test_missing_required_fields_are_rejected(self) -> None:
        booking = copy.deepcopy(self.valid_booking)
        booking.pop("lead_time")
        booking.pop("adr")
        errors = validate_booking_inputs(booking)
        self.assertTrue(errors)
        self.assertIn("lead_time", errors[0])
        self.assertIn("adr", errors[0])

        with self.assertRaises(ValueError):
            score_booking(None, booking)

    def test_non_dict_booking_is_rejected(self) -> None:
        errors = validate_booking_inputs(["not", "a", "booking"])  # type: ignore[arg-type]
        self.assertEqual(len(errors), 1)
        self.assertIn("dictionary", errors[0])

    def test_zero_guests_are_rejected(self) -> None:
        booking = make_booking(adults=0, children=0, babies=0)
        errors = validate_booking_inputs(booking)
        self.assertTrue(any("At least one guest" in error for error in errors))

    def test_zero_nights_are_rejected(self) -> None:
        booking = make_booking(stays_in_weekend_nights=0, stays_in_week_nights=0)
        errors = validate_booking_inputs(booking)
        self.assertTrue(any("at least one night" in error for error in errors))

    def test_out_of_range_lead_time_is_rejected(self) -> None:
        for bad_lead_time in (-1, 731):
            with self.subTest(lead_time=bad_lead_time):
                errors = validate_booking_inputs(
                    make_booking(lead_time=bad_lead_time)
                )
                self.assertTrue(any("Lead time" in error for error in errors))

    def test_out_of_range_adr_is_rejected(self) -> None:
        for bad_adr in (-0.01, 1000.01):
            with self.subTest(adr=bad_adr):
                errors = validate_booking_inputs(make_booking(adr=bad_adr))
                self.assertTrue(
                    any("Average daily rate" in error for error in errors)
                )

    def test_negative_previous_booking_counts_are_rejected(self) -> None:
        for field in ("previous_cancellations", "previous_bookings_not_canceled"):
            with self.subTest(field=field):
                errors = validate_booking_inputs(make_booking(**{field: -1}))
                self.assertTrue(
                    any("cannot be negative" in error for error in errors)
                )

    def test_invalid_numeric_types_are_rejected(self) -> None:
        cases = [
            ("lead_time", "not-a-number", "Lead time"),
            ("adr", None, "Average daily rate"),
            ("adults", "two", "Adults"),
            ("children", np.inf, "Children"),
            ("is_repeated_guest", True, "Repeated guest"),
        ]
        for field, value, label in cases:
            with self.subTest(field=field, value=value):
                errors = validate_booking_inputs(make_booking(**{field: value}))
                self.assertTrue(
                    any(label in error for error in errors),
                    msg=f"Expected {label!r} error, got {errors}",
                )

    def test_missing_categorical_values_are_rejected(self) -> None:
        errors = validate_booking_inputs(make_booking(hotel=None, country=""))
        self.assertTrue(any("Hotel type is required." in error for error in errors))
        self.assertTrue(
            any("Country / market is required." in error for error in errors)
        )

    def test_risk_band_uses_raw_score_and_threshold(self) -> None:
        boundary = THRESHOLD * 0.55
        self.assertEqual(risk_band(boundary - 0.001, THRESHOLD)["label"], "Low risk")
        self.assertEqual(risk_band(boundary, THRESHOLD)["label"], "Medium risk")
        self.assertEqual(risk_band(THRESHOLD - 0.0001, THRESHOLD)["label"], "Medium risk")
        self.assertEqual(risk_band(THRESHOLD, THRESHOLD)["label"], "High risk")

    def test_calibrated_scoring_uses_validation_fitted_isotonic(self) -> None:
        self.assertIsNotNone(
            self.calibrator, "risk_calibrator.joblib is required for calibration tests"
        )
        score = score_booking(
            self.model,
            self.valid_booking,
            threshold=THRESHOLD,
            calibrator=self.calibrator,
        )
        raw = score["raw_probability"]
        calibrated = score["calibrated_probability"]
        self.assertTrue(score["is_calibrated"])
        self.assertEqual(score["calibrator_method"], "isotonic")
        self.assertIsNotNone(calibrated)
        self.assertAlmostEqual(score["display_probability"], calibrated)
        self.assertNotAlmostEqual(calibrated, raw)
        expected = float(
            apply_calibrator(
                self.calibrator,
                np.array([raw], dtype=float),
                method="isotonic",
            )[0]
        )
        self.assertAlmostEqual(calibrated, expected, places=10)
        self.assertAlmostEqual(
            score["calibrated_threshold"],
            self.calibrator["calibrated_probability_at_raw_threshold"]["isotonic"],
        )
        self.assertEqual(score["threshold"], THRESHOLD)
        self.assertEqual(score["predicted_cancel"], raw >= THRESHOLD)
        self.assertEqual(score["risk_band"], risk_band(raw, THRESHOLD))
        self.assertGreaterEqual(score["display_probability"], 0.0)
        self.assertLessEqual(score["display_probability"], 1.0)

    def test_platt_artifact_also_scores_when_selected(self) -> None:
        self.assertIsNotNone(self.calibrator)
        platt_artifact = dict(self.calibrator)
        platt_artifact["selected_method"] = "platt"
        score = score_booking(
            self.model,
            self.valid_booking,
            threshold=THRESHOLD,
            calibrator=platt_artifact,
        )
        self.assertTrue(score["is_calibrated"])
        self.assertEqual(score["calibrator_method"], "platt")
        self.assertAlmostEqual(
            score["calibrated_threshold"],
            self.calibrator["calibrated_probability_at_raw_threshold"]["platt"],
        )
        expected = float(
            apply_calibrator(
                platt_artifact,
                np.array([score["raw_probability"]], dtype=float),
                method="platt",
            )[0]
        )
        self.assertAlmostEqual(score["calibrated_probability"], expected, places=10)

    def test_high_risk_booking_flags_review_on_raw_threshold(self) -> None:
        high_risk = make_booking(
            deposit_type="Non Refund",
            lead_time=200,
            previous_cancellations=1,
            total_of_special_requests=0,
        )
        score = score_booking(
            self.model,
            high_risk,
            threshold=THRESHOLD,
            calibrator=self.calibrator,
        )
        self.assertGreater(score["raw_probability"], 0.9)
        self.assertGreater(score["raw_probability"], THRESHOLD)
        self.assertTrue(score["predicted_cancel"])
        self.assertEqual(score["risk_band"]["key"], "high")
        self.assertAlmostEqual(
            score["predicted_cancel"],
            score["raw_probability"] >= THRESHOLD,
        )

    def test_unknown_category_maps_to_infrequent_bucket_without_crashing(self) -> None:
        feature_engineer = self.model.named_steps["features"]
        preprocess = self.model.named_steps["preprocess"]
        preprocess_step = preprocess
        feature_names = preprocess_step.get_feature_names_out().tolist()
        bucket_columns = [
            index
            for index, name in enumerate(feature_names)
            if name == "country_infrequent_sklearn"
        ]
        self.assertEqual(len(bucket_columns), 1)

        def transformed(country: str) -> np.ndarray:
            frame = pd.DataFrame([make_booking(country=country)])
            return preprocess.transform(feature_engineer.transform(frame))[0]

        rare_vector = transformed("PYF")
        unseen_vector = transformed("ZZZ")
        np.testing.assert_allclose(rare_vector, unseen_vector)
        self.assertEqual(rare_vector[bucket_columns[0]], 1.0)
        self.assertEqual(unseen_vector[bucket_columns[0]], 1.0)

        score = score_booking(
            self.model,
            make_booking(country="ZZZ"),
            threshold=THRESHOLD,
            calibrator=self.calibrator,
        )
        self.assertTrue(score["is_calibrated"])
        self.assertTrue(np.isfinite(score["display_probability"]))

    def test_missing_or_broken_calibrator_falls_back_to_raw_score(self) -> None:
        baseline = score_booking(
            self.model,
            self.valid_booking,
            threshold=THRESHOLD,
            calibrator=None,
        )
        self.assertFalse(baseline["is_calibrated"])
        self.assertIsNone(baseline["calibrated_probability"])
        self.assertIsNone(baseline["calibrator_method"])
        self.assertIsNone(baseline["calibrated_threshold"])
        self.assertEqual(
            baseline["display_probability"], baseline["raw_probability"]
        )

        broken_artifacts = [
            {"selected_method": "isotonic"},
            {"selected_method": "unknown", "isotonic": BrokenCalibrator()},
            {"selected_method": "isotonic", "isotonic": BrokenCalibrator()},
            {"selected_method": None, "isotonic": BrokenCalibrator()},
        ]
        for artifact in broken_artifacts:
            with self.subTest(artifact=artifact):
                fallback = score_booking(
                    self.model,
                    self.valid_booking,
                    threshold=THRESHOLD,
                    calibrator=artifact,
                )
                self.assertFalse(fallback["is_calibrated"])
                self.assertIsNone(fallback["calibrated_probability"])
                self.assertEqual(
                    fallback["display_probability"], fallback["raw_probability"]
                )
                self.assertEqual(
                    fallback["predicted_cancel"],
                    fallback["raw_probability"] >= THRESHOLD,
                )

    def test_invalid_booking_cannot_reach_the_model(self) -> None:
        invalid = make_booking(lead_time=-5, adr=-10)
        with self.assertRaises(ValueError) as context:
            score_booking(None, invalid)
        message = str(context.exception)
        self.assertIn("Lead time", message)
        self.assertIn("Average daily rate", message)

    def test_all_required_columns_are_documented(self) -> None:
        self.assertEqual(len(RAW_REQUIRED_COLUMNS), 23)
        self.assertEqual(set(self.valid_booking), set(RAW_REQUIRED_COLUMNS))


if __name__ == "__main__":
    unittest.main()
