"""Unit tests for booking validation, calibrated scoring, and safe fallbacks."""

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

from src.inference import risk_band, score_booking, validate_booking_inputs  # noqa: E402
from src.monitoring import apply_calibrator  # noqa: E402
from src.preprocessing import RAW_REQUIRED_COLUMNS  # noqa: E402

MODEL_PATH = ROOT / "models" / "hotel_cancellation_pipeline.joblib"
CALIBRATOR_PATH = ROOT / "models" / "risk_calibrator.joblib"
THRESHOLD = 0.38


def make_booking(**overrides) -> dict:
    booking = {
        "hotel": "City Hotel", "lead_time": 30, "arrival_date_month": "July",
        "stays_in_weekend_nights": 1, "stays_in_week_nights": 2, "adults": 2,
        "children": 0, "babies": 0, "meal": "BB", "country": "PRT",
        "market_segment": "Online TA", "distribution_channel": "TA/TO",
        "is_repeated_guest": 0, "previous_cancellations": 0,
        "previous_bookings_not_canceled": 0, "reserved_room_type": "A",
        "deposit_type": "No Deposit", "agent": 1.0, "company": np.nan,
        "customer_type": "Transient", "adr": 95.0,
        "required_car_parking_spaces": 0, "total_of_special_requests": 1,
    }
    booking.update(overrides)
    return booking


class BrokenCalibrator:
    def predict(self, values):
        raise RuntimeError("corrupt calibrator")


class InferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not MODEL_PATH.exists():
            raise unittest.SkipTest(f"Saved model not found: {MODEL_PATH}")
        cls.model = joblib.load(MODEL_PATH)
        cls.calibrator = joblib.load(CALIBRATOR_PATH) if CALIBRATOR_PATH.exists() else None
        cls.valid_booking = make_booking()

    def _assert_error(self, booking: dict, expected: str) -> None:
        errors = validate_booking_inputs(booking)
        self.assertTrue(any(expected in err for err in errors), msg=f"Expected {expected!r} in {errors}")

    def test_valid_booking_passes_validation(self) -> None:
        self.assertEqual(validate_booking_inputs(self.valid_booking), [])

    def test_missing_required_fields_are_rejected(self) -> None:
        booking = copy.deepcopy(self.valid_booking)
        booking.pop("lead_time")
        booking.pop("adr")
        errors = validate_booking_inputs(booking)
        self.assertTrue(errors and "lead_time" in errors[0] and "adr" in errors[0])
        with self.assertRaises(ValueError):
            score_booking(None, booking)

    def test_non_dict_booking_is_rejected(self) -> None:
        errors = validate_booking_inputs(["not", "a", "booking"])  # type: ignore[arg-type]
        self.assertEqual(len(errors), 1)
        self.assertIn("dictionary", errors[0])

    def test_zero_guests_are_rejected(self) -> None:
        self._assert_error(make_booking(adults=0, children=0, babies=0), "At least one guest")

    def test_zero_nights_are_rejected(self) -> None:
        self._assert_error(make_booking(stays_in_weekend_nights=0, stays_in_week_nights=0), "at least one night")

    def test_out_of_range_lead_time_is_rejected(self) -> None:
        for val in (-1, 731):
            with self.subTest(lead_time=val):
                self._assert_error(make_booking(lead_time=val), "Lead time")

    def test_out_of_range_adr_is_rejected(self) -> None:
        for val in (-0.01, 1000.01):
            with self.subTest(adr=val):
                self._assert_error(make_booking(adr=val), "Average daily rate")

    def test_negative_previous_booking_counts_are_rejected(self) -> None:
        for field in ("previous_cancellations", "previous_bookings_not_canceled"):
            with self.subTest(field=field):
                self._assert_error(make_booking(**{field: -1}), "cannot be negative")

    def test_invalid_numeric_types_are_rejected(self) -> None:
        cases = [("lead_time", "not-a-number", "Lead time"), ("adr", None, "Average daily rate"),
                 ("adults", "two", "Adults"), ("children", np.inf, "Children"), ("is_repeated_guest", True, "Repeated guest")]
        for field, value, label in cases:
            with self.subTest(field=field, value=value):
                self._assert_error(make_booking(**{field: value}), label)

    def test_missing_categorical_values_are_rejected(self) -> None:
        booking = make_booking(hotel=None, country="")
        self._assert_error(booking, "Hotel type is required.")
        self._assert_error(booking, "Country / market is required.")

    def test_risk_band_uses_raw_score_and_threshold(self) -> None:
        b = THRESHOLD * 0.55
        self.assertEqual(risk_band(b - 0.001, THRESHOLD)["label"], "Low risk")
        self.assertEqual(risk_band(b, THRESHOLD)["label"], "Medium risk")
        self.assertEqual(risk_band(THRESHOLD - 0.0001, THRESHOLD)["label"], "Medium risk")
        self.assertEqual(risk_band(THRESHOLD, THRESHOLD)["label"], "High risk")

    def test_calibrated_scoring_uses_validation_fitted_isotonic(self) -> None:
        self.assertIsNotNone(self.calibrator, "risk_calibrator.joblib is required")
        score = score_booking(self.model, self.valid_booking, THRESHOLD, self.calibrator)
        raw, cal = score["raw_probability"], score["calibrated_probability"]
        expected = float(apply_calibrator(self.calibrator, np.array([raw]), "isotonic")[0])
        self.assertTrue(score["is_calibrated"] and score["calibrator_method"] == "isotonic")
        self.assertAlmostEqual(score["display_probability"], cal)
        self.assertNotAlmostEqual(cal, raw)
        self.assertAlmostEqual(cal, expected, places=10)
        self.assertAlmostEqual(score["calibrated_threshold"], self.calibrator["calibrated_probability_at_raw_threshold"]["isotonic"])
        self.assertEqual((score["threshold"], score["predicted_cancel"], score["risk_band"]),
                         (THRESHOLD, raw >= THRESHOLD, risk_band(raw, THRESHOLD)))
        self.assertTrue(0.0 <= score["display_probability"] <= 1.0)

    def test_platt_artifact_also_scores_when_selected(self) -> None:
        self.assertIsNotNone(self.calibrator)
        platt = {**self.calibrator, "selected_method": "platt"}
        score = score_booking(self.model, self.valid_booking, THRESHOLD, platt)
        expected = float(apply_calibrator(platt, np.array([score["raw_probability"]]), "platt")[0])
        self.assertTrue(score["is_calibrated"] and score["calibrator_method"] == "platt")
        self.assertAlmostEqual(score["calibrated_threshold"], self.calibrator["calibrated_probability_at_raw_threshold"]["platt"])
        self.assertAlmostEqual(score["calibrated_probability"], expected, places=10)

    def test_high_risk_booking_flags_review_on_raw_threshold(self) -> None:
        booking = make_booking(deposit_type="Non Refund", lead_time=200, previous_cancellations=1, total_of_special_requests=0)
        score = score_booking(self.model, booking, THRESHOLD, self.calibrator)
        self.assertGreater(score["raw_probability"], 0.9)
        self.assertTrue(score["predicted_cancel"])
        self.assertEqual(score["risk_band"]["key"], "high")

    def test_unknown_category_maps_to_infrequent_bucket_without_crashing(self) -> None:
        fe, prep = self.model.named_steps["features"], self.model.named_steps["preprocess"]
        idx = [i for i, n in enumerate(prep.get_feature_names_out()) if n == "country_infrequent_sklearn"]
        self.assertEqual(len(idx), 1)
        transform = lambda c: prep.transform(fe.transform(pd.DataFrame([make_booking(country=c)])))[0]
        rare, unseen = transform("PYF"), transform("ZZZ")
        np.testing.assert_allclose(rare, unseen)
        self.assertEqual((rare[idx[0]], unseen[idx[0]]), (1.0, 1.0))
        score = score_booking(self.model, make_booking(country="ZZZ"), THRESHOLD, self.calibrator)
        self.assertTrue(score["is_calibrated"] and np.isfinite(score["display_probability"]))

    def test_missing_or_broken_calibrator_falls_back_to_raw_score(self) -> None:
        artifacts = [
            None, {"selected_method": "isotonic"},
            {"selected_method": "unknown", "isotonic": BrokenCalibrator()},
            {"selected_method": "isotonic", "isotonic": BrokenCalibrator()},
            {"selected_method": None, "isotonic": BrokenCalibrator()},
        ]
        for artifact in artifacts:
            with self.subTest(artifact=artifact):
                res = score_booking(self.model, self.valid_booking, THRESHOLD, artifact)
                self.assertFalse(res["is_calibrated"])
                self.assertIsNone(res["calibrated_probability"])
                self.assertIsNone(res["calibrator_method"])
                self.assertIsNone(res["calibrated_threshold"])
                self.assertEqual(res["display_probability"], res["raw_probability"])
                self.assertEqual(res["predicted_cancel"], res["raw_probability"] >= THRESHOLD)

    def test_invalid_booking_cannot_reach_the_model(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            score_booking(None, make_booking(lead_time=-5, adr=-10))
        self.assertIn("Lead time", str(ctx.exception))
        self.assertIn("Average daily rate", str(ctx.exception))

    def test_all_required_columns_are_documented(self) -> None:
        self.assertEqual(len(RAW_REQUIRED_COLUMNS), 23)
        self.assertEqual(set(self.valid_booking), set(RAW_REQUIRED_COLUMNS))


if __name__ == "__main__":
    unittest.main()
