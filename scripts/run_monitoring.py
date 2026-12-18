"""Run the production calibration + drift monitoring job.

Usage:
    python scripts/run_monitoring.py
    python scripts/run_monitoring.py --fail-on-alert   # exit code 2 when alerting

Reads data/hotel_bookings.csv, models/hotel_cancellation_pipeline.joblib, and
models/model_metadata.json; writes models/monitoring_report.json,
models/risk_calibrator.joblib, and assets/production_monitoring.png.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.monitoring import run_monitoring  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibration and drift monitoring job")
    parser.add_argument("--data", default=str(ROOT / "data" / "hotel_bookings.csv"))
    parser.add_argument("--models-dir", default=str(ROOT / "models"))
    parser.add_argument("--assets-dir", default=str(ROOT / "assets"))
    parser.add_argument("--fail-on-alert", action="store_true",
                        help="exit with code 2 when the overall monitoring status is alert")
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()

    report = run_monitoring(
        data_path=args.data,
        models_dir=args.models_dir,
        assets_dir=args.assets_dir,
        make_figure=not args.no_figure,
    )
    summary = {
        "status": report["status"],
        "selected_calibrator": report["calibration"]["selected_method"],
        "calibration_test": [
            {key: row[key] for key in ["method", "operating_threshold", "brier", "log_loss", "ece",
                                       "calibration_slope", "calibration_intercept"]}
            for row in report["calibration"]["test"]
        ],
        "drift_counts": report["drift"]["counts"],
        "top_drift_features": [
            {"feature": row["feature"], "psi": round(row["psi"], 3), "status": row["status"]}
            for row in report["drift"]["features"][:8]
        ],
        "score_drift": report["drift"]["score"],
        "temporal_roc_auc": report["temporal_performance"]["temporal_metrics"]["roc_auc"],
        "findings": report["findings"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    if args.fail_on_alert and report["status"] == "alert":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
