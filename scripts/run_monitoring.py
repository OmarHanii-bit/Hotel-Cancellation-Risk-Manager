"""CLI wrapper for the production calibration and drift monitoring job."""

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
    parser.add_argument("--fail-on-alert", action="store_true", help="exit 2 on alert status")
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()

    report = run_monitoring(args.data, args.models_dir, args.assets_dir, not args.no_figure)
    cal_keys = ("method", "operating_threshold", "brier", "log_loss", "ece", "calibration_slope", "calibration_intercept")
    print(json.dumps({
        "status": report["status"],
        "selected_calibrator": report["calibration"]["selected_method"],
        "calibration_test": [{k: r[k] for k in cal_keys} for r in report["calibration"]["test"]],
        "drift_counts": report["drift"]["counts"],
        "top_drift_features": [{"feature": r["feature"], "psi": round(r["psi"], 3), "status": r["status"]} for r in report["drift"]["features"][:8]],
        "score_drift": report["drift"]["score"],
        "temporal_roc_auc": report["temporal_performance"]["temporal_metrics"]["roc_auc"],
        "findings": report["findings"],
    }, indent=2, ensure_ascii=False))
    return 2 if args.fail_on_alert and report["status"] == "alert" else 0


if __name__ == "__main__":
    raise SystemExit(main())
