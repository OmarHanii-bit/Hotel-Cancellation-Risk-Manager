"""Run the randomized replay experiment and power analysis for outreach targeting.

Usage:
    python scripts/run_experiment.py

Reads data/hotel_bookings.csv, models/hotel_cancellation_pipeline.joblib, and
models/model_metadata.json; writes reports/experiment_report.json and
assets/experiment_replay.png.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.experiment import run_experiment  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Randomized outreach replay experiment")
    parser.add_argument("--data", default=str(ROOT / "data" / "hotel_bookings.csv"))
    parser.add_argument("--models-dir", default=str(ROOT / "models"))
    parser.add_argument("--reports-dir", default=str(ROOT / "reports"))
    parser.add_argument("--assets-dir", default=str(ROOT / "assets"))
    parser.add_argument("--no-figure", action="store_true")
    args = parser.parse_args()

    report = run_experiment(
        data_path=args.data,
        models_dir=args.models_dir,
        reports_dir=args.reports_dir,
        assets_dir=args.assets_dir,
        make_figure=not args.no_figure,
    )
    print(json.dumps({
        "experiment_type": report["experiment_type"],
        "primary": report["primary"],
        "budgets": [
            {
                "budget": row["budget"],
                "model_capture_rate": round(row["capture_rate"], 4),
                "random_capture_rate": round(row["random_mean_capture_rate"], 4),
                "lift_vs_random": round(row["lift_vs_random"], 3),
            }
            for row in report["budgets"]
        ],
        "power_sample_size": report["power_analysis"]["sample_size_table"],
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
