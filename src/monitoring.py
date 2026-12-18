"""Production calibration, drift monitoring, and health reporting.

This module turns the saved cancellation model into a monitorable production
asset:

* fits and compares probability calibrators (raw, Platt, isotonic) using the
  validation split only, then reports their once-scored test performance;
* quantifies covariate drift (PSI) between the training partition and the
  2017 temporal holdout, plus score drift and temporal performance drift;
* writes a machine-readable health report and a saved calibrator artifact.

All numbers come from the real Hotel Booking Demand dataset. No synthetic rows
or invented metrics are used.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.base import clone

from src.preprocessing import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    build_model_pipeline,
    clean_bookings,
    make_group_key,
)

RANDOM_STATE = 42
DROP_FROM_MODEL = [
    "reservation_status",
    "reservation_status_date",
    "assigned_room_type",
    "booking_changes",
    "days_in_waiting_list",
    "arrival_date_year",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
]

# Monitoring thresholds (documented in docs/PRODUCTION_MONITORING.md).
PSI_WATCH = 0.10
PSI_ALERT = 0.25
CALIBRATION_GAP_WATCH = 0.02
CALIBRATION_GAP_ALERT = 0.05
TEMPORAL_AUC_DROP_WATCH = 0.02
TEMPORAL_AUC_DROP_ALERT = 0.04

# Raw numeric and categorical fields monitored for covariate drift.
DRIFT_NUMERIC = [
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
]
DRIFT_CATEGORICAL = [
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

CALIBRATION_COLUMNS = ["method", "brier", "log_loss", "ece", "roc_auc", "accuracy",
                       "precision", "recall", "f1", "mean_predicted", "observed_rate",
                       "calibration_slope", "calibration_intercept", "operating_threshold"]


def _json_safe(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def load_modeling_data(data_path: str | Path) -> dict:
    """Rebuild the exact grouped split used by the notebook.

    Returns clean rows, the modeling matrices, and the train/validation/test
    indices. The group-aware split is deterministic (seed 42).
    """
    raw_df = pd.read_csv(data_path)
    clean_df, cleaning_report = clean_bookings(raw_df)
    model_df = clean_df.drop(columns=DROP_FROM_MODEL, errors="ignore").copy()
    X = model_df.drop(columns=[TARGET])
    y = model_df[TARGET]
    groups = make_group_key(model_df)
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    folds = list(splitter.split(X, y, groups=groups))
    train_idx = np.sort(np.concatenate([folds[i][1] for i in range(3)]))
    val_idx = np.sort(folds[3][1])
    test_idx = np.sort(folds[4][1])
    return {
        "raw_df": raw_df,
        "clean_df": clean_df,
        "cleaning_report": cleaning_report,
        "model_df": model_df,
        "X": X,
        "y": y,
        "groups": groups,
        "train_idx": train_idx,
        "val_idx": val_idx,
        "test_idx": test_idx,
        "folds": folds,
    }


def _logit(probability: np.ndarray | float) -> np.ndarray:
    p = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _logit1d(probability: np.ndarray) -> np.ndarray:
    return _logit(probability).reshape(-1, 1)


def fit_platt(probabilities: np.ndarray, y: np.ndarray) -> LogisticRegression:
    """Platt scaling: logistic regression on the raw score log-odds."""
    model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    model.fit(_logit1d(probabilities), np.asarray(y, dtype=int))
    return model


def fit_isotonic(probabilities: np.ndarray, y: np.ndarray) -> IsotonicRegression:
    model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    model.fit(np.asarray(probabilities, dtype=float), np.asarray(y, dtype=int))
    return model


def apply_calibrator(artifact: dict, probabilities: np.ndarray, method: str | None = None) -> np.ndarray:
    """Apply a saved calibrator artifact to raw model probabilities."""
    method = method or artifact.get("selected_method", "platt")
    probabilities = np.asarray(probabilities, dtype=float)
    if method == "raw":
        return probabilities
    if method == "platt":
        return artifact["platt"].predict_proba(_logit1d(probabilities))[:, 1]
    if method == "isotonic":
        return artifact["isotonic"].predict(probabilities)
    raise ValueError(f"Unknown calibration method: {method!r}")


def expected_calibration_error(y_true: np.ndarray, probabilities: np.ndarray,
                               n_bins: int = 10) -> float:
    """Equal-width expected calibration error over [0, 1]."""
    y_true = np.asarray(y_true, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(probabilities, edges[1:-1], right=False), 0, n_bins - 1)
    ece = 0.0
    total = len(probabilities)
    if total == 0:
        return float("nan")
    for bin_id in range(n_bins):
        mask = bin_ids == bin_id
        count = int(mask.sum())
        if count == 0:
            continue
        ece += (count / total) * abs(float(y_true[mask].mean()) - float(probabilities[mask].mean()))
    return float(ece)


def reliability_curve(y_true: np.ndarray, probabilities: np.ndarray,
                      n_bins: int = 10) -> list[dict]:
    """Binned reliability data for plotting and reporting."""
    y_true = np.asarray(y_true, dtype=float)
    probabilities = np.asarray(probabilities, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(probabilities, edges[1:-1], right=False), 0, n_bins - 1)
    rows = []
    for bin_id in range(n_bins):
        mask = bin_ids == bin_id
        count = int(mask.sum())
        rows.append({
            "bin_low": float(edges[bin_id]),
            "bin_high": float(edges[bin_id + 1]),
            "count": count,
            "mean_predicted": float(probabilities[mask].mean()) if count else None,
            "observed_rate": float(y_true[mask].mean()) if count else None,
        })
    return rows


def calibration_diagnostics(y_true: np.ndarray, probabilities: np.ndarray,
                            threshold: float, method: str) -> dict:
    """Full metric row for one scoring method at a probability threshold."""
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    predictions = (probabilities >= threshold).astype(int)
    logit_model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    logit_model.fit(_logit1d(probabilities), y_true)
    return {
        "method": method,
        "operating_threshold": float(threshold),
        "brier": float(brier_score_loss(y_true, probabilities)),
        "log_loss": float(log_loss(y_true, np.clip(probabilities, 1e-6, 1 - 1e-6))),
        "ece": float(expected_calibration_error(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "mean_predicted": float(probabilities.mean()),
        "observed_rate": float(y_true.mean()),
        "calibration_slope": float(logit_model.coef_[0, 0]),
        "calibration_intercept": float(logit_model.intercept_[0]),
        "reliability": reliability_curve(y_true, probabilities),
    }


def _cv_brier(probabilities: np.ndarray, y: np.ndarray, method: str) -> float:
    """Out-of-fold Brier score inside the validation split for calibrator choice."""
    probabilities = np.asarray(probabilities, dtype=float)
    y = np.asarray(y, dtype=int)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    oof = np.empty(len(probabilities), dtype=float)
    for fit_idx, score_idx in splitter.split(probabilities, y):
        if method == "platt":
            calibrator = fit_platt(probabilities[fit_idx], y[fit_idx])
            oof[score_idx] = calibrator.predict_proba(_logit1d(probabilities[score_idx]))[:, 1]
        elif method == "isotonic":
            calibrator = fit_isotonic(probabilities[fit_idx], y[fit_idx])
            oof[score_idx] = calibrator.predict(probabilities[score_idx])
        else:
            oof[score_idx] = probabilities[score_idx]
    return float(brier_score_loss(y, oof))


def psi_numeric(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index for a numeric feature (reference quantile bins)."""
    reference = pd.to_numeric(pd.Series(reference), errors="coerce").dropna().to_numpy(dtype=float)
    current = pd.to_numeric(pd.Series(current), errors="coerce").dropna().to_numpy(dtype=float)
    if len(reference) == 0 or len(current) == 0:
        return float("nan")
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.unique(np.quantile(reference, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    eps = 1e-6
    ref_share = np.clip(ref_counts / ref_counts.sum(), eps, None)
    cur_share = np.clip(cur_counts / cur_counts.sum(), eps, None)
    ref_share = ref_share / ref_share.sum()
    cur_share = cur_share / cur_share.sum()
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def psi_categorical(reference: pd.Series, current: pd.Series, top_n: int = 15) -> float:
    """PSI for a categorical feature; rare categories are grouped as 'Other'."""
    reference = reference.fillna("Unknown").astype(str)
    current = current.fillna("Unknown").astype(str)
    top = reference.value_counts().head(top_n).index
    reference = reference.where(reference.isin(top), "Other")
    current = current.where(current.isin(top), "Other")
    categories = sorted(set(reference.unique()) | set(current.unique()))
    ref = reference.value_counts(normalize=True).reindex(categories, fill_value=0.0)
    cur = current.value_counts(normalize=True).reindex(categories, fill_value=0.0)
    eps = 1e-6
    ref = np.clip(ref.to_numpy(dtype=float), eps, None)
    cur = np.clip(cur.to_numpy(dtype=float), eps, None)
    ref = ref / ref.sum()
    cur = cur / cur.sum()
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def psi_status(psi: float) -> str:
    if not np.isfinite(psi):
        return "unknown"
    if psi >= PSI_ALERT:
        return "alert"
    if psi >= PSI_WATCH:
        return "watch"
    return "stable"


def covariate_drift(clean_df: pd.DataFrame, reference_mask: np.ndarray,
                    current_mask: np.ndarray) -> list[dict]:
    """Feature-level PSI between reference and current subsets."""
    row_indices = np.arange(len(clean_df))
    ref_df = clean_df.iloc[row_indices[reference_mask]]
    cur_df = clean_df.iloc[row_indices[current_mask]]
    rows = []
    for feature in DRIFT_NUMERIC:
        value = psi_numeric(ref_df[feature].to_numpy(), cur_df[feature].to_numpy())
        rows.append({
            "feature": feature,
            "kind": "numeric",
            "psi": value,
            "status": psi_status(value),
            "reference_mean": float(pd.to_numeric(ref_df[feature], errors="coerce").mean()),
            "current_mean": float(pd.to_numeric(cur_df[feature], errors="coerce").mean()),
        })
    for feature in DRIFT_CATEGORICAL:
        value = psi_categorical(ref_df[feature], cur_df[feature])
        rows.append({
            "feature": feature,
            "kind": "categorical",
            "psi": value,
            "status": psi_status(value),
            "reference_top_share": float(ref_df[feature].fillna("Unknown").astype(str)
                                         .value_counts(normalize=True).iloc[0]),
            "current_top_share": float(cur_df[feature].fillna("Unknown").astype(str)
                                       .value_counts(normalize=True).iloc[0]),
        })
    return sorted(rows, key=lambda row: row["psi"], reverse=True)


def _temporal_holdout_metrics(pipeline, clean_df: pd.DataFrame,
                              threshold: float) -> tuple[dict, np.ndarray, np.ndarray]:
    """Refit the selected estimator on 2015-2016 and score 2017 (notebook 16.5)."""
    temporal_train = clean_df[clean_df["arrival_date_year"] <= 2016].copy()
    temporal_test = clean_df[clean_df["arrival_date_year"] == 2017].copy()
    y_train = temporal_train[TARGET].to_numpy(dtype=int)
    y_test = temporal_test[TARGET].to_numpy(dtype=int)
    X_train = temporal_train.drop(columns=[TARGET] + DROP_FROM_MODEL, errors="ignore")
    X_test = temporal_test.drop(columns=[TARGET] + DROP_FROM_MODEL, errors="ignore")
    temporal_pipeline = build_model_pipeline(clone(pipeline.named_steps["model"]))
    temporal_pipeline.fit(X_train, y_train)
    probabilities = temporal_pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    metrics = {
        "model": "Temporal holdout (2017)",
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "brier": float(brier_score_loss(y_test, probabilities)),
        "threshold": float(threshold),
        "rows": int(len(y_test)),
        "observed_cancel_rate": float(y_test.mean()),
    }
    return metrics, y_test, probabilities


def _write_monitoring_figure(path: Path, calibration: list[dict], drift_rows: list[dict],
                             score_drift: dict) -> None:
    """Save a dark, dashboard-consistent monitoring figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bg, panel, text, muted, gold, teal, coral = (
        "#070707", "#121212", "#E8E3D8", "#9A948B", "#C9A86A", "#2A9D8F", "#E76F51"
    )
    colors = {"raw": muted, "platt": gold, "isotonic": teal}
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), facecolor=bg)
    for ax in axes:
        ax.set_facecolor(panel)
        ax.tick_params(colors=muted, labelsize=9)
        ax.grid(color="#2A2A2A", linewidth=0.7)
        for spine in ax.spines.values():
            spine.set_color("#333333")

    ax = axes[0]
    ax.plot([0, 1], [0, 1], linestyle="--", color="#555555", linewidth=1, label="Perfect calibration")
    for row in calibration:
        points = [p for p in row["reliability"] if p["count"] > 0]
        ax.plot(
            [p["mean_predicted"] for p in points],
            [p["observed_rate"] for p in points],
            marker="o", markersize=4, linewidth=2,
            color=colors.get(row["method"], "#FFFFFF"),
            label=f"{row['method'].title()} (Brier {row['brier']:.4f}, ECE {row['ece']:.3f})",
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted risk", color=text)
    ax.set_ylabel("Observed cancellation rate", color=text)
    ax.set_title("Test-set reliability after calibration", color=text, loc="left", fontweight="bold")
    legend = ax.legend(facecolor=panel, edgecolor="#333333", labelcolor=text, fontsize=8, loc="upper left")
    legend.get_frame().set_alpha(0.9)

    ax = axes[1]
    top = list(reversed(drift_rows[:12]))
    status_color = {"stable": teal, "watch": gold, "alert": coral, "unknown": muted}
    ax.barh([row["feature"] for row in top], [row["psi"] for row in top],
            color=[status_color.get(row["status"], muted) for row in top], height=0.68)
    ax.axvline(PSI_WATCH, color=gold, linestyle=":", linewidth=1.2)
    ax.axvline(PSI_ALERT, color=coral, linestyle=":", linewidth=1.2)
    ax.set_xlabel("PSI (training 2015-2016 vs 2017 holdout)", color=text)
    ax.set_title("Covariate drift by feature", color=text, loc="left", fontweight="bold")
    ax.text(PSI_WATCH, len(top) - 0.3, " watch", color=gold, fontsize=8)
    ax.text(PSI_ALERT, len(top) - 0.3, " alert", color=coral, fontsize=8)
    ax.tick_params(axis="y", labelsize=9)

    fig.suptitle(
        f"Production monitoring  |  score PSI {score_drift['psi']:.3f} "
        f"({score_drift['status']})  |  cancellation rate "
        f"{score_drift['raw_rate_change_pp']:+.1f} pp vs training",
        color=text, fontsize=11, x=0.01, ha="left",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(path, dpi=160, facecolor=bg)
    plt.close(fig)


def run_monitoring(
    data_path: str | Path = "data/hotel_bookings.csv",
    models_dir: str | Path = "models",
    assets_dir: str | Path = "assets",
    make_figure: bool = True,
) -> dict:
    """Run the full calibration + drift monitoring job and write artifacts."""
    data_path = Path(data_path)
    models_dir = Path(models_dir)
    assets_dir = Path(assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)

    metadata = json.loads((models_dir / "model_metadata.json").read_text(encoding="utf-8"))
    pipeline = joblib.load(models_dir / "hotel_cancellation_pipeline.joblib")
    # Parallelise tree traversal/fitting without changing the fitted model.
    pipeline.set_params(model__n_jobs=-1)
    threshold = float(metadata.get("model", {}).get("threshold", 0.38))
    data = load_modeling_data(data_path)

    X, y = data["X"], data["y"]
    X_val, X_test = X.iloc[data["val_idx"]], X.iloc[data["test_idx"]]
    y_val = y.iloc[data["val_idx"]].to_numpy(dtype=int)
    y_test = y.iloc[data["test_idx"]].to_numpy(dtype=int)

    val_probs = pipeline.predict_proba(X_val)[:, 1]
    test_probs = pipeline.predict_proba(X_test)[:, 1]

    # Verify the reproduction agrees with the saved metadata before monitoring.
    test_auc = float(roc_auc_score(y_test, test_probs))
    reported_auc = float(metadata.get("final_test_metrics", {}).get("roc_auc", test_auc))
    if abs(test_auc - reported_auc) > 1e-6:
        raise RuntimeError(
            f"Reproduced test ROC-AUC {test_auc:.6f} differs from metadata {reported_auc:.6f}; "
            "check data version and split settings."
        )

    # --- Calibration: choose on validation CV, evaluate once on test ---
    cv_brier = {method: _cv_brier(val_probs, y_val, method)
                for method in ["raw", "platt", "isotonic"]}
    selected_method = min(cv_brier, key=cv_brier.get)

    platt = fit_platt(val_probs, y_val)
    isotonic = fit_isotonic(val_probs, y_val)
    calibrated_at_threshold = {
        "platt": float(platt.predict_proba(_logit1d(np.array([threshold])))[0, 1]),
        "isotonic": float(isotonic.predict(np.array([threshold]))[0]),
    }
    artifact = {
        "selected_method": selected_method,
        "cv_brier_on_validation": cv_brier,
        "raw_threshold": threshold,
        "calibrated_probability_at_raw_threshold": calibrated_at_threshold,
        "fit_partition": "validation (23,712 rows, grouped split seed 42)",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "platt": platt,
        "isotonic": isotonic,
    }
    joblib.dump(artifact, models_dir / "risk_calibrator.joblib", compress=("lzma", 6))

    probability_sets = {
        "raw": test_probs,
        "platt": artifact["platt"].predict_proba(_logit1d(test_probs))[:, 1],
        "isotonic": artifact["isotonic"].predict(test_probs),
    }
    operating_thresholds = {
        "raw": threshold,
        "platt": calibrated_at_threshold["platt"],
        "isotonic": calibrated_at_threshold["isotonic"],
    }
    calibration = [
        calibration_diagnostics(
            y_test, probability_sets[method], operating_thresholds[method], method
        )
        for method in ["raw", "platt", "isotonic"]
    ]

    # --- Drift: training partition (reference) vs 2017 temporal holdout ---
    clean_df = data["clean_df"]
    reference_mask = np.zeros(len(clean_df), dtype=bool)
    reference_mask[data["train_idx"]] = True
    current_mask = (clean_df["arrival_date_year"] == 2017).to_numpy()
    drift_rows = covariate_drift(clean_df, reference_mask, current_mask)

    temporal_metrics, temporal_y, temporal_probs = _temporal_holdout_metrics(
        pipeline, clean_df, threshold
    )
    reported_temporal_auc = float(metadata.get("temporal_metrics", {}).get("roc_auc", np.nan))
    if np.isfinite(reported_temporal_auc) and abs(temporal_metrics["roc_auc"] - reported_temporal_auc) > 1e-4:
        raise RuntimeError(
            f"Reproduced temporal ROC-AUC {temporal_metrics['roc_auc']:.6f} differs from "
            f"metadata {reported_temporal_auc:.6f}."
        )

    # Score drift: saved model scores on 2017 rows vs validation scores.
    current_indices = np.flatnonzero(current_mask)
    current_probs = pipeline.predict_proba(X.iloc[current_indices])[:, 1]
    score_psi = psi_numeric(val_probs, current_probs)
    reference_rate = float(clean_df.loc[reference_mask, TARGET].mean())
    current_rate = float(clean_df.loc[current_mask, TARGET].mean())
    score_drift = {
        "psi": score_psi,
        "status": psi_status(score_psi),
        "reference_partition": "training rows (2015-2016 and 2017 mix, random grouped split)",
        "current_partition": "2017 arrival rows (n=%d)" % int(current_mask.sum()),
        "reference_mean_score": float(val_probs.mean()),
        "current_mean_score": float(current_probs.mean()),
        "reference_alert_share": float((val_probs >= threshold).mean()),
        "current_alert_share": float((current_probs >= threshold).mean()),
        "reference_cancel_rate": reference_rate,
        "current_cancel_rate": current_rate,
        "raw_rate_change_pp": float((current_rate - reference_rate) * 100),
    }

    temporal_vs_test = {
        "roc_auc_test": test_auc,
        "roc_auc_temporal": temporal_metrics["roc_auc"],
        "roc_auc_drop": float(test_auc - temporal_metrics["roc_auc"]),
        "accuracy_drop": float(
            metadata["final_test_metrics"]["accuracy"] - temporal_metrics["accuracy"]
        ),
        "recall_drop": float(
            metadata["final_test_metrics"]["recall"] - temporal_metrics["recall"]
        ),
        "f1_drop": float(metadata["final_test_metrics"]["f1"] - temporal_metrics["f1"]),
        "brier_increase": float(
            temporal_metrics["brier"] - metadata["final_test_metrics"]["brier"]
        ),
        "temporal_calibration": calibration_diagnostics(
            temporal_y, temporal_probs, threshold, "temporal_raw"
        ),
    }

    # --- Status evaluation ---
    chosen = next(row for row in calibration if row["method"] == selected_method)
    calibration_gap = abs(chosen["mean_predicted"] - chosen["observed_rate"])
    drift_counts = {
        status: sum(1 for row in drift_rows if row["status"] == status)
        for status in ["alert", "watch", "stable", "unknown"]
    }
    findings = []
    if drift_counts["alert"]:
        top = [row["feature"] for row in drift_rows if row["status"] == "alert"][:8]
        findings.append({
            "level": "alert",
            "area": "covariate_drift",
            "message": f"{drift_counts['alert']} features exceed PSI {PSI_ALERT:.2f}: {', '.join(top)}.",
        })
    if drift_counts["watch"]:
        findings.append({
            "level": "watch",
            "area": "covariate_drift",
            "message": f"{drift_counts['watch']} features are in the PSI watch band "
                       f"({PSI_WATCH:.2f}-{PSI_ALERT:.2f}).",
        })
    if temporal_vs_test["roc_auc_drop"] >= TEMPORAL_AUC_DROP_ALERT:
        findings.append({
            "level": "alert",
            "area": "temporal_performance",
            "message": f"2017 ROC-AUC is {temporal_vs_test['roc_auc_drop']:.4f} below the random "
                       "test estimate; recalibration/retraining review is triggered.",
        })
    elif temporal_vs_test["roc_auc_drop"] >= TEMPORAL_AUC_DROP_WATCH:
        findings.append({
            "level": "watch",
            "area": "temporal_performance",
            "message": f"2017 ROC-AUC is {temporal_vs_test['roc_auc_drop']:.4f} below the random "
                       "test estimate.",
        })
    if calibration_gap >= CALIBRATION_GAP_ALERT:
        findings.append({
            "level": "alert",
            "area": "calibration",
            "message": f"Mean predicted risk and observed rate differ by {calibration_gap:.3f}.",
        })
    elif calibration_gap >= CALIBRATION_GAP_WATCH:
        findings.append({
            "level": "watch",
            "area": "calibration",
            "message": f"Mean predicted risk and observed rate differ by {calibration_gap:.3f}.",
        })
    if score_drift["status"] in {"alert", "watch"}:
        findings.append({
            "level": score_drift["status"],
            "area": "score_drift",
            "message": f"Score PSI between validation and 2017 is {score_psi:.3f}.",
        })

    severity_order = {"stable": 0, "watch": 1, "alert": 2}
    overall_status = "stable"
    for finding in findings:
        if severity_order.get(finding["level"], 0) > severity_order[overall_status]:
            overall_status = finding["level"]

    report = _json_safe({
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": overall_status,
        "thresholds": {
            "psi_watch": PSI_WATCH,
            "psi_alert": PSI_ALERT,
            "calibration_gap_watch": CALIBRATION_GAP_WATCH,
            "calibration_gap_alert": CALIBRATION_GAP_ALERT,
            "temporal_auc_drop_watch": TEMPORAL_AUC_DROP_WATCH,
            "temporal_auc_drop_alert": TEMPORAL_AUC_DROP_ALERT,
        },
        "data": {
            "rows_raw": int(len(data["raw_df"])),
            "rows_clean": int(len(clean_df)),
            "rows_train": int(len(data["train_idx"])),
            "rows_validation": int(len(data["val_idx"])),
            "rows_test": int(len(data["test_idx"])),
            "rows_2017": int(current_mask.sum()),
            "test_roc_auc_reproduced": test_auc,
            "test_roc_auc_metadata": reported_auc,
            "threshold": threshold,
        },
        "calibration": {
            "selected_method": selected_method,
            "selection_rule": "lowest 5-fold out-of-fold Brier on the validation split",
            "cv_brier_on_validation": cv_brier,
            "calibrated_probability_at_raw_threshold": calibrated_at_threshold,
            "test": calibration,
            "artifact_path": str(models_dir / "risk_calibrator.joblib"),
        },
        "drift": {
            "reference": {"partition": "training rows (grouped split)", "rows": int(reference_mask.sum())},
            "current": {"partition": "arrival year 2017", "rows": int(current_mask.sum())},
            "counts": drift_counts,
            "features": drift_rows,
            "score": score_drift,
            "outcome": {
                "reference_cancel_rate": reference_rate,
                "current_cancel_rate": current_rate,
                "change_pp": float((current_rate - reference_rate) * 100),
            },
        },
        "temporal_performance": {
            "temporal_metrics": temporal_metrics,
            "deltas": temporal_vs_test,
        },
        "findings": findings,
        "retraining_triggers": [
            "Any feature PSI >= 0.25 for two consecutive weekly monitoring runs.",
            "2017-style holdout ROC-AUC drop >= 0.04 or recall drop >= 0.05 versus the test baseline.",
            "Calibrated ECE >= 0.05 or mean predicted vs observed gap >= 0.05 on recent resolved bookings.",
            "Alert share (score >= 0.38) drifting by more than 10 percentage points from its reference.",
        ],
    })

    report_path = models_dir / "monitoring_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
                           encoding="utf-8")
    if make_figure:
        _write_monitoring_figure(assets_dir / "production_monitoring.png", calibration,
                                 drift_rows, score_drift)
    return report


if __name__ == "__main__":
    result = run_monitoring()
    print(json.dumps({
        "status": result["status"],
        "selected_calibrator": result["calibration"]["selected_method"],
        "calibration_test": [
            {key: row[key] for key in ["method", "brier", "ece", "log_loss"]}
            for row in result["calibration"]["test"]
        ],
        "drift_counts": result["drift"]["counts"],
        "findings": result["findings"],
    }, indent=2, ensure_ascii=False))
