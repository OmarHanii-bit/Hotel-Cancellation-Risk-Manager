"""Production calibration, drift monitoring, and health reporting."""

from __future__ import annotations

import gc
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, brier_score_loss, f1_score, log_loss,
    precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from src.preprocessing import (
    CATEGORICAL_FEATURES, LEAKAGE_COLUMNS, NUMERIC_FEATURES, TARGET,
    build_model_pipeline, clean_bookings, make_group_key,
)

RANDOM_STATE = 42
DROP_FROM_MODEL = LEAKAGE_COLUMNS + [
    "arrival_date_year", "arrival_date_week_number", "arrival_date_day_of_month",
]

PSI_WATCH, PSI_ALERT = 0.10, 0.25
CALIBRATION_GAP_WATCH, CALIBRATION_GAP_ALERT = 0.02, 0.05
TEMPORAL_AUC_DROP_WATCH, TEMPORAL_AUC_DROP_ALERT = 0.02, 0.04

DRIFT_NUMERIC = NUMERIC_FEATURES[:-2]
DRIFT_CATEGORICAL = CATEGORICAL_FEATURES
CALIBRATION_COLUMNS = [
    "method", "brier", "log_loss", "ece", "roc_auc", "accuracy", "precision",
    "recall", "f1", "mean_predicted", "observed_rate", "calibration_slope",
    "calibration_intercept", "operating_threshold",
]
_THEME = ("#070707", "#121212", "#E8E3D8", "#9A948B", "#C9A86A", "#2A9D8F", "#E76F51")


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def _style_dark_axes(fig, axes) -> None:
    """Apply the shared dark console styling to a matplotlib figure."""
    bg, panel, _, muted, *_ = _THEME
    fig.patch.set_facecolor(bg)
    for ax in axes:
        ax.set_facecolor(panel)
        ax.tick_params(colors=muted, labelsize=9)
        ax.grid(color="#2A2A2A", linewidth=0.7)
        for spine in ax.spines.values():
            spine.set_color("#333333")


def load_modeling_data(data_path: str | Path) -> dict:
    """Rebuild the deterministic grouped 60/20/20 split used by the notebook."""
    raw_df = pd.read_csv(data_path)
    clean_df, _ = clean_bookings(raw_df)
    rows_raw = len(raw_df)
    del raw_df
    X = clean_df.drop(columns=[TARGET, *DROP_FROM_MODEL], errors="ignore").copy()
    y = clean_df[TARGET]
    folds = list(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(
        X, y, groups=make_group_key(X)
    ))
    return {
        "rows_raw": rows_raw, "clean_df": clean_df, "X": X, "y": y,
        "train_idx": np.sort(np.concatenate([folds[i][1] for i in range(3)])),
        "val_idx": np.sort(folds[3][1]),
        "test_idx": np.sort(folds[4][1]),
    }


def _logit1d(probability: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probability, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_platt(probabilities: np.ndarray, y: np.ndarray) -> LogisticRegression:
    """Platt scaling: logistic regression on raw score log-odds."""
    return LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(
        _logit1d(probabilities), np.asarray(y, dtype=int)
    )


def fit_isotonic(probabilities: np.ndarray, y: np.ndarray) -> IsotonicRegression:
    return IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(
        np.asarray(probabilities, dtype=float), np.asarray(y, dtype=int)
    )


def apply_calibrator(artifact: dict, probabilities: np.ndarray, method: str | None = None) -> np.ndarray:
    """Apply a saved calibrator artifact to raw probabilities."""
    method = method or artifact.get("selected_method", "platt")
    probs = np.asarray(probabilities, dtype=float)
    if method == "raw":
        return probs
    if method == "platt":
        return artifact["platt"].predict_proba(_logit1d(probs))[:, 1]
    if method == "isotonic":
        return artifact["isotonic"].predict(probs)
    raise ValueError(f"Unknown calibration method: {method!r}")


def _bin_stats(y_true: np.ndarray, probabilities: np.ndarray, n_bins: int = 10) -> list[dict]:
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.asarray(probabilities, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.clip(np.digitize(p_arr, edges[1:-1], right=False), 0, n_bins - 1)
    rows = []
    for i in range(n_bins):
        mask = bin_ids == i
        count = int(mask.sum())
        rows.append({
            "bin_low": float(edges[i]), "bin_high": float(edges[i + 1]), "count": count,
            "mean_predicted": float(p_arr[mask].mean()) if count else None,
            "observed_rate": float(y_arr[mask].mean()) if count else None,
        })
    return rows


def reliability_curve(y_true: np.ndarray, probabilities: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Binned reliability data for plotting and reporting."""
    return _bin_stats(y_true, probabilities, n_bins)


def _ece_from_bins(rows: list[dict], total: int) -> float:
    if total == 0:
        return float("nan")
    return float(sum(
        (r["count"] / total) * abs(r["observed_rate"] - r["mean_predicted"])
        for r in rows if r["count"]
    ))


def expected_calibration_error(y_true: np.ndarray, probabilities: np.ndarray, n_bins: int = 10) -> float:
    """Equal-width expected calibration error over [0, 1]."""
    return _ece_from_bins(_bin_stats(y_true, probabilities, n_bins), len(probabilities))


def calibration_diagnostics(y_true: np.ndarray, probabilities: np.ndarray, threshold: float, method: str) -> dict:
    """Full metric row for one scoring method at a probability threshold."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(probabilities, dtype=float)
    preds = (p_arr >= threshold).astype(int)
    reliability = reliability_curve(y_arr, p_arr)
    slope_model = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000).fit(_logit1d(p_arr), y_arr)
    return {
        "method": method,
        "operating_threshold": float(threshold),
        "brier": float(brier_score_loss(y_arr, p_arr)),
        "log_loss": float(log_loss(y_arr, np.clip(p_arr, 1e-6, 1 - 1e-6))),
        "ece": _ece_from_bins(reliability, len(y_arr)),
        "roc_auc": float(roc_auc_score(y_arr, p_arr)),
        "accuracy": float(accuracy_score(y_arr, preds)),
        "precision": float(precision_score(y_arr, preds, zero_division=0)),
        "recall": float(recall_score(y_arr, preds, zero_division=0)),
        "f1": float(f1_score(y_arr, preds, zero_division=0)),
        "mean_predicted": float(p_arr.mean()),
        "observed_rate": float(y_arr.mean()),
        "calibration_slope": float(slope_model.coef_[0, 0]),
        "calibration_intercept": float(slope_model.intercept_[0]),
        "reliability": reliability,
    }


def _cv_brier(probabilities: np.ndarray, y: np.ndarray, method: str) -> float:
    probs, y_arr = np.asarray(probabilities, dtype=float), np.asarray(y, dtype=int)
    oof = np.empty(len(probs), dtype=float)
    for fit_i, val_i in StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE).split(probs, y_arr):
        if method == "platt":
            oof[val_i] = fit_platt(probs[fit_i], y_arr[fit_i]).predict_proba(_logit1d(probs[val_i]))[:, 1]
        elif method == "isotonic":
            oof[val_i] = fit_isotonic(probs[fit_i], y_arr[fit_i]).predict(probs[val_i])
        else:
            oof[val_i] = probs[val_i]
    return float(brier_score_loss(y_arr, oof))


def _psi_from_shares(ref_share: np.ndarray, cur_share: np.ndarray, eps: float = 1e-6) -> float:
    ref = np.clip(np.asarray(ref_share, dtype=float), eps, None)
    cur = np.clip(np.asarray(cur_share, dtype=float), eps, None)
    ref, cur = ref / ref.sum(), cur / cur.sum()
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def psi_numeric(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index using reference quantile bins."""
    ref = pd.to_numeric(pd.Series(reference), errors="coerce").dropna().to_numpy(dtype=float)
    cur = pd.to_numeric(pd.Series(current), errors="coerce").dropna().to_numpy(dtype=float)
    if not len(ref) or not len(cur):
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    return _psi_from_shares(ref_counts / ref_counts.sum(), cur_counts / cur_counts.sum())


def psi_categorical(reference: pd.Series, current: pd.Series, top_n: int = 15) -> float:
    """PSI for categorical fields, grouping rare levels into 'Other'."""
    ref = reference.fillna("Unknown").astype(str)
    cur = current.fillna("Unknown").astype(str)
    top = ref.value_counts().head(top_n).index
    ref, cur = ref.where(ref.isin(top), "Other"), cur.where(cur.isin(top), "Other")
    cats = sorted(set(ref.unique()) | set(cur.unique()))
    return _psi_from_shares(
        ref.value_counts(normalize=True).reindex(cats, fill_value=0.0),
        cur.value_counts(normalize=True).reindex(cats, fill_value=0.0),
    )


def psi_status(psi: float) -> str:
    if not np.isfinite(psi):
        return "unknown"
    return "alert" if psi >= PSI_ALERT else "watch" if psi >= PSI_WATCH else "stable"


def covariate_drift(clean_df: pd.DataFrame, reference_mask: np.ndarray, current_mask: np.ndarray) -> list[dict]:
    """Compute feature-level PSI between reference and current partitions."""
    ref_df, cur_df = clean_df.loc[reference_mask], clean_df.loc[current_mask]
    rows = []
    for feat in DRIFT_NUMERIC:
        val = psi_numeric(ref_df[feat].to_numpy(), cur_df[feat].to_numpy())
        rows.append({
            "feature": feat, "kind": "numeric", "psi": val, "status": psi_status(val),
            "reference_mean": float(pd.to_numeric(ref_df[feat], errors="coerce").mean()),
            "current_mean": float(pd.to_numeric(cur_df[feat], errors="coerce").mean()),
        })
    for feat in DRIFT_CATEGORICAL:
        val = psi_categorical(ref_df[feat], cur_df[feat])
        rows.append({
            "feature": feat, "kind": "categorical", "psi": val, "status": psi_status(val),
            "reference_top_share": float(ref_df[feat].fillna("Unknown").astype(str).value_counts(normalize=True).iloc[0]),
            "current_top_share": float(cur_df[feat].fillna("Unknown").astype(str).value_counts(normalize=True).iloc[0]),
        })
    return sorted(rows, key=lambda row: row["psi"], reverse=True)


def _temporal_holdout_metrics(estimator, clean_df: pd.DataFrame, threshold: float) -> tuple[dict, np.ndarray, np.ndarray]:
    train_mask = (clean_df["arrival_date_year"] <= 2016).to_numpy()
    test_mask = (clean_df["arrival_date_year"] == 2017).to_numpy()
    feature_cols = [c for c in clean_df.columns if c not in {TARGET, *DROP_FROM_MODEL}]
    y_train = clean_df.loc[train_mask, TARGET].to_numpy(dtype=int)
    y_test = clean_df.loc[test_mask, TARGET].to_numpy(dtype=int)
    temp_pipe = build_model_pipeline(estimator)
    temp_pipe.fit(clean_df.loc[train_mask, feature_cols], y_train)
    probs = temp_pipe.predict_proba(clean_df.loc[test_mask, feature_cols])[:, 1]
    del temp_pipe
    preds = (probs >= threshold).astype(int)
    metrics = {
        "model": "Temporal holdout (2017)",
        "accuracy": float(accuracy_score(y_test, preds)),
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall": float(recall_score(y_test, preds, zero_division=0)),
        "f1": float(f1_score(y_test, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probs)),
        "brier": float(brier_score_loss(y_test, probs)),
        "threshold": float(threshold), "rows": int(len(y_test)),
        "observed_cancel_rate": float(y_test.mean()),
    }
    return metrics, y_test, probs


def _write_monitoring_figure(path: Path, calibration: list[dict], drift_rows: list[dict], score_drift: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bg, panel, text, muted, gold, teal, coral = _THEME
    colors = {"raw": muted, "platt": gold, "isotonic": teal}
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0))
    _style_dark_axes(fig, axes)

    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#555555", linewidth=1, label="Perfect calibration")
    for row in calibration:
        pts = [p for p in row["reliability"] if p["count"] > 0]
        axes[0].plot(
            [p["mean_predicted"] for p in pts], [p["observed_rate"] for p in pts],
            marker="o", markersize=4, linewidth=2, color=colors.get(row["method"], "#FFFFFF"),
            label=f"{row['method'].title()} (Brier {row['brier']:.4f}, ECE {row['ece']:.3f})",
        )
    axes[0].set(xlim=(0, 1), ylim=(0, 1))
    axes[0].set_xlabel("Mean predicted risk", color=text)
    axes[0].set_ylabel("Observed cancellation rate", color=text)
    axes[0].set_title("Test-set reliability after calibration", color=text, loc="left", fontweight="bold")
    axes[0].legend(facecolor=panel, edgecolor="#333333", labelcolor=text, fontsize=8, loc="upper left").get_frame().set_alpha(0.9)

    top = list(reversed(drift_rows[:12]))
    status_color = {"stable": teal, "watch": gold, "alert": coral, "unknown": muted}
    axes[1].barh([r["feature"] for r in top], [r["psi"] for r in top],
                 color=[status_color.get(r["status"], muted) for r in top], height=0.68)
    for level, color, label in [(PSI_WATCH, gold, " watch"), (PSI_ALERT, coral, " alert")]:
        axes[1].axvline(level, color=color, linestyle=":", linewidth=1.2)
        axes[1].text(level, len(top) - 0.3, label, color=color, fontsize=8)
    axes[1].set_xlabel("PSI (training 2015-2016 vs 2017 holdout)", color=text)
    axes[1].set_title("Covariate drift by feature", color=text, loc="left", fontweight="bold")
    axes[1].tick_params(axis="y", labelsize=9)

    fig.suptitle(
        f"Production monitoring  |  score PSI {score_drift['psi']:.3f} ({score_drift['status']})  |  "
        f"cancellation rate {score_drift['raw_rate_change_pp']:+.1f} pp vs training",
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
    """Fit calibrators on validation, assess drift vs 2017, and save report artifacts."""
    models_dir, assets_dir = Path(models_dir), Path(assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)

    metadata = json.loads((models_dir / "model_metadata.json").read_text(encoding="utf-8"))
    pipeline = joblib.load(models_dir / "hotel_cancellation_pipeline.joblib")
    pipeline.set_params(model__n_jobs=-1)
    threshold = float(metadata.get("model", {}).get("threshold", 0.38))

    data = load_modeling_data(data_path)
    X, y, clean_df = data["X"], data["y"], data["clean_df"]
    val_probs = pipeline.predict_proba(X.iloc[data["val_idx"]])[:, 1]
    test_probs = pipeline.predict_proba(X.iloc[data["test_idx"]])[:, 1]
    y_val = y.iloc[data["val_idx"]].to_numpy(dtype=int)
    y_test = y.iloc[data["test_idx"]].to_numpy(dtype=int)

    test_auc = float(roc_auc_score(y_test, test_probs))
    reported_auc = float(metadata.get("final_test_metrics", {}).get("roc_auc", test_auc))
    if abs(test_auc - reported_auc) > 1e-6:
        raise RuntimeError(f"Reproduced test ROC-AUC {test_auc:.6f} differs from metadata {reported_auc:.6f}.")

    cv_brier = {m: _cv_brier(val_probs, y_val, m) for m in ("raw", "platt", "isotonic")}
    selected = min(cv_brier, key=cv_brier.get)
    platt, isotonic = fit_platt(val_probs, y_val), fit_isotonic(val_probs, y_val)
    cal_at_thr = {
        "platt": float(platt.predict_proba(_logit1d(np.array([threshold])))[0, 1]),
        "isotonic": float(isotonic.predict(np.array([threshold]))[0]),
    }
    artifact = {
        "selected_method": selected, "cv_brier_on_validation": cv_brier,
        "raw_threshold": threshold, "calibrated_probability_at_raw_threshold": cal_at_thr,
        "fit_partition": "validation (23,712 rows, grouped split seed 42)",
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "platt": platt, "isotonic": isotonic,
    }
    joblib.dump(artifact, models_dir / "risk_calibrator.joblib", compress=("lzma", 6))

    prob_sets = {"raw": test_probs, "platt": apply_calibrator(artifact, test_probs, "platt"),
                 "isotonic": apply_calibrator(artifact, test_probs, "isotonic")}
    thr_map = {"raw": threshold, **cal_at_thr}
    calibration = [calibration_diagnostics(y_test, prob_sets[m], thr_map[m], m) for m in ("raw", "platt", "isotonic")]

    ref_mask = np.zeros(len(clean_df), dtype=bool)
    ref_mask[data["train_idx"]] = True
    cur_mask = (clean_df["arrival_date_year"] == 2017).to_numpy()
    drift_rows = covariate_drift(clean_df, ref_mask, cur_mask)

    cur_probs = pipeline.predict_proba(X.iloc[np.flatnonzero(cur_mask)])[:, 1]
    score_psi = psi_numeric(val_probs, cur_probs)
    ref_rate, cur_rate = float(clean_df.loc[ref_mask, TARGET].mean()), float(clean_df.loc[cur_mask, TARGET].mean())
    score_drift = {
        "psi": score_psi, "status": psi_status(score_psi),
        "reference_partition": "training rows (2015-2016 and 2017 mix, random grouped split)",
        "current_partition": f"2017 arrival rows (n={int(cur_mask.sum())})",
        "reference_mean_score": float(val_probs.mean()), "current_mean_score": float(cur_probs.mean()),
        "reference_alert_share": float((val_probs >= threshold).mean()),
        "current_alert_share": float((cur_probs >= threshold).mean()),
        "reference_cancel_rate": ref_rate, "current_cancel_rate": cur_rate,
        "raw_rate_change_pp": float((cur_rate - ref_rate) * 100),
    }

    rows_raw = data["rows_raw"]
    split_rows = {k: len(data[f"{k}_idx"]) for k in ("train", "val", "test")}
    temporal_estimator = clone(pipeline.named_steps["model"])
    del pipeline, data, X, y
    gc.collect()
    temporal_metrics, temporal_y, temporal_probs = _temporal_holdout_metrics(temporal_estimator, clean_df, threshold)
    rep_temp_auc = float(metadata.get("temporal_metrics", {}).get("roc_auc", np.nan))
    if np.isfinite(rep_temp_auc) and abs(temporal_metrics["roc_auc"] - rep_temp_auc) > 1e-4:
        raise RuntimeError(f"Reproduced temporal ROC-AUC {temporal_metrics['roc_auc']:.6f} differs from metadata {rep_temp_auc:.6f}.")

    ftm = metadata["final_test_metrics"]
    temporal_vs_test = {
        "roc_auc_test": test_auc, "roc_auc_temporal": temporal_metrics["roc_auc"],
        "roc_auc_drop": float(test_auc - temporal_metrics["roc_auc"]),
        "accuracy_drop": float(ftm["accuracy"] - temporal_metrics["accuracy"]),
        "recall_drop": float(ftm["recall"] - temporal_metrics["recall"]),
        "f1_drop": float(ftm["f1"] - temporal_metrics["f1"]),
        "brier_increase": float(temporal_metrics["brier"] - ftm["brier"]),
        "temporal_calibration": calibration_diagnostics(temporal_y, temporal_probs, threshold, "temporal_raw"),
    }

    chosen = next(r for r in calibration if r["method"] == selected)
    cal_gap = abs(chosen["mean_predicted"] - chosen["observed_rate"])
    drift_counts = {s: sum(r["status"] == s for r in drift_rows) for s in ("alert", "watch", "stable", "unknown")}
    findings = []
    if drift_counts["alert"]:
        top = ", ".join([r["feature"] for r in drift_rows if r["status"] == "alert"][:8])
        findings.append({"level": "alert", "area": "covariate_drift",
                         "message": f"{drift_counts['alert']} features exceed PSI {PSI_ALERT:.2f}: {top}."})
    if drift_counts["watch"]:
        findings.append({"level": "watch", "area": "covariate_drift",
                         "message": f"{drift_counts['watch']} features are in the PSI watch band ({PSI_WATCH:.2f}-{PSI_ALERT:.2f})."})
    auc_drop = temporal_vs_test["roc_auc_drop"]
    if auc_drop >= TEMPORAL_AUC_DROP_ALERT:
        findings.append({"level": "alert", "area": "temporal_performance",
                         "message": f"2017 ROC-AUC is {auc_drop:.4f} below the random test estimate; recalibration/retraining review is triggered."})
    elif auc_drop >= TEMPORAL_AUC_DROP_WATCH:
        findings.append({"level": "watch", "area": "temporal_performance",
                         "message": f"2017 ROC-AUC is {auc_drop:.4f} below the random test estimate."})
    if cal_gap >= CALIBRATION_GAP_WATCH:
        findings.append({"level": "alert" if cal_gap >= CALIBRATION_GAP_ALERT else "watch", "area": "calibration",
                         "message": f"Mean predicted risk and observed rate differ by {cal_gap:.3f}."})
    if score_drift["status"] in {"alert", "watch"}:
        findings.append({"level": score_drift["status"], "area": "score_drift",
                         "message": f"Score PSI between validation and 2017 is {score_psi:.3f}."})

    severity = {"stable": 0, "watch": 1, "alert": 2}
    overall = max((f["level"] for f in findings), key=lambda lv: severity.get(lv, 0), default="stable")

    report = _json_safe({
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": overall,
        "thresholds": {
            "psi_watch": PSI_WATCH, "psi_alert": PSI_ALERT,
            "calibration_gap_watch": CALIBRATION_GAP_WATCH, "calibration_gap_alert": CALIBRATION_GAP_ALERT,
            "temporal_auc_drop_watch": TEMPORAL_AUC_DROP_WATCH, "temporal_auc_drop_alert": TEMPORAL_AUC_DROP_ALERT,
        },
        "data": {
            "rows_raw": rows_raw, "rows_clean": len(clean_df),
            "rows_train": split_rows["train"], "rows_validation": split_rows["val"],
            "rows_test": split_rows["test"], "rows_2017": int(cur_mask.sum()),
            "test_roc_auc_reproduced": test_auc, "test_roc_auc_metadata": reported_auc,
            "threshold": threshold,
        },
        "calibration": {
            "selected_method": selected,
            "selection_rule": "lowest 5-fold out-of-fold Brier on the validation split",
            "cv_brier_on_validation": cv_brier,
            "calibrated_probability_at_raw_threshold": cal_at_thr,
            "test": calibration, "artifact_path": str(models_dir / "risk_calibrator.joblib"),
        },
        "drift": {
            "reference": {"partition": "training rows (grouped split)", "rows": int(ref_mask.sum())},
            "current": {"partition": "arrival year 2017", "rows": int(cur_mask.sum())},
            "counts": drift_counts, "features": drift_rows, "score": score_drift,
            "outcome": {"reference_cancel_rate": ref_rate, "current_cancel_rate": cur_rate,
                        "change_pp": float((cur_rate - ref_rate) * 100)},
        },
        "temporal_performance": {"temporal_metrics": temporal_metrics, "deltas": temporal_vs_test},
        "findings": findings,
        "retraining_triggers": [
            "Any feature PSI >= 0.25 for two consecutive weekly monitoring runs.",
            "2017-style holdout ROC-AUC drop >= 0.04 or recall drop >= 0.05 versus the test baseline.",
            "Calibrated ECE >= 0.05 or mean predicted vs observed gap >= 0.05 on recent resolved bookings.",
            "Alert share (score >= 0.38) drifting by more than 10 percentage points from its reference.",
        ],
    })
    (models_dir / "monitoring_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    if make_figure:
        _write_monitoring_figure(assets_dir / "production_monitoring.png", calibration, drift_rows, score_drift)
    return report


if __name__ == "__main__":
    res = run_monitoring()
    print(json.dumps({
        "status": res["status"], "selected_calibrator": res["calibration"]["selected_method"],
        "calibration_test": [{k: r[k] for k in ("method", "brier", "ece", "log_loss")} for r in res["calibration"]["test"]],
        "drift_counts": res["drift"]["counts"], "findings": res["findings"],
    }, indent=2, ensure_ascii=False))
