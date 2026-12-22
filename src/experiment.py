"""Offline randomized replay experiment and power analysis for outreach targeting."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from math import ceil
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from src.monitoring import _THEME, _json_safe, _style_dark_axes, load_modeling_data

RANDOM_STATE = 42
PRIMARY_BUDGET = 0.20
BUDGETS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
N_RANDOM_REPLAYS = 5000
N_BOOTSTRAP = 2000


def _capture_at_budget(order: np.ndarray, y: np.ndarray, budget: float) -> dict:
    total = int(y.sum())
    n_contact = int(ceil(budget * len(y)))
    captured = int(y[order[:n_contact]].sum())
    return {
        "budget": budget, "bookings_contacted": n_contact, "cancellations_captured": captured,
        "capture_rate": captured / total if total else float("nan"),
        "precision": captured / n_contact if n_contact else float("nan"),
        "lift_vs_random": (captured / total) / budget if total else float("nan"),
    }


def randomized_replay(
    y_test: np.ndarray,
    probabilities: np.ndarray,
    budgets: list[float] = BUDGETS,
    n_random: int = N_RANDOM_REPLAYS,
    seed: int = RANDOM_STATE,
) -> tuple[list[dict], dict]:
    """Compare model-ranked outreach against uniform random allocation (hypergeometric)."""
    y = np.asarray(y_test, dtype=int)
    probs = np.asarray(probabilities, dtype=float)
    total, n = int(y.sum()), len(y)
    order = np.argsort(-probs)
    rng = np.random.default_rng(seed)

    rows = []
    for budget in budgets:
        row = _capture_at_budget(order, y, budget)
        draws = rng.hypergeometric(total, n - total, row["bookings_contacted"], size=n_random)
        cap = draws / total
        row.update({
            "random_mean_capture_rate": float(cap.mean()),
            "random_ci_low": float(np.percentile(cap, 2.5)),
            "random_ci_high": float(np.percentile(cap, 97.5)),
            "incremental_cancellations_vs_random_mean": float(row["cancellations_captured"] - draws.mean()),
            "random_replay_p_value": float((np.sum(draws >= row["cancellations_captured"]) + 1) / (n_random + 1)),
            "random_draws": draws,
        })
        rows.append(row)

    primary = next(r for r in rows if np.isclose(r["budget"], PRIMARY_BUDGET))
    k = primary["bookings_contacted"]
    boot = np.empty(N_BOOTSTRAP, dtype=float)
    for i in range(N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        yb, pb = y[idx], probs[idx]
        boot[i] = yb[np.argsort(-pb)[:k]].sum() / yb.sum()

    summary = {
        "budget": PRIMARY_BUDGET, "bookings_contacted": k, "total_cancellations": total,
        "model_cancellations_captured": primary["cancellations_captured"],
        "model_capture_rate": primary["capture_rate"],
        "model_bootstrap_ci_low": float(np.percentile(boot, 2.5)),
        "model_bootstrap_ci_high": float(np.percentile(boot, 97.5)),
        "random_expected_capture_rate": primary["random_mean_capture_rate"],
        "random_95_interval_low": primary["random_ci_low"],
        "random_95_interval_high": primary["random_ci_high"],
        "absolute_lift_pp": float((primary["capture_rate"] - primary["random_mean_capture_rate"]) * 100),
        "incremental_cancellations_vs_random_mean": primary["incremental_cancellations_vs_random_mean"],
        "random_replay_p_value": primary["random_replay_p_value"],
        "random_replays": n_random, "bootstrap_resamples": N_BOOTSTRAP,
    }
    return rows, summary


def two_proportion_sample_size(p_baseline: float, absolute_delta: float, alpha: float = 0.05, power: float = 0.80) -> dict:
    """Per-arm sample size for a two-sided two-proportion z-test."""
    p1, p2 = float(p_baseline), float(p_baseline - absolute_delta)
    if not (0 < p2 < p1 < 1) or absolute_delta <= 0:
        raise ValueError("absolute_delta must be positive and leave p2 in (0, p1).")
    za, zb = float(norm.ppf(1 - alpha / 2)), float(norm.ppf(power))
    n_arm = int(ceil((za * np.sqrt(2 * p1 * (1 - p1)) + zb * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2 / absolute_delta ** 2))
    return {
        "baseline_cancel_rate": p1, "target_cancel_rate": p2,
        "absolute_reduction_pp": absolute_delta * 100,
        "relative_reduction_pct": absolute_delta / p1 * 100,
        "alpha": alpha, "power": power, "bookings_per_arm": n_arm, "total_bookings": 2 * n_arm,
    }


def achieved_power(p_baseline: float, absolute_delta: float, n_per_arm: int, alpha: float = 0.05) -> float:
    """Achieved power of a two-sided two-proportion z-test for a fixed arm size."""
    p1, p2 = float(p_baseline), float(p_baseline - absolute_delta)
    se_null = np.sqrt(2 * p1 * (1 - p1) / n_per_arm)
    se_alt = np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / n_per_arm)
    return float(norm.cdf((absolute_delta - norm.ppf(1 - alpha / 2) * se_null) / se_alt))


def _write_experiment_figure(path: Path, rows: list[dict], primary: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bg, panel, text, muted, gold, *_ = _THEME
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    _style_dark_axes(fig, axes)

    x = np.arange(len(rows))
    axes[0].plot(x, [r["capture_rate"] * 100 for r in rows], marker="o", color=gold, linewidth=2.4, label="Model-ranked outreach")
    axes[0].plot(x, [r["random_mean_capture_rate"] * 100 for r in rows], marker="s", color=muted, linewidth=1.8, linestyle="--", label="Random outreach (replay mean)")
    axes[0].fill_between(x, [r["random_ci_low"] * 100 for r in rows], [r["random_ci_high"] * 100 for r in rows], color=muted, alpha=0.18, linewidth=0)
    axes[0].set_xticks(x, [f"{int(round(r['budget'] * 100))}%" for r in rows])
    axes[0].set_xlabel("Share of test bookings contacted", color=text)
    axes[0].set_ylabel("Share of cancellations captured", color=text)
    axes[0].set_title("Randomized replay: cancellations captured", color=text, loc="left", fontweight="bold")
    axes[0].legend(facecolor=panel, edgecolor="#333333", labelcolor=text, fontsize=8, loc="lower right").get_frame().set_alpha(0.9)

    vals = [primary["model_capture_rate"] * 100, primary["random_expected_capture_rate"] * 100]
    errs = [
        [vals[0] - primary["model_bootstrap_ci_low"] * 100, primary["model_bootstrap_ci_high"] * 100 - vals[0]],
        [vals[1] - primary["random_95_interval_low"] * 100, primary["random_95_interval_high"] * 100 - vals[1]],
    ]
    axes[1].bar(["Model-ranked", "Random (replay)"], vals, color=[gold, muted], width=0.55, yerr=errs, capsize=6, error_kw={"ecolor": text, "elinewidth": 1.2})
    for i, v in enumerate(vals):
        axes[1].text(i, v + 1.5, f"{v:.1f}%", ha="center", color=text, fontsize=11, fontweight="bold")
    axes[1].set_ylim(0, 70)
    axes[1].set_ylabel("Cancellations captured at 20% contact budget (%)", color=text)
    axes[1].set_title(f"Primary budget: +{primary['absolute_lift_pp']:.1f} pp vs random", color=text, loc="left", fontweight="bold")

    fig.suptitle("Offline randomized replay on the untouched test set (not live guest traffic)", color=text, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(path, dpi=160, facecolor=bg)
    plt.close(fig)


def run_experiment(
    data_path: str | Path = "data/hotel_bookings.csv",
    models_dir: str | Path = "models",
    reports_dir: str | Path = "reports",
    assets_dir: str | Path = "assets",
    make_figure: bool = True,
) -> dict:
    """Execute the randomized replay experiment and write JSON report + figure."""
    models_dir, reports_dir, assets_dir = Path(models_dir), Path(reports_dir), Path(assets_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    metadata = json.loads((models_dir / "model_metadata.json").read_text(encoding="utf-8"))
    data = load_modeling_data(data_path)
    test_idx = data["test_idx"]
    y_test = data["y"].iloc[test_idx].to_numpy(dtype=int)
    X_test = data["X"].iloc[test_idx].copy()
    del data
    pipeline = joblib.load(models_dir / "hotel_cancellation_pipeline.joblib")
    pipeline.set_params(model__n_jobs=-1)
    probs = pipeline.predict_proba(X_test)[:, 1]

    test_auc = float(roc_auc_score(y_test, probs))
    reported_auc = float(metadata.get("final_test_metrics", {}).get("roc_auc", test_auc))
    if abs(test_auc - reported_auc) > 1e-6:
        raise RuntimeError(f"Test ROC-AUC {test_auc:.6f} differs from metadata {reported_auc:.6f}.")
    del pipeline, X_test

    rows, primary = randomized_replay(y_test, probs)
    public_rows = [{k: v for k, v in r.items() if k != "random_draws"} for r in rows]
    baseline = float(y_test.mean())
    deltas = (0.01, 0.02, 0.03, 0.05)

    report = _json_safe({
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_type": "offline randomized replay on untouched test set; not live guest traffic",
        "design": {
            "population": f"untouched 20% test split ({len(y_test):,} bookings)",
            "policy_a": "model-ranked outreach: contact the highest-scoring bookings up to the budget",
            "policy_b": "random outreach: uniform random contact list of the same size",
            "outcome": "share of test-set cancellations among contacted bookings",
            "random_replays": N_RANDOM_REPLAYS, "bootstrap_resamples": N_BOOTSTRAP,
            "seed": RANDOM_STATE, "test_roc_auc_reproduced": test_auc,
            "observed_test_cancel_rate": baseline,
        },
        "budgets": public_rows, "primary": primary,
        "power_analysis": {
            "baseline_cancel_rate": baseline,
            "design": "two-arm 1:1 randomized live pilot, two-sided two-proportion z-test, alpha 0.05, power 0.80",
            "sample_size_table": [two_proportion_sample_size(baseline, d) for d in deltas],
            "power_at_current_test_contact_count": [
                {"absolute_reduction_pp": d * 100, "n_per_arm": primary["bookings_contacted"],
                 "power_at_budget_contact_count": achieved_power(baseline, d, primary["bookings_contacted"])}
                for d in deltas
            ],
        },
        "live_pilot": {
            "status": "protocol ready; requires a hotel partner to run live guest traffic",
            "protocol_doc": "docs/LIVE_PILOT_PROTOCOL.md",
            "primary_endpoint": "cancellation rate (intention-to-treat)",
            "secondary_endpoints": [
                "cancellations captured per 100 outreach contacts",
                "retention/conversion rate after contact",
                "contact cost per retained booking",
            ],
            "guardrails": [
                "No denial of service, punitive pricing, or automated cancellation decisions.",
                "Human agents place all outreach; scripts are approved by hotel management.",
                "Log every score, contact, outcome, and timestamp for audit and drift monitoring.",
            ],
        },
        "limitations": [
            "The replay measures targeting efficiency, not the causal retention uplift of outreach.",
            "The dataset is historical (2015-2017) and contains no intervention or contact-cost data.",
            "A live pilot must measure retention uplift directly before claiming business impact.",
        ],
    })
    (reports_dir / "experiment_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    if make_figure:
        _write_experiment_figure(assets_dir / "experiment_replay.png", rows, primary)
    return report


if __name__ == "__main__":
    res = run_experiment()
    print(json.dumps({
        "primary": res["primary"],
        "budgets": [{k: r[k] for k in ("budget", "capture_rate", "random_mean_capture_rate", "lift_vs_random")} for r in res["budgets"]],
    }, indent=2, ensure_ascii=False))
