"""Randomized replay experiment and power analysis for outreach targeting.

The Hotel Booking Demand dataset is historical, so it cannot contain a live
guest-traffic A/B test. What it *can* support is a rigorous offline randomized
replay: allocate a fixed contact budget with the saved model ranking versus
random allocation, measure how many cancellations each policy captures, and
quantify the uncertainty with Monte Carlo random allocation and bootstrap
resampling. The module also computes the sample size for a future two-arm live
pilot, which is documented in docs/LIVE_PILOT_PROTOCOL.md.

No synthetic rows or invented treatment effects are used.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import roc_auc_score

from src.monitoring import _json_safe, load_modeling_data

RANDOM_STATE = 42
PRIMARY_BUDGET = 0.20
BUDGETS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
N_RANDOM_REPLAYS = 5000
N_BOOTSTRAP = 2000


def _capture_at_budget(order: np.ndarray, y: np.ndarray, budget: float) -> dict:
    total_canceled = int(y.sum())
    n_contact = int(ceil(budget * len(y)))
    captured = int(y[order[:n_contact]].sum())
    return {
        "budget": budget,
        "bookings_contacted": n_contact,
        "cancellations_captured": captured,
        "capture_rate": captured / total_canceled if total_canceled else float("nan"),
        "precision": captured / n_contact if n_contact else float("nan"),
        "lift_vs_random": (captured / total_canceled) / budget if total_canceled else float("nan"),
    }


def randomized_replay(y_test: np.ndarray, probabilities: np.ndarray,
                      budgets: list[float] = BUDGETS,
                      n_random: int = N_RANDOM_REPLAYS,
                      seed: int = RANDOM_STATE) -> tuple[list[dict], dict]:
    """Compare model-ranked contact allocation with random allocation.

    Random allocation is simulated ``n_random`` times by drawing a fixed-size
    contact list uniformly without replacement (hypergeometric draws).
    """
    y_test = np.asarray(y_test, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    total_canceled = int(y_test.sum())
    n = len(y_test)
    model_order = np.argsort(-probabilities)
    rng = np.random.default_rng(seed)

    rows = []
    for budget in budgets:
        model_row = _capture_at_budget(model_order, y_test, budget)
        n_contact = model_row["bookings_contacted"]
        random_draws = rng.hypergeometric(total_canceled, n - total_canceled, n_contact,
                                          size=n_random)
        random_capture = random_draws / total_canceled
        model_row.update({
            "random_mean_capture_rate": float(random_capture.mean()),
            "random_ci_low": float(np.percentile(random_capture, 2.5)),
            "random_ci_high": float(np.percentile(random_capture, 97.5)),
            "incremental_cancellations_vs_random_mean": float(
                model_row["cancellations_captured"] - random_draws.mean()
            ),
            "random_replay_p_value": float((np.sum(random_draws >= model_row["cancellations_captured"]) + 1)
                                           / (n_random + 1)),
            "random_draws": random_draws,
        })
        rows.append(model_row)

    # Bootstrap the model's primary-budget capture rate (resample test bookings).
    primary = next(row for row in rows if np.isclose(row["budget"], PRIMARY_BUDGET))
    boot_captures = []
    for _ in range(N_BOOTSTRAP):
        sample_idx = rng.integers(0, n, n)
        y_boot = y_test[sample_idx]
        p_boot = probabilities[sample_idx]
        order_boot = np.argsort(-p_boot)
        n_contact = primary["bookings_contacted"]
        captured = y_boot[order_boot[:n_contact]].sum()
        boot_captures.append(captured / y_boot.sum())
    boot_captures = np.array(boot_captures)
    primary_summary = {
        "budget": PRIMARY_BUDGET,
        "bookings_contacted": primary["bookings_contacted"],
        "total_cancellations": total_canceled,
        "model_cancellations_captured": primary["cancellations_captured"],
        "model_capture_rate": primary["capture_rate"],
        "model_bootstrap_ci_low": float(np.percentile(boot_captures, 2.5)),
        "model_bootstrap_ci_high": float(np.percentile(boot_captures, 97.5)),
        "random_expected_capture_rate": float(primary["random_mean_capture_rate"]),
        "random_95_interval_low": float(primary["random_ci_low"]),
        "random_95_interval_high": float(primary["random_ci_high"]),
        "absolute_lift_pp": float((primary["capture_rate"] - primary["random_mean_capture_rate"]) * 100),
        "incremental_cancellations_vs_random_mean": float(
            primary["incremental_cancellations_vs_random_mean"]
        ),
        "random_replay_p_value": primary["random_replay_p_value"],
        "random_replays": n_random,
        "bootstrap_resamples": N_BOOTSTRAP,
    }
    return rows, primary_summary


def two_proportion_sample_size(p_baseline: float, absolute_delta: float,
                               alpha: float = 0.05, power: float = 0.80) -> dict:
    """Per-arm sample size for a two-sided two-proportion z-test."""
    p1 = float(p_baseline)
    p2 = float(p_baseline - absolute_delta)
    if not (0 < p2 < p1 < 1) or absolute_delta <= 0:
        raise ValueError("absolute_delta must be positive and leave p2 in (0, p1).")
    z_alpha = float(norm.ppf(1 - alpha / 2))
    z_beta = float(norm.ppf(power))
    numerator = (
        z_alpha * np.sqrt(2 * p1 * (1 - p1))
        + z_beta * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    ) ** 2
    n_per_arm = int(ceil(numerator / absolute_delta ** 2))
    return {
        "baseline_cancel_rate": p1,
        "target_cancel_rate": p2,
        "absolute_reduction_pp": absolute_delta * 100,
        "relative_reduction_pct": absolute_delta / p1 * 100,
        "alpha": alpha,
        "power": power,
        "bookings_per_arm": n_per_arm,
        "total_bookings": 2 * n_per_arm,
    }


def achieved_power(p_baseline: float, absolute_delta: float, n_per_arm: int,
                   alpha: float = 0.05) -> float:
    """Power of a two-sided two-proportion test at a fixed per-arm sample size."""
    p1 = float(p_baseline)
    p2 = float(p_baseline - absolute_delta)
    z_alpha = float(norm.ppf(1 - alpha / 2))
    se_null = np.sqrt(2 * p1 * (1 - p1) / n_per_arm)
    se_alt = np.sqrt((p1 * (1 - p1) + p2 * (1 - p2)) / n_per_arm)
    return float(norm.cdf((absolute_delta - z_alpha * se_null) / se_alt))


def _write_experiment_figure(path: Path, rows: list[dict], primary: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bg, panel, text, muted, gold, teal, coral = (
        "#070707", "#121212", "#E8E3D8", "#9A948B", "#C9A86A", "#2A9D8F", "#E76F51"
    )
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), facecolor=bg)
    for ax in axes:
        ax.set_facecolor(panel)
        ax.tick_params(colors=muted, labelsize=9)
        ax.grid(color="#2A2A2A", linewidth=0.7)
        for spine in ax.spines.values():
            spine.set_color("#333333")

    ax = axes[0]
    budgets = [f"{int(round(row['budget'] * 100))}%" for row in rows]
    model_rates = [row["capture_rate"] * 100 for row in rows]
    random_rates = [row["random_mean_capture_rate"] * 100 for row in rows]
    x = np.arange(len(rows))
    ax.plot(x, model_rates, marker="o", color=gold, linewidth=2.4, label="Model-ranked outreach")
    ax.plot(x, random_rates, marker="s", color=muted, linewidth=1.8, linestyle="--",
            label="Random outreach (replay mean)")
    ax.fill_between(x,
                    [row["random_ci_low"] * 100 for row in rows],
                    [row["random_ci_high"] * 100 for row in rows],
                    color=muted, alpha=0.18, linewidth=0)
    ax.set_xticks(x, budgets)
    ax.set_xlabel("Share of test bookings contacted", color=text)
    ax.set_ylabel("Share of cancellations captured", color=text)
    ax.set_title("Randomized replay: cancellations captured", color=text, loc="left",
                 fontweight="bold")
    legend = ax.legend(facecolor=panel, edgecolor="#333333", labelcolor=text, fontsize=8,
                       loc="lower right")
    legend.get_frame().set_alpha(0.9)

    ax = axes[1]
    labels = ["Model-ranked", "Random (replay)"]
    values = [primary["model_capture_rate"] * 100, primary["random_expected_capture_rate"] * 100]
    errors = [
        [values[0] - primary["model_bootstrap_ci_low"] * 100,
         primary["model_bootstrap_ci_high"] * 100 - values[0]],
        [values[1] - primary["random_95_interval_low"] * 100,
         primary["random_95_interval_high"] * 100 - values[1]],
    ]
    ax.bar(labels, values, color=[gold, muted], width=0.55, yerr=errors,
           capsize=6, error_kw={"ecolor": text, "elinewidth": 1.2})
    for index, value in enumerate(values):
        ax.text(index, value + 1.5, f"{value:.1f}%", ha="center", color=text,
                fontsize=11, fontweight="bold")
    ax.set_ylim(0, 70)
    ax.set_ylabel("Cancellations captured at 20% contact budget (%)", color=text)
    ax.set_title("Primary budget: +%.1f pp vs random" % primary["absolute_lift_pp"],
                 color=text, loc="left", fontweight="bold")

    fig.suptitle(
        "Offline randomized replay on the untouched test set (not live guest traffic)",
        color=text, fontsize=11, x=0.01, ha="left",
    )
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
    """Run the randomized replay experiment and write report + figure."""
    data_path = Path(data_path)
    models_dir = Path(models_dir)
    reports_dir = Path(reports_dir)
    assets_dir = Path(assets_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    metadata = json.loads((models_dir / "model_metadata.json").read_text(encoding="utf-8"))
    pipeline = joblib.load(models_dir / "hotel_cancellation_pipeline.joblib")
    pipeline.set_params(model__n_jobs=-1)
    data = load_modeling_data(data_path)
    X_test = data["X"].iloc[data["test_idx"]]
    y_test = data["y"].iloc[data["test_idx"]].to_numpy(dtype=int)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    test_auc = float(roc_auc_score(y_test, probabilities))
    reported_auc = float(metadata.get("final_test_metrics", {}).get("roc_auc", test_auc))
    if abs(test_auc - reported_auc) > 1e-6:
        raise RuntimeError(
            f"Test ROC-AUC {test_auc:.6f} differs from metadata {reported_auc:.6f}."
        )

    rows, primary = randomized_replay(y_test, probabilities)
    # Strip the raw random draws from the serializable table.
    public_rows = [
        {key: value for key, value in row.items()} for row in rows
    ]
    for row in public_rows:
        row.pop("random_draws", None)

    baseline = float(y_test.mean())
    power_table = [
        two_proportion_sample_size(baseline, delta) for delta in [0.01, 0.02, 0.03, 0.05]
    ]
    n_contacts = primary["bookings_contacted"]
    fixed_n_power = [
        {
            "absolute_reduction_pp": delta * 100,
            "n_per_arm": n_contacts,
            "power_at_budget_contact_count": achieved_power(baseline, delta, n_contacts),
        }
        for delta in [0.01, 0.02, 0.03, 0.05]
    ]

    report = _json_safe({
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_type": "offline randomized replay on untouched test set; not live guest traffic",
        "design": {
            "population": "untouched 20% test split (23,715 bookings)",
            "policy_a": "model-ranked outreach: contact the highest-scoring bookings up to the budget",
            "policy_b": "random outreach: uniform random contact list of the same size",
            "outcome": "share of test-set cancellations among contacted bookings",
            "random_replays": N_RANDOM_REPLAYS,
            "bootstrap_resamples": N_BOOTSTRAP,
            "seed": RANDOM_STATE,
            "test_roc_auc_reproduced": test_auc,
            "observed_test_cancel_rate": baseline,
        },
        "budgets": public_rows,
        "primary": primary,
        "power_analysis": {
            "baseline_cancel_rate": baseline,
            "design": "two-arm 1:1 randomized live pilot, two-sided two-proportion z-test, alpha 0.05, power 0.80",
            "sample_size_table": power_table,
            "power_at_current_test_contact_count": fixed_n_power,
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

    report_path = reports_dir / "experiment_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
                           encoding="utf-8")
    if make_figure:
        _write_experiment_figure(assets_dir / "experiment_replay.png", rows, primary)
    return report


if __name__ == "__main__":
    result = run_experiment()
    print(json.dumps({
        "primary": result["primary"],
        "budgets": [
            {key: row[key] for key in ["budget", "capture_rate", "random_mean_capture_rate", "lift_vs_random"]}
            for row in result["budgets"]
        ],
    }, indent=2, ensure_ascii=False))
