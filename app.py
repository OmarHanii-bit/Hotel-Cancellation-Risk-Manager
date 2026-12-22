"""Hotel Cancellation Risk Manager — Streamlit dashboard (streamlit run app.py)."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

try:
    import altair as alt
    import joblib
    import numpy as np
    import pandas as pd
    if importlib.util.find_spec("shap") is None:
        raise ModuleNotFoundError("No module named 'shap'", name="shap")
except ModuleNotFoundError as exc:
    st.set_page_config(page_title="Meridian | Setup required", page_icon="◈", layout="wide", initial_sidebar_state="collapsed")
    st.error(f"This Python environment is missing `{exc.name}`. Start Streamlit with the project virtual environment.")
    cmd = r".\.venv\Scripts\python.exe -m streamlit run app.py" if os.name == "nt" else "source .venv/bin/activate && streamlit run app.py"
    st.code(cmd, language="bash")
    st.markdown("Create it and install dependencies first:\n\n```bash\npython -m venv .venv\npip install -r requirements.txt\n```")
    st.stop()

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference import risk_band, score_booking, validate_booking_inputs  # noqa: E402
from src.preprocessing import aggregate_contributions, display_feature_name  # noqa: E402

MODEL_PATH = PROJECT_ROOT / "models" / "hotel_cancellation_pipeline.joblib"
METADATA_PATH = PROJECT_ROOT / "models" / "model_metadata.json"
CALIBRATOR_PATH = PROJECT_ROOT / "models" / "risk_calibrator.joblib"
MONITORING_PATH = PROJECT_ROOT / "models" / "monitoring_report.json"
EXPERIMENT_PATH = PROJECT_ROOT / "reports" / "experiment_report.json"
ASSETS_DIR = PROJECT_ROOT / "assets"
REPOSITORY_URL = "https://github.com/OmarHanii-bit/Hotel-Cancellation-Risk-Manager"
DATASET_URL = "https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand"
GOLD, TEAL, CORAL, SLATE = "#C9A86A", "#2A9D8F", "#E76F51", "#8C9BA8"

st.set_page_config(
    page_title="Meridian | Hotel Cancellation Intelligence",
    page_icon="◈", layout="wide", initial_sidebar_state="expanded",
)

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');
:root { --obsidian:#070707; --panel:#111111; --line:#2A2A2A; --gold:#C9A86A; --gold-soft:#E7D4AC; --cream:#F4F1E8; --muted:#A6A19A; --teal:#2A9D8F; --coral:#E76F51; }
html, body, [class*="css"] { font-family:'DM Sans','Segoe UI',sans-serif; }
.stApp { background: radial-gradient(circle at 88% 2%, rgba(201,168,106,.10), transparent 32rem), radial-gradient(circle at 4% 22%, rgba(42,157,143,.08), transparent 28rem), #070707; }
[data-testid="stHeader"], [data-testid="stToolbar"] { background:transparent; }
[data-testid="stBaseButton-header"], [data-testid="stMainMenuButton"] { display:none; }
footer, #MainMenu { visibility:hidden; }
.block-container { padding-top:2.2rem; padding-bottom:3rem; max-width:1400px; }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#0C0C0C 0%,#070707 100%); border-right:1px solid var(--line); }
[data-testid="stSidebar"] .block-container { padding-top:1.8rem; }
[data-testid="stSidebar"] [role="radiogroup"] label { padding:.55rem .7rem; border-radius:10px; transition:background .2s ease; }
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background:rgba(201,168,106,.08); }
h1, h2, h3 { font-family:'Playfair Display',Georgia,serif; letter-spacing:-.02em; color:var(--cream); }
p, li, label, .stMarkdown { color:#D6D1C9; }
.brand { font-family:'Playfair Display',Georgia,serif; font-size:1.45rem; color:var(--cream); line-height:1.1; margin-bottom:.1rem; }
.brand-sub { color:var(--gold); font-size:.68rem; letter-spacing:.18em; text-transform:uppercase; font-weight:600; }
.sidebar-note { color:var(--muted); font-size:.78rem; line-height:1.5; }
.sidebar-rule { height:1px; background:var(--line); margin:1rem 0; }
.eyebrow { color:var(--gold); font-size:.72rem; letter-spacing:.2em; text-transform:uppercase; font-weight:700; margin-bottom:.4rem; }
.page-title { font-family:'Playfair Display',Georgia,serif; color:var(--cream); font-size:clamp(2rem,3.2vw,3.2rem); line-height:1.05; margin:0; }
.page-subtitle { color:var(--muted); font-size:1rem; max-width:760px; line-height:1.65; margin-top:.65rem; }
.page-head { padding-bottom:1.4rem; border-bottom:1px solid var(--line); margin-bottom:1.6rem; }
.kpi-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:.9rem; margin-bottom:.4rem; }
.kpi-card { background:linear-gradient(145deg,#161616 0%,#0C0C0C 100%); border:1px solid var(--line); border-radius:16px; padding:1.1rem 1.2rem 1rem; min-height:122px; box-shadow:0 14px 38px rgba(0,0,0,.18); }
.kpi-label { color:var(--muted); font-size:.68rem; letter-spacing:.13em; text-transform:uppercase; font-weight:600; }
.kpi-value { color:var(--cream); font-size:clamp(1.55rem,2.5vw,1.9rem); font-weight:700; line-height:1.2; margin-top:.25rem; }
.kpi-foot { color:var(--gold); font-size:.76rem; margin-top:.3rem; }
.panel { background:linear-gradient(145deg,#131313 0%,#0C0C0C 100%); border:1px solid var(--line); border-radius:18px; padding:1.2rem 1.25rem; box-shadow:0 16px 42px rgba(0,0,0,.18); }
.panel-title { color:var(--cream); font-family:'Playfair Display',Georgia,serif; font-size:1.15rem; margin-bottom:.15rem; }
.panel-subtitle { color:var(--muted); font-size:.82rem; margin-bottom:.9rem; }
.insight-card { background:rgba(20,31,51,.72); border:1px solid var(--line); border-radius:14px; padding:1rem 1.1rem; height:100%; }
.insight-number { color:var(--gold); font-size:.68rem; letter-spacing:.15em; text-transform:uppercase; font-weight:700; }
.insight-title { color:var(--cream); font-weight:600; margin:.25rem 0; }
.insight-body { color:var(--muted); font-size:.84rem; line-height:1.55; }
.risk-hero { border-radius:20px; border:1px solid var(--line); background:radial-gradient(circle at 85% 15%, rgba(201,168,106,.16), transparent 18rem), linear-gradient(145deg,#171717 0%,#0C0C0C 100%); padding:1.5rem 1.5rem 1.3rem; margin-bottom:1rem; }
.risk-score { font-family:'Playfair Display',Georgia,serif; font-size:4rem; line-height:1; color:var(--cream); }
.risk-score span { font-size:1.5rem; color:var(--gold); }
.risk-caption { color:var(--muted); font-size:.82rem; margin-top:.2rem; }
.risk-badge { display:inline-block; border-radius:999px; padding:.35rem .8rem; font-size:.75rem; font-weight:700; letter-spacing:.06em; text-transform:uppercase; margin-top:.9rem; }
.risk-track { height:9px; background:#262626; border-radius:999px; overflow:hidden; margin-top:1.1rem; }
.risk-fill { height:100%; border-radius:999px; }
.risk-scale { display:flex; justify-content:space-between; color:var(--muted); font-size:.7rem; margin-top:.35rem; }
.callout { border-left:2px solid var(--gold); padding:.15rem 0 .15rem .9rem; color:var(--muted); font-size:.86rem; line-height:1.6; margin:.9rem 0; }
.section-label { color:var(--gold); font-size:.68rem; letter-spacing:.16em; text-transform:uppercase; font-weight:700; margin:.2rem 0 .65rem; }
.stButton > button, .stFormSubmitButton > button { background:var(--gold); color:#070707; border:0; border-radius:10px; font-weight:700; padding:.55rem 1rem; }
.stFormSubmitButton > button { width:100%; padding:.65rem 1rem; }
.stButton > button:hover, .stFormSubmitButton > button:hover { background:var(--gold-soft); color:#070707; }
div[data-baseweb="select"] > div, div[data-baseweb="input"] > div { background:#0C0C0C; border-color:var(--line); }
[data-testid="stMetric"] { background:var(--panel); border:1px solid var(--line); border-radius:14px; padding:.8rem 1rem; }
.footer { color:#6F6A63; font-size:.72rem; text-align:center; padding-top:2.2rem; border-top:1px solid var(--line); margin-top:2.5rem; }
@media (max-width:800px) { .block-container { padding-top:1.2rem; } .page-title { font-size:2.1rem; } .risk-score { font-size:3.2rem; } }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Artifact loading & UI helpers
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_metadata():
    if not METADATA_PATH.exists():
        return None
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def load_model():
    return joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


@st.cache_resource(show_spinner=False)
def load_explainer():
    model = load_model()
    if model is None:
        return None
    import shap
    return shap.TreeExplainer(model.named_steps["model"])


@st.cache_resource(show_spinner=False)
def load_calibrator():
    if not CALIBRATOR_PATH.exists():
        return None
    try:
        art = joblib.load(CALIBRATOR_PATH)
    except Exception:
        return None
    return art if isinstance(art, dict) else None


def load_report(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    except (OSError, json.JSONDecodeError):
        return None


def fmt_pct(v) -> str:
    try: return f"{float(v):.1%}"
    except (TypeError, ValueError): return "—"


def fmt_num(v, digits: int = 3) -> str:
    try: return f"{float(v):.{digits}f}"
    except (TypeError, ValueError): return "—"


def fmt_int(v) -> str:
    try: return f"{int(v):,}"
    except (TypeError, ValueError): return "—"


def html(block: str) -> None:
    st.markdown(block, unsafe_allow_html=True)


def kpi_grid(cards: list[tuple[str, str, str, str]]) -> None:
    cells = "".join(
        f'<div class="kpi-card" style="border-top:2px solid {accent};">'
        f'<div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>'
        f'<div class="kpi-foot">{foot}</div></div>'
        for label, value, foot, accent in cards
    )
    html(f'<div class="kpi-grid">{cells}</div>')


def page_header(eyebrow: str, title: str, subtitle: str) -> None:
    html(f'<div class="page-head"><div class="eyebrow">{eyebrow}</div>'
         f'<h1 class="page-title">{title}</h1><div class="page-subtitle">{subtitle}</div></div>')


def section_label(text: str) -> None:
    html(f'<div class="section-label">{text}</div>')


def callout(body: str) -> None:
    html(f'<div class="callout">{body}</div>')


def footer() -> None:
    html('<div class="footer">Meridian Cancellation Intelligence · scikit-learn + SHAP + Streamlit<br>'
         'Dataset: Hotel Booking Demand (CC BY 4.0) · Model scores are decision support, not guarantees.</div>')


def opt_idx(options: list[str], preferred: str) -> int:
    return options.index(preferred) if preferred in options else 0


def chart_theme(chart: alt.Chart, height: int = 285) -> alt.Chart:
    return (
        chart.properties(height=height, background="transparent")
        .configure_view(strokeOpacity=0)
        .configure_axis(labelColor="#B3ADA5", titleColor="#E8E3D8", gridColor="#2B2B2B",
                        domainColor="#3A3A3A", tickColor="#3A3A3A", labelFont="DM Sans",
                        titleFont="DM Sans", titleFontWeight=600)
        .configure_legend(labelColor="#B3ADA5", titleColor="#E8E3D8", labelFont="DM Sans", titleFont="DM Sans")
    )


def show_asset(filename: str, caption: str, missing_msg: str) -> None:
    path = ASSETS_DIR / filename
    if path.exists():
        st.image(path, width="stretch")
        st.caption(caption)
    else:
        st.info(missing_msg)


def show_table(df: pd.DataFrame, formats: dict | None = None) -> None:
    st.dataframe(df.style.format(formats, na_rep="—") if formats else df, width="stretch", hide_index=True)


def setup_screen() -> None:
    page_header("SETUP REQUIRED", "The intelligence layer is not generated yet.",
                "The dashboard needs the trained pipeline and metadata produced by the project notebook.")
    html('<div class="panel"><div class="panel-title">One-time model generation</div>'
         '<div class="panel-subtitle">Run the notebook from the repository root, then restart the dashboard.</div>'
         '<p>The notebook writes <code>models/hotel_cancellation_pipeline.joblib</code> and '
         '<code>models/model_metadata.json</code>.</p>'
         '<pre>python -m jupyter nbconvert --to notebook --execute --inplace \\\n'
         '  --ExecutePreprocessor.timeout=5400 notebooks/hotel_cancellation_analysis.ipynb\n'
         'streamlit run app.py</pre></div>')
    st.info("Download hotel_bookings.csv from Kaggle and place it in data/hotel_bookings.csv before running the notebook.")
    footer()
    st.stop()


# ---------------------------------------------------------------------------
# Load shared artifacts
# ---------------------------------------------------------------------------
metadata = load_metadata()
if metadata is None or not MODEL_PATH.exists():
    setup_screen()

dashboard = metadata.get("dashboard", {})
final_metrics = metadata.get("final_test_metrics", {})
validation = metadata.get("validation_comparison", [])
threshold = float(metadata.get("model", {}).get("threshold", 0.5))
form_options = metadata.get("form_options", {})
numeric_ranges = metadata.get("numeric_ranges", {})
monitoring = load_report(MONITORING_PATH)
experiment = load_report(EXPERIMENT_PATH)
calibrator = load_calibrator()
calibrator_method = str((calibrator or {}).get("selected_method", "")).lower()
if calibrator_method not in {"platt", "isotonic"}:
    calibrator_method = ""
cal_thr_raw = (((calibrator or {}).get("calibrated_probability_at_raw_threshold") or {}).get(calibrator_method)
               if calibrator_method else None)
try:
    calibrated_threshold = float(cal_thr_raw) if cal_thr_raw is not None else None
except (TypeError, ValueError):
    calibrated_threshold = None

CHANGES = [
    ("Added", "Cost-sensitive threshold table", "Makes the missed-cancellation / false-alarm trade-off explicit."),
    ("Added", "Cumulative gains and lift", "Shows how much cancellation risk a limited contact team can capture."),
    ("Added", "Bootstrap confidence intervals", "Reports test metrics with sampling uncertainty."),
    ("Added", "Segment x lead-time matrix", "Shows where risk concentrates across the two dimensions."),
    ("Added", "Calibration and drift monitoring", "Fits Platt/isotonic calibration on validation data, serves the selected calibrator in Risk Prediction, and tracks PSI/performance drift with retraining triggers."),
    ("Added", "Randomized replay and power analysis", "Compares model-ranked outreach with random contact and sizes a future live pilot."),
    ("Added", "Role-based user guide", "Turns model evidence into workflows for seven audiences."),
    ("Added", "Production dashboard page", "Surfaces calibration, drift health, replay results, and the live-pilot protocol."),
    ("Changed", "Obsidian-black interface", "Replaced the navy palette with a calmer, professional console."),
    ("Changed", "Documentation and rationale", "Records methodology, outputs, interpretation, benefits, and limits."),
    ("Removed", "Dataset and virtual environment from the deliverable", "Keeps the repository small and reproducible."),
    ("Retained", "Duplicate booking profiles", "Removing them would drop 46% of cancellations and change the population."),
]

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    html('<div class="brand">Meridian</div><div class="brand-sub">Cancellation Intelligence</div><div class="sidebar-rule"></div>')
    page = st.radio(
        "Navigation",
        ["Overview", "Risk Prediction", "Model Insights", "Production", "User Guide", "About"],
        label_visibility="collapsed", key="page_navigation",
    )
    mon_line = f'Monitoring <span style="color:{GOLD};">{str(monitoring.get("status", "unknown")).upper()}</span><br>' if monitoring else ""
    html(f'<div class="sidebar-rule"></div><div class="sidebar-note">'
         f'<strong style="color:#F4F1E8;">Model status</strong><br>'
         f'{metadata.get("model", {}).get("selected", "Random Forest")}<br>'
         f'Test ROC-AUC <span style="color:{GOLD};">{fmt_num(final_metrics.get("roc_auc"))}</span><br>'
         f'Operating threshold <span style="color:{GOLD};">{threshold:.2f}</span><br>{mon_line}</div>'
         f'<div class="sidebar-rule"></div><div class="sidebar-note">'
         f'Dataset: Hotel Booking Demand<br>{fmt_int(metadata.get("dataset", {}).get("rows_clean"))} cleaned bookings<br><br>'
         f'<a href="{DATASET_URL}" target="_blank" style="color:{GOLD};">Dataset source ↗</a><br>'
         f'<a href="{REPOSITORY_URL}" target="_blank" style="color:{GOLD};">GitHub repository ↗</a></div>')


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def render_overview() -> None:
    page_header("RESERVATION INTELLIGENCE", "See the risk before the cancellation.",
                "A booking-time view of cancellation exposure across hotel, channel, season, and lead time. "
                "Every booking is scored by the saved machine-learning pipeline, and every score can be explained.")
    kpi_grid([
        ("Bookings analysed", fmt_int(metadata.get("dataset", {}).get("rows_clean")), "cleaned reservations", SLATE),
        ("Cancellation rate", fmt_pct(metadata.get("dataset", {}).get("canceled_share")), "historical baseline", CORAL),
        ("Average lead time", f"{fmt_num(dashboard.get('avg_lead_time'), 0)} d", "booking to arrival", GOLD),
        ("Average daily rate", f"€{fmt_num(dashboard.get('avg_adr'), 0)}", "mean ADR", TEAL),
        ("Model ROC-AUC", fmt_num(final_metrics.get("roc_auc")), "untouched test set", GOLD),
    ])

    st.write("")
    left, right = st.columns(2)
    with left:
        section_label("HOTEL MIX")
        df = pd.DataFrame(dashboard.get("hotel", []))
        if not df.empty:
            ch = alt.Chart(df).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5).encode(
                x=alt.X("hotel:N", title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("cancellation_rate:Q", title="Cancellation rate", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 0.55])),
                color=alt.Color("cancellation_rate:Q", scale=alt.Scale(range=[TEAL, GOLD, CORAL]), legend=None),
                tooltip=[alt.Tooltip("hotel:N", title="Hotel"), alt.Tooltip("bookings:Q", title="Bookings", format=","),
                         alt.Tooltip("cancellation_rate:Q", title="Cancellation rate", format=".1%")],
            ).properties(title="Cancellation rate by property")
            st.altair_chart(chart_theme(ch), width="stretch")
        else:
            st.info("Hotel statistics are unavailable in the metadata.")
    with right:
        section_label("SEASONALITY")
        df = pd.DataFrame(dashboard.get("month", []))
        if not df.empty:
            df["month_short"] = df["arrival_date_month"].str[:3]
            ch = alt.Chart(df).mark_line(point=alt.OverlayMarkDef(size=55), strokeWidth=3, color=GOLD).encode(
                x=alt.X("month_short:N", sort=df["month_short"].tolist(), title=None, axis=alt.Axis(labelAngle=0)),
                y=alt.Y("cancellation_rate:Q", title="Cancellation rate", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 0.55])),
                tooltip=[alt.Tooltip("arrival_date_month:N", title="Arrival month"), alt.Tooltip("bookings:Q", title="Bookings", format=","),
                         alt.Tooltip("cancellation_rate:Q", title="Cancellation rate", format=".1%")],
            ).properties(title="Monthly cancellation rate")
            st.altair_chart(chart_theme(ch), width="stretch")
        else:
            st.info("Monthly statistics are unavailable in the metadata.")

    left, right = st.columns(2)
    with left:
        section_label("LEAD-TIME EXPOSURE")
        df = pd.DataFrame(dashboard.get("lead_band", []))
        if not df.empty:
            ch = alt.Chart(df).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, color=GOLD).encode(
                x=alt.X("lead_band:N", sort=df["lead_band"].tolist(), title="Lead time (days)", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("cancellation_rate:Q", title="Cancellation rate", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 0.8])),
                tooltip=[alt.Tooltip("lead_band:N", title="Lead-time band"), alt.Tooltip("bookings:Q", title="Bookings", format=","),
                         alt.Tooltip("cancellation_rate:Q", title="Cancellation rate", format=".1%")],
            ).properties(title="Risk rises with booking horizon")
            st.altair_chart(chart_theme(ch), width="stretch")
        else:
            st.info("Lead-time statistics are unavailable in the metadata.")
    with right:
        section_label("CHANNEL RISK")
        df = pd.DataFrame(dashboard.get("market_segment", []))
        if not df.empty:
            ch = alt.Chart(df).mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, color=SLATE).encode(
                y=alt.Y("market_segment:N", sort="-x", title=None),
                x=alt.X("cancellation_rate:Q", title="Cancellation rate", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 0.7])),
                tooltip=[alt.Tooltip("market_segment:N", title="Market segment"), alt.Tooltip("bookings:Q", title="Bookings", format=","),
                         alt.Tooltip("cancellation_rate:Q", title="Cancellation rate", format=".1%")],
            ).properties(title="Cancellation rate by market segment")
            st.altair_chart(chart_theme(ch, height=300), width="stretch")
        else:
            st.info("Market-segment statistics are unavailable in the metadata.")

    st.write("")
    section_label("WHAT THE DATA SAYS")
    top_hotel = max(dashboard.get("hotel", []), key=lambda r: r["cancellation_rate"], default=None)
    top_market = max(dashboard.get("market_segment", []), key=lambda r: r["cancellation_rate"], default=None)
    top_lead = max(dashboard.get("lead_band", []), key=lambda r: r["cancellation_rate"], default=None)
    cards = [
        ("01 · LEAD TIME", "The booking horizon carries signal.",
         f'The {top_lead["lead_band"] if top_lead else "longest"} day band shows the highest observed cancellation rate at '
         f'<strong style="color:#F4F1E8;">{fmt_pct(top_lead["cancellation_rate"]) if top_lead else "—"}</strong>. '
         f'Long-horizon reservations deserve a confirmation touchpoint.'),
        ("02 · CHANNEL", "Where the booking comes from matters.",
         f'<strong style="color:#F4F1E8;">{top_market["market_segment"] if top_market else "—"}</strong> has the highest segment rate '
         f'in the cleaned data (<strong style="color:#F4F1E8;">{fmt_pct(top_market["cancellation_rate"]) if top_market else "—"}</strong>), '
         f'compared with {fmt_pct(metadata.get("dataset", {}).get("canceled_share"))} overall.'),
        ("03 · PROPERTY", "The two hotels behave differently.",
         f'<strong style="color:#F4F1E8;">{top_hotel["hotel"] if top_hotel else "—"}</strong> records a '
         f'{fmt_pct(top_hotel["cancellation_rate"]) if top_hotel else "—"} cancellation rate. '
         f'Segment-specific monitoring is more useful than one portfolio average.'),
    ]
    for col, (num, title, body) in zip(st.columns(3), cards):
        with col:
            html(f'<div class="insight-card"><div class="insight-number">{num}</div>'
                 f'<div class="insight-title">{title}</div><div class="insight-body">{body}</div></div>')

    st.write("")
    section_label("MODEL AT A GLANCE")
    kpi_grid([
        ("Test precision", fmt_num(final_metrics.get("precision")), "flagged bookings that canceled", SLATE),
        ("Test recall", fmt_num(final_metrics.get("recall")), "cancellations captured", TEAL),
        ("Test F1", fmt_num(final_metrics.get("f1")), f"at threshold {threshold:.2f}", GOLD),
        ("Test Brier", fmt_num(final_metrics.get("brier")), "probability error", CORAL),
    ])
    callout(f"The operating threshold is <strong>{threshold:.2f}</strong>, selected on validation data to balance missed "
            "cancellations against unnecessary interventions. Risk Prediction maps the raw ranking score through the "
            "validation-fitted calibrator and shows both values; scores are decision-support estimates, not guarantees.")


def render_prediction() -> None:
    page_header("BOOKING-TIME SCORING", "Score a reservation. Understand the drivers.",
                "Enter the characteristics known when the reservation is created. The saved pipeline applies the exact training "
                "transformations, maps the raw ranking score to a probability with the validation-fitted calibrator when available, "
                "and local SHAP explains the drivers.")
    section_label("BOOKING INPUTS")
    with st.form("risk_form", clear_on_submit=False):
        st.markdown("**Stay and property**")
        c1, c2, c3 = st.columns(3)
        with c1:
            hotels = form_options.get("hotel", ["City Hotel", "Resort Hotel"])
            hotel = st.selectbox("Hotel type", hotels, index=opt_idx(hotels, "City Hotel"))
            months = form_options.get("arrival_date_month", [])
            arrival_month = st.selectbox("Arrival month", months, index=opt_idx(months, "August"))
        with c2:
            lead_time = st.number_input("Lead time (days before arrival)", 0, 730,
                                        int(numeric_ranges.get("lead_time", {}).get("median", 70)), 1,
                                        help="Days between the booking date and the arrival date.")
            weekend_nights = st.number_input("Weekend nights", 0, 20, 1, 1)
        with c3:
            week_nights = st.number_input("Week nights", 0, 50, 3, 1)
            meal = st.selectbox("Meal plan", form_options.get("meal", ["BB", "FB", "HB", "SC", "Undefined"]))

        st.markdown("**Guests**")
        g1, g2, g3 = st.columns(3)
        adults = g1.number_input("Adults", 0, 20, 2, 1)
        children = g2.number_input("Children", 0, 10, 0, 1)
        babies = g3.number_input("Babies", 0, 10, 0, 1)

        st.markdown("**Booking source**")
        s1, s2, s3 = st.columns(3)
        with s1:
            segs = form_options.get("market_segment", ["Online TA", "Direct", "Groups", "Corporate"])
            market_segment = st.selectbox("Market segment", segs, index=opt_idx(segs, "Online TA"))
            chans = form_options.get("distribution_channel", ["TA/TO", "Direct", "Corporate"])
            distribution_channel = st.selectbox("Distribution channel", chans, index=opt_idx(chans, "TA/TO"))
        with s2:
            country = st.selectbox("Country / market", form_options.get("country", ["PRT", "GBR", "FRA", "ESP", "DEU", "Other"]), index=0)
            deposit_type = st.selectbox("Deposit type", form_options.get("deposit_type", ["No Deposit", "Non Refund", "Refundable"]))
        with s3:
            custs = form_options.get("customer_type", ["Transient", "Transient-Party", "Contract", "Group"])
            customer_type = st.selectbox("Customer type", custs, index=opt_idx(custs, "Transient"))
            rooms = form_options.get("reserved_room_type", ["A", "B", "C", "D", "E", "F", "G", "H", "L"])
            reserved_room_type = st.selectbox("Reserved room type", rooms, index=opt_idx(rooms, "A"))

        st.markdown("**History, price, and engagement**")
        h1, h2, h3 = st.columns(3)
        with h1:
            is_repeated = st.checkbox("Repeated guest", value=False)
            prev_cancel = st.number_input("Previous cancellations", 0, 30, 0, 1)
            prev_done = st.number_input("Previous completed bookings", 0, 100, 0, 1)
        with h2:
            has_agent = st.checkbox("Agent booking", value=True)
            adr = st.number_input("Average daily rate (€)", 0.0, 1000.0,
                                  float(numeric_ranges.get("adr", {}).get("median", 95.0)), 5.0,
                                  help="Average daily room rate quoted for the stay.")
            parking = st.number_input("Required parking spaces", 0, 8, 0, 1)
        with h3:
            special_requests = st.number_input("Special requests", 0, 5, 1, 1)
            has_company = st.checkbox("Company booking", value=False)

        submitted = st.form_submit_button("Score this booking", type="primary")

    if not submitted:
        return

    html('<div id="risk-result-marker" style="scroll-margin-top:1rem;"></div>')
    booking = {
        "hotel": hotel, "lead_time": int(lead_time), "arrival_date_month": arrival_month,
        "stays_in_weekend_nights": int(weekend_nights), "stays_in_week_nights": int(week_nights),
        "adults": int(adults), "children": int(children), "babies": int(babies),
        "meal": meal, "country": country, "market_segment": market_segment,
        "distribution_channel": distribution_channel, "is_repeated_guest": int(is_repeated),
        "previous_cancellations": int(prev_cancel), "previous_bookings_not_canceled": int(prev_done),
        "reserved_room_type": reserved_room_type, "deposit_type": deposit_type,
        "agent": 1.0 if has_agent else np.nan, "company": 1.0 if has_company else np.nan,
        "customer_type": customer_type, "adr": float(adr),
        "required_car_parking_spaces": int(parking), "total_of_special_requests": int(special_requests),
    }
    errors = validate_booking_inputs(booking)
    if errors:
        for msg in errors:
            st.error(msg)
    else:
        try:
            model = load_model()
            score = score_booking(model, booking, threshold=threshold, calibrator=calibrator)
        except Exception:
            score = None
            st.error("We could not score this booking. Please review the inputs and try again. "
                     "If the problem persists, regenerate the model artifacts from the notebook.")
        if score is not None:
            raw_p, prob, is_cal = score["raw_probability"], score["display_probability"], score["is_calibrated"]
            used_method = score.get("calibrator_method") or calibrator_method
            mapped_thr = score.get("calibrated_threshold")
            pred_cancel = score["predicted_cancel"]
            band = score.get("risk_band") or risk_band(raw_p, threshold)
            color = band["color"]

            if is_cal:
                hero_cap = f"{str(used_method).capitalize()}-calibrated probability (validation-fitted)"
                scale_lbl = f"calibrated threshold {(mapped_thr if mapped_thr is not None else threshold):.4f}"
                eq_note = f" (equivalent {used_method} probability {mapped_thr:.4f})." if mapped_thr is not None else "."
                thr_note = f"Raw ranking score {raw_p:.1%}. Bands and the review flag use the saved raw-score threshold {threshold:.2f}{eq_note}"
            else:
                hero_cap, scale_lbl = "model-estimated, uncalibrated score", f"threshold {threshold:.0%}"
                thr_note = f"Predicted class at the validation-selected threshold of {threshold:.2f}."

            left, right = st.columns([1.05, 1.45])
            with left:
                html(f'<div class="risk-hero"><div class="eyebrow">ESTIMATED CANCELLATION RISK</div>'
                     f'<div class="risk-score">{prob * 100:.1f}<span>%</span></div>'
                     f'<div class="risk-caption">{hero_cap}</div>'
                     f'<div class="risk-badge" style="background:{color}22;color:{color};border:1px solid {color}55;">{band["label"]}</div>'
                     f'<div class="risk-track"><div class="risk-fill" style="width:{min(prob, 1) * 100:.1f}%;background:{color};"></div></div>'
                     f'<div class="risk-scale"><span>0%</span><span>{scale_lbl}</span><span>100%</span></div></div>')
                action_title = "Flag for review" if pred_cancel else "Standard monitoring"
                action_body = ("This reservation is above the operating threshold. A confirmation touchpoint and a review of the "
                               "cancellation terms are reasonable next steps." if pred_cancel else
                               "This reservation is below the operating threshold. Keep it in the standard pre-arrival confirmation flow and monitor for changes.")
                html(f'<div class="panel"><div class="panel-title">{action_title}</div>'
                     f'<div class="panel-subtitle">{thr_note}</div><div class="insight-body">{action_body}</div></div>')
                st.caption(
                    f"Displayed risk is the {str(used_method).title()}-calibrated probability fit on validation data. "
                    f"The raw ranking score ({raw_p:.1%}) remains the saved {threshold:.2f} operating-threshold input; "
                    "calibration changes probability interpretation, not the ranking order." if is_cal else
                    "Calibration artifact unavailable or invalid; showing the raw model score with its uncalibrated label."
                )
                st.caption("The score is a decision-support estimate from historical bookings, not a guarantee. "
                           "It should not be used to deny service or penalise a guest.")

            with right:
                html('<div class="panel"><div class="panel-title">Why this score?</div>'
                     '<div class="panel-subtitle">Local SHAP contributions, grouped back to the original booking fields.</div></div>')
                try:
                    fe, prep = model.named_steps["features"], model.named_steps["preprocess"]
                    transformed = prep.transform(fe.transform(pd.DataFrame([booking])))
                    sv = load_explainer().shap_values(transformed)
                    sv = sv[-1] if isinstance(sv, list) else sv
                    sv = sv[0, :, 1] if getattr(sv, "ndim", 2) == 3 else (sv[0] if getattr(sv, "ndim", 2) == 2 else sv)
                    top = aggregate_contributions(prep.get_feature_names_out().tolist(), sv)[:7]
                    fdf = pd.DataFrame([{"factor": display_feature_name(f), "contribution": float(v)} for f, v in top])
                    fdf["direction"] = np.where(fdf["contribution"] >= 0, "Increases risk", "Decreases risk")
                    cmin, cmax = float(fdf["contribution"].min()), float(fdf["contribution"].max())
                    ch = alt.Chart(fdf).mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
                        y=alt.Y("factor:N", sort="-x", title=None),
                        x=alt.X("contribution:Q", title="SHAP contribution",
                                scale=alt.Scale(domainMin=cmin * 1.15 if cmin < 0 else 0, domainMax=cmax * 1.15 if cmax > 0 else 0),
                                axis=alt.Axis(titleFontSize=11, labelFontSize=10, tickCount=3)),
                        color=alt.Color("direction:N", scale=alt.Scale(domain=["Increases risk", "Decreases risk"], range=[CORAL, TEAL]), legend=None),
                        tooltip=[alt.Tooltip("factor:N", title="Factor"), alt.Tooltip("contribution:Q", title="Contribution", format="+.3f")],
                    ).properties(height=300)
                    st.altair_chart(chart_theme(ch, height=300), width="stretch")
                    st.caption("Coral bars push risk up; teal bars push it down. Contributions are in log-odds.")
                    for label, cond in [("Pushing risk up", lambda v: v > 0), ("Pushing risk down", lambda v: v < 0)]:
                        picks = [display_feature_name(f) for f, v in top if cond(v)][:2]
                        if picks:
                            callout(f"<strong>{label}:</strong> {', '.join(picks)}.")
                    st.caption("SHAP values explain this model's output. They describe association, not causation, and correlated fields can share credit.")
                except Exception:
                    st.info("A detailed factor explanation is temporarily unavailable for this booking. The risk estimate above still comes from the saved model.")

            st.write("")
            section_label("BOOKING SNAPSHOT")
            show_table(pd.DataFrame([{
                "Hotel": hotel, "Lead time": f"{int(lead_time)} days",
                "Stay": f"{int(weekend_nights)} weekend + {int(week_nights)} week nights",
                "Guests": f"{int(adults)} adults · {int(children)} children · {int(babies)} babies",
                "Channel": f"{market_segment} / {distribution_channel}", "Deposit": deposit_type,
                "ADR": f"€{float(adr):,.0f}", "Special requests": int(special_requests),
            }]))

    components.html('<script>try{const m=window.parent.document.getElementById("risk-result-marker");'
                    'if(m)m.scrollIntoView({behavior:"smooth",block:"start"});}catch(e){}</script>', height=0)


def render_model_insights() -> None:
    page_header("MODEL EVIDENCE", "A model you can inspect.",
                "Validation comparison, untouched-test performance, temporal robustness, global importance, and local explanations "
                "generated by the project notebook. No numbers on this page are invented.")
    section_label("VALIDATION COMPARISON")
    if validation:
        vdf = pd.DataFrame(validation)
        cols = [c for c in ("model", "accuracy", "precision", "recall", "f1", "roc_auc") if c in vdf.columns]
        rename = {"model": "Model", "accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1", "roc_auc": "ROC-AUC"}
        vdf = vdf[cols].rename(columns=rename)
        show_table(vdf, {c: "{:.4f}" for c in vdf.columns if c != "Model"})
    else:
        st.info("Validation comparison is unavailable in the metadata.")

    section_label("FINAL TEST PERFORMANCE")
    kpi_grid([
        (lbl, fmt_num(final_metrics.get(k)), "test set", acc)
        for lbl, k, acc in [("Accuracy", "accuracy", SLATE), ("Precision", "precision", SLATE),
                            ("Recall", "recall", TEAL), ("F1", "f1", GOLD),
                            ("ROC-AUC", "roc_auc", GOLD), ("Brier", "brier", CORAL)]
    ])
    st.caption(f"Selected model: {metadata.get('model', {}).get('selected', 'Random Forest')} · "
               f"operating threshold {threshold:.2f} · trained on {fmt_int(metadata.get('split', {}).get('train_rows'))} bookings.")

    section_label("GLOBAL FEATURE IMPORTANCE")
    importance = metadata.get("feature_importance", [])
    if importance:
        ch = alt.Chart(pd.DataFrame(importance).head(12)).mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5, color=GOLD).encode(
            y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=230)),
            x=alt.X("importance:Q", title="Mean absolute SHAP value (log-odds)"),
            tooltip=[alt.Tooltip("feature:N", title="Feature"), alt.Tooltip("importance:Q", title="Importance", format=".4f")],
        ).properties(title="What the model relies on most")
        st.altair_chart(chart_theme(ch, height=360), width="stretch")
        st.caption("Grouped mean absolute SHAP contributions. Correlated features share credit; importance is not causation.")
    else:
        st.info("Feature importance is unavailable in the metadata.")

    section_label("EXPLAINABILITY EVIDENCE")
    tab_specs = [
        ("Global SHAP", "shap_summary.png", "Each point is a booking; the horizontal position is its SHAP contribution to cancellation risk.", "The SHAP summary image is generated by Section 17 of the notebook."),
        ("Lead time & ADR", "shap_lead_time_adr.png", "Mean SHAP contribution by lead-time and ADR decile.", "The dependence figure is generated by Section 17 of the notebook."),
        ("Local SHAP", "shap_local.png", "High-risk and low-risk bookings from the test sample.", "The local explanation figure is generated by Section 17 of the notebook."),
        ("Test evidence", "final_test_evaluation.png", "Confusion matrix, ROC curve, and precision–recall curve on the untouched test set.", "The final evaluation figure is generated by Section 16 of the notebook."),
    ]
    for tab, (_, fname, cap, miss) in zip(st.tabs([t[0] for t in tab_specs]), tab_specs):
        with tab:
            show_asset(fname, cap, miss)

    section_label("TARGETING VALUE")
    targeting = metadata.get("targeting", {})
    gains_df = pd.DataFrame(targeting.get("contact_levels", []))
    if not gains_df.empty:
        left, right = st.columns([1.45, 1])
        with left:
            base = pd.DataFrame({"contact_share": [0.0, 1.0], "capture_rate": [0.0, 1.0]})
            ch = alt.layer(
                alt.Chart(base).mark_line(strokeDash=[5, 5], color="#6F6A63", strokeWidth=1.5).encode(
                    x=alt.X("contact_share:Q", title="Share of bookings contacted", axis=alt.Axis(format="%")),
                    y=alt.Y("capture_rate:Q", title="Share of cancellations captured", axis=alt.Axis(format="%"))),
                alt.Chart(gains_df).mark_line(color=GOLD, strokeWidth=3, point=alt.OverlayMarkDef(size=55, color=GOLD)).encode(
                    x=alt.X("contact_share:Q", title="Share of bookings contacted", axis=alt.Axis(format="%")),
                    y=alt.Y("capture_rate:Q", title="Share of cancellations captured", axis=alt.Axis(format="%")),
                    tooltip=[alt.Tooltip("contact_share:Q", title="Contacted", format=".0%"),
                             alt.Tooltip("bookings_contacted:Q", title="Bookings", format=","),
                             alt.Tooltip("capture_rate:Q", title="Cancellations captured", format=".1%"),
                             alt.Tooltip("lift:Q", title="Lift vs random", format=".2f")]),
            ).properties(title="Cumulative gains: concentrate contact where it pays")
            st.altair_chart(chart_theme(ch, height=310), width="stretch")
        with right:
            st.markdown("**Practical contact levels**")
            cv = gains_df[gains_df["contact_share"].isin([0.05, 0.10, 0.20, 0.30])].copy()
            show_table(pd.DataFrame({
                "Contacted": cv["contact_share"].map(lambda v: f"{v:.0%}"),
                "Bookings": cv["bookings_contacted"],
                "Cancellations captured": cv["capture_rate"].map(lambda v: f"{v:.1%}"),
                "Lift": cv["lift"].map(lambda v: f"{v:.2f}x"),
            }))
            st.caption("Test-set ranking. Lift is the capture rate divided by the share of bookings contacted.")
        if targeting.get("capture_at_10pct") is not None:
            callout(f"<strong>Capacity matters.</strong> Contacting the highest-risk 10% of test bookings captures "
                    f"<strong>{fmt_pct(targeting.get('capture_at_10pct'))}</strong> of cancellations "
                    f"({fmt_num(targeting.get('lift_at_10pct'), 2)}x random contact). At 20% contact the capture rate is "
                    f"<strong>{fmt_pct(targeting.get('capture_at_20pct'))}</strong>. These are test-sample estimates, not a guarantee of campaign retention.")
    else:
        st.info("Run the enhanced notebook to generate the targeting analysis.")

    section_label("THRESHOLD POLICY")
    cost_df = pd.DataFrame(metadata.get("cost_sensitivity", []))
    if not cost_df.empty:
        show_table(pd.DataFrame({
            "Missed cancellation : false alarm": cost_df["cost_ratio_fn_fp"].map(lambda v: f"{int(v)}:1"),
            "Cost-optimal threshold": cost_df["threshold"],
            "Missed cancellations": cost_df["false_negatives"],
            "False alarms": cost_df["false_positives"],
            "Precision": cost_df["precision"], "Recall": cost_df["recall"],
            "Cost per 1,000": cost_df["cost_per_1000"],
        }), {"Cost-optimal threshold": "{:.2f}", "Missed cancellations": "{:,}", "False alarms": "{:,}",
             "Precision": "{:.3f}", "Recall": "{:.3f}", "Cost per 1,000": "{:.1f}"})
        st.caption(f"Validation-only analysis. Cost is in cost units per 1,000 bookings, not currency. "
                   f"The saved F1 threshold is {threshold:.2f}; it is a documented operating choice, not a universal optimum.")
    else:
        st.info("Run the enhanced notebook to generate the cost-sensitive threshold table.")

    section_label("SEGMENT RISK MATRIX")
    mdf = pd.DataFrame(dashboard.get("segment_lead_matrix", []))
    if not mdf.empty:
        seg_order = dashboard.get("segment_order", mdf["market_segment"].drop_duplicates().tolist())
        lead_order = dashboard.get("lead_band_order", mdf["lead_band"].drop_duplicates().tolist())
        ch = alt.Chart(mdf).mark_rect(cornerRadius=3).encode(
            x=alt.X("lead_band:N", sort=lead_order, title="Lead time (days)", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("market_segment:N", sort=seg_order, title=None, axis=alt.Axis(labelLimit=140, labelFontSize=11)),
            color=alt.Color("cancellation_rate:Q", scale=alt.Scale(range=["#141414", "#3A2F1E", "#8A6B3F", GOLD, CORAL]),
                            legend=alt.Legend(title="Cancel rate", format="%")),
            tooltip=[alt.Tooltip("market_segment:N", title="Market segment"), alt.Tooltip("lead_band:N", title="Lead time (days)"),
                     alt.Tooltip("bookings:Q", title="Bookings", format=","), alt.Tooltip("cancellation_rate:Q", title="Cancellation rate", format=".1%")],
        ).properties(title="Test-set risk matrix: segment x lead time", padding={"left": 12, "right": 10, "top": 8, "bottom": 8})
        st.altair_chart(chart_theme(ch, height=330), width="stretch")
        excluded = dashboard.get("excluded_segments", [])
        excl_note = f" Segments below {dashboard.get('segment_min_bookings', 50)} test bookings ({', '.join(excluded)}) are excluded." if excluded else ""
        st.caption(f"Cells with fewer than {dashboard.get('segment_cell_min_bookings', 10)} test bookings are hidden rather than "
                   f"shown as volatile rates.{excl_note} The matrix is descriptive, not causal.")
    else:
        st.info("Run the enhanced notebook to generate the segment matrix.")

    section_label("SAMPLING UNCERTAINTY")
    ci_df = pd.DataFrame(metadata.get("test_confidence_intervals", []))
    if not ci_df.empty:
        show_table(pd.DataFrame({
            "Metric": ci_df["metric"].str.upper(),
            "Estimate": ci_df["estimate"].map(lambda v: f"{v:.4f}"),
            "95% interval": ci_df.apply(lambda r: f"{r['ci_low']:.4f} - {r['ci_high']:.4f}", axis=1),
        }))
        st.caption("500 bootstrap resamples of the untouched test set. The interval describes sampling uncertainty within this test set; it does not include temporal drift.")
    else:
        st.info("Run the enhanced notebook to generate bootstrap confidence intervals.")

    section_label("TUNING AND RELIABILITY")
    best_params = metadata.get("model", {}).get("best_params", {})
    st.markdown("**Selected hyperparameters**")
    if best_params:
        show_table(pd.DataFrame([{"parameter": k.replace("_", " "), "value": str(v)} for k, v in best_params.items()]))
    st.caption(f"Cross-validated ROC-AUC {fmt_num(metadata.get('model', {}).get('cv_roc_auc'))} · operating threshold {threshold:.2f} selected on validation F1.")
    st.markdown("**Time-shift check**")
    temporal = metadata.get("temporal_metrics", {})
    show_table(pd.DataFrame([
        {"evaluation": "Random test split", **{k: final_metrics.get(k) for k in ("roc_auc", "f1", "recall")}},
        {"evaluation": "2017 temporal holdout", **{k: temporal.get(k) for k in ("roc_auc", "f1", "recall")}},
    ]), {"roc_auc": "{:.4f}", "f1": "{:.4f}", "recall": "{:.4f}"})
    st.caption("A lower temporal score is the expected cost of shifting booking behaviour.")
    callout("<strong>Reliability note.</strong> Raw random-forest scores rank risk well but are not calibrated probabilities. "
            "Risk Prediction maps the saved score through the validation-fitted isotonic calibrator and keeps the raw score visible; "
            "the <strong>Production</strong> page reports Brier score, log loss, ECE, and drift evidence. Recalibrate and monitor drift before production use.")


def render_production() -> None:
    page_header("PRODUCTION READINESS", "Calibrated, monitored, and experimentally tested.",
                "A validation-fitted calibration layer, population-stability drift checks against the 2017 holdout, and an offline "
                "randomized replay with power analysis. Risk Prediction applies the selected calibrator to user-facing probabilities; "
                "this page shows the evidence and operating checks.")
    if monitoring is None and experiment is None:
        st.info("Production reports have not been generated yet. Run the two monitoring scripts with data/hotel_bookings.csv available.")
        st.code("python scripts/run_monitoring.py --fail-on-alert\npython scripts/run_experiment.py", language="bash")
        return

    cal = (monitoring or {}).get("calibration", {})
    cal_by_method = {r.get("method"): r for r in cal.get("test", []) if r.get("method")}
    sel_cal = cal.get("selected_method")
    sel_row = cal_by_method.get(sel_cal, {})
    drift = (monitoring or {}).get("drift", {})
    score_drift, drift_counts = drift.get("score", {}), drift.get("counts", {})
    temp = (monitoring or {}).get("temporal_performance", {})
    temp_m, temp_d = temp.get("temporal_metrics", {}), temp.get("deltas", {})
    primary = (experiment or {}).get("primary", {})
    status = str((monitoring or {}).get("status", "unknown")).upper()
    accent = TEAL if status == "STABLE" else CORAL if status == "ALERT" else GOLD

    kpi_grid([
        ("Monitoring status", status if monitoring else "—", "overall health", accent),
        ("Selected calibrator", str(sel_cal or "—").title(), "lowest validation CV Brier", GOLD),
        ("Test ECE (selected)", fmt_num(sel_row.get("ece")), f"Brier {fmt_num(sel_row.get('brier'))}", TEAL),
        ("Score drift PSI", fmt_num(score_drift.get("psi")), str(score_drift.get("status", "unknown")).upper(), GOLD),
        ("Replay lift @20%", f"+{fmt_num(primary.get('absolute_lift_pp'), 1)} pp", "vs random outreach", CORAL),
    ])

    section_label("CALIBRATION")
    st.markdown("Three options are compared on validation with 5-fold out-of-fold Brier score: raw scores, Platt scaling "
                "(logistic regression on log-odds), and isotonic regression. The winner is scored once on test and saved for Risk Prediction.")
    if cal_by_method:
        show_table(pd.DataFrame([{
            "Method": r.get("method", "").title(), "Operating threshold": r.get("operating_threshold"),
            "Brier": r.get("brier"), "Log loss": r.get("log_loss"), "ECE": r.get("ece"),
            "Calibration slope": r.get("calibration_slope"), "Calibration intercept": r.get("calibration_intercept"),
            "Mean predicted": r.get("mean_predicted"), "Observed rate": r.get("observed_rate"),
        } for r in cal.get("test", [])]), {
            "Operating threshold": "{:.3f}", "Brier": "{:.4f}", "Log loss": "{:.4f}", "ECE": "{:.4f}",
            "Calibration slope": "{:.3f}", "Calibration intercept": "{:.3f}", "Mean predicted": "{:.3f}", "Observed rate": "{:.3f}",
        })
        cv_brier = cal.get("cv_brier_on_validation", {})
        if cv_brier:
            st.caption("Validation CV Brier: " + " · ".join(f"{k} {fmt_num(v, 4)}" for k, v in cv_brier.items()) + ". Selection never used the test set.")
    else:
        st.info("Run scripts/run_monitoring.py to generate the calibration table.")
    show_asset("production_monitoring.png",
               "Left: reliability curves on the test set for raw, Platt, and isotonic scores. Right: feature-level PSI between training rows and the 2017 holdout.",
               "Run scripts/run_monitoring.py to generate the monitoring figure.")
    if monitoring:
        cat = cal.get("calibrated_probability_at_raw_threshold", {})
        callout(f"<strong>Selected calibrator:</strong> {str(sel_cal).title()}, chosen by lowest out-of-fold validation Brier and applied "
                f"to Risk Prediction probabilities while the raw ranking score stays visible. At raw threshold <strong>{threshold:.2f}</strong>, "
                f"calibrated probability is <strong>{fmt_num(cat.get('platt'), 4)}</strong> (Platt) and "
                f"<strong>{fmt_num(cat.get('isotonic'), 4)}</strong> (isotonic). ROC-AUC is unchanged by any monotone calibration.")

    section_label("DRIFT MONITORING")
    st.markdown("Population Stability Index (PSI) compares each monitored feature distribution in the training reference against the 2017 "
                "arrival-year holdout (<0.10 stable, 0.10–0.25 watch, >=0.25 alert).")
    if score_drift:
        kpi_grid([
            ("Score PSI", fmt_num(score_drift.get("psi")), str(score_drift.get("status", "unknown")).upper(), GOLD),
            ("Mean score: validation → 2017", f"{fmt_num(score_drift.get('reference_mean_score'))} → {fmt_num(score_drift.get('current_mean_score'))}", "saved model", SLATE),
            ("Alert share: validation → 2017", f"{fmt_pct(score_drift.get('reference_alert_share'))} → {fmt_pct(score_drift.get('current_alert_share'))}", f"score >= {threshold:.2f}", GOLD),
            ("Observed cancellation rate change", f"{score_drift.get('raw_rate_change_pp', 0):+.1f} pp",
             f"{fmt_pct(score_drift.get('reference_cancel_rate'))} → {fmt_pct(score_drift.get('current_cancel_rate'))}", CORAL),
            ("Temporal ROC-AUC drop", fmt_num(temp_d.get("roc_auc_drop"), 4), f"2017 AUC {fmt_num(temp_m.get('roc_auc'))}", CORAL),
        ])
        drows = drift.get("features", [])[:12]
        if drows:
            show_table(pd.DataFrame([{
                "Feature": r.get("feature"), "Type": r.get("kind"), "PSI": r.get("psi"),
                "Status": str(r.get("status", "")).upper(),
                "Reference": r.get("reference_mean", r.get("reference_top_share")),
                "Current": r.get("current_mean", r.get("current_top_share")),
            } for r in drows]), {"PSI": "{:.3f}", "Reference": "{:.3f}", "Current": "{:.3f}"})
            st.caption(f"Feature drift counts: {drift_counts.get('alert', 0)} alert · {drift_counts.get('watch', 0)} watch · "
                       f"{drift_counts.get('stable', 0)} stable. Numeric rows compare means; categorical rows compare the top category share.")
    findings = (monitoring or {}).get("findings", [])
    if findings:
        st.markdown("**Triggered findings**")
        for f in findings:
            st.markdown(f"- **{str(f.get('level', '')).upper()}** · {f.get('area', '')}: {f.get('message', '')}")
    elif monitoring:
        st.success("No monitoring threshold was triggered on the 2017 holdout.")
    triggers = (monitoring or {}).get("retraining_triggers", [])
    if triggers:
        with st.expander("Retraining and recalibration triggers"):
            st.markdown("\n".join(f"- {t}" for t in triggers))

    section_label("RANDOMIZED REPLAY")
    st.markdown("Measures targeting efficiency without live guest traffic by comparing model-ranked contact against 5,000 uniform random "
                "allocations on the untouched test set (primary 20% budget bootstrapped 2,000 times). Not a causal retention effect.")
    if primary:
        kpi_grid([
            ("Model capture @20% budget", fmt_pct(primary.get("model_capture_rate")), f"{fmt_int(primary.get('bookings_contacted'))} bookings contacted", GOLD),
            ("Random capture @20%", fmt_pct(primary.get("random_expected_capture_rate")),
             f"95% replay interval {fmt_pct(primary.get('random_95_interval_low'))}–{fmt_pct(primary.get('random_95_interval_high'))}", SLATE),
            ("Absolute lift", f"+{fmt_num(primary.get('absolute_lift_pp'), 1)} pp", f"p = {fmt_num(primary.get('random_replay_p_value'), 4)}", TEAL),
            ("Extra cancellations captured", fmt_num(primary.get("incremental_cancellations_vs_random_mean"), 1),
             f"of {fmt_int(primary.get('total_cancellations'))} test cancellations", CORAL),
            ("Model bootstrap 95% CI", f"{fmt_pct(primary.get('model_bootstrap_ci_low'))}–{fmt_pct(primary.get('model_bootstrap_ci_high'))}", "2,000 resamples", GOLD),
        ])
    show_asset("experiment_replay.png",
               "Left: share of cancellations captured as the contact budget grows. Right: primary 20%-budget comparison of model-ranked and random outreach.",
               "Run scripts/run_experiment.py to generate the replay figure.")
    budgets = (experiment or {}).get("budgets", [])
    if budgets:
        show_table(pd.DataFrame([{
            "Contacted": r.get("budget"), "Bookings": r.get("bookings_contacted"),
            "Model capture": r.get("capture_rate"), "Random mean": r.get("random_mean_capture_rate"),
            "Lift (x)": r.get("lift_vs_random"), "Incremental captures": r.get("incremental_cancellations_vs_random_mean"),
            "Replay p-value": r.get("random_replay_p_value"),
        } for r in budgets]), {"Contacted": "{:.0%}", "Bookings": "{:,}", "Model capture": "{:.1%}",
                              "Random mean": "{:.1%}", "Lift (x)": "{:.2f}", "Incremental captures": "{:+.1f}", "Replay p-value": "{:.4f}"})

    section_label("POWER ANALYSIS AND LIVE PILOT PROTOCOL")
    power = (experiment or {}).get("power_analysis", {})
    if power:
        st.markdown(f"Baseline cancellation rate: **{fmt_pct(power.get('baseline_cancel_rate'))}**. "
                    "Minimum per-arm sample size for a 1:1 two-arm live pilot (two-sided z-test, alpha 0.05, power 0.80):")
        if power.get("sample_size_table"):
            show_table(pd.DataFrame([{
                "Absolute reduction": r["absolute_reduction_pp"] / 100, "Relative reduction": r["relative_reduction_pct"] / 100,
                "Bookings per arm": r["bookings_per_arm"], "Total bookings": r["total_bookings"],
            } for r in power["sample_size_table"]]),
                {"Absolute reduction": "{:.1%}", "Relative reduction": "{:.1%}", "Bookings per arm": "{:,}", "Total bookings": "{:,}"})
        if power.get("power_at_current_test_contact_count"):
            st.markdown("Achieved power at the 20%-budget test contact count per arm:")
            show_table(pd.DataFrame([{
                "Absolute reduction": r["absolute_reduction_pp"] / 100, "Achieved power": r["power_at_budget_contact_count"],
            } for r in power["power_at_current_test_contact_count"]]), {"Absolute reduction": "{:.1%}", "Achieved power": "{:.1%}"})
    callout(f'<strong>Live pilot status:</strong> protocol and power analysis are ready; live guest traffic requires a hotel partner. '
            f'Details are in the <a href="{REPOSITORY_URL}/blob/main/docs/LIVE_PILOT_PROTOCOL.md" target="_blank" style="color:{GOLD};">live pilot protocol</a>.')
    section_label("REPRODUCE THE PRODUCTION CHECKS")
    st.code("python scripts/run_monitoring.py --fail-on-alert\npython scripts/run_experiment.py", language="bash")
    st.caption("Both scripts read data/hotel_bookings.csv, the saved model pipeline, and metadata; they write monitoring_report.json, risk_calibrator.joblib, experiment_report.json, and both figures.")
    st.markdown(f"Methods, thresholds, and interpretation are in the [production monitoring guide]({REPOSITORY_URL}/blob/main/docs/PRODUCTION_MONITORING.md).")


def render_user_guide() -> None:
    page_header("ROLE-BASED PLAYBOOK", "One dashboard. Seven ways to use it.",
                "Start with the decision you need to make, then use the page and evidence that fits your role. "
                "The model is a decision-support tool, not an automatic verdict on a guest.")
    callout(f"<strong>Read this first.</strong> The score estimates cancellation risk from booking-time data. "
            f"The saved operating threshold is <strong>{threshold:.2f}</strong>. A high score means \"worth a conversation\", "
            "not \"this guest will cancel\". Keep a human in the loop and follow guest-treatment policy.")

    section_label("CHOOSE YOUR ROLE")
    roles = [
        ("Revenue manager - where should retention effort go?", True,
         "**Start here:** Overview, then Model Insights.\n\n1. Read headline cancellation rate and property, season, lead-time, and channel charts.\n"
         "2. Compare 10%, 20%, and 30% contact capacity under **Targeting value**.\n3. Use the **cost-sensitive threshold table** to align error costs.\n"
         "4. Combine scores with rate, inventory, and demand context.\n\n**Decision:** review volume, priority segments, and threshold aggressiveness. "
         "**Guardrail:** gains estimate *capture*, not guaranteed retention."),
        ("Reservations or contact-centre agent - which booking should I call first?", False,
         f"**Start here:** Risk Prediction.\n\n1. Enter booking-time details.\n2. Read calibrated probability, risk band, and raw score against threshold **{threshold:.2f}**.\n"
         "3. Inspect top SHAP factors (they explain the score, not character).\n4. Confirm stay details, check flexibility, and log outcomes.\n\n"
         "**Decision:** call order and conversation framing. **Guardrail:** never deny service or raise prices punitively."),
        ("Hotel general manager - what is my exposure this season?", False,
         "**Start here:** Overview, then Model Insights segment matrix and temporal check.\n\n1. Review portfolio and property rates.\n"
         "2. Check where risk concentrates in segment x lead time.\n3. Inspect the 2017 temporal holdout before assuming stability.\n"
         "4. Review staffing, overbooking, and guest impact.\n\n**Decision:** staffing, overbooking, and refresh timing. "
         "**Guardrail:** covers two Portuguese hotels (2015–2017); validate before transferring."),
        ("Data scientist or analyst - is the model stable enough to pilot?", False,
         "**Start here:** notebook, then Model Insights and Production.\n\n1. Reproduce the grouped 60/20/20 split with zero profile overlap.\n"
         "2. Review validation vs test metrics, calibration, and bootstrap CIs.\n3. Inspect cost-sensitive thresholds and cumulative gains.\n"
         "4. Check the 2017 temporal holdout, SHAP dependence, PSI drift, replay, and triggers.\n\n"
         "**Decision:** pilot readiness and monitoring plan. **Guardrail:** treat random-split scores as ranking estimates, not guarantees."),
        ("Operations or MLOps analyst - is the model still healthy?", False,
         "**Start here:** Production.\n\n1. Check monitoring status and score PSI.\n2. Review feature PSI counts vs watch (0.10) and alert (0.25).\n"
         "3. Check selected calibrator reliability, Brier, log loss, and ECE; verify Risk Prediction serves it.\n"
         "4. Review replay/power before any pilot.\n5. Schedule `python scripts/run_monitoring.py --fail-on-alert`.\n\n"
         "**Decision:** recalibrate, retrain, or roll back. **Guardrail:** 2017 shows temporal degradation; weekly checks are the minimum."),
        ("Student or instructor - how do I read this as a complete project?", False,
         "**Start here:** notebook sections 01–21.\n\n1. Follow the requirement-to-evidence table in Section 21.\n"
         "2. Compare each interpretation with actual cell outputs.\n3. Trace one decision end-to-end from EDA to SHAP.\n"
         "4. Rerun the notebook from the CSV to confirm reproducibility.\n\n**Decision:** end-to-end leakage-controlled ML demonstration. "
         "**Guardrail:** always report the temporal gap and two-hotel scope alongside test metrics."),
        ("Executive or non-technical stakeholder - what does the model add?", False,
         "**Start here:** Overview, Model Insights, then Production.\n\n1. Review headline rate, test metrics, and targeting capture.\n"
         "2. Treat scores as prioritisation aids, not automated verdicts.\n3. Ask for cost assumptions and temporal holdout evidence.\n"
         "4. Check calibration, drift, and power analysis before funding a pilot.\n\n**Decision:** whether to fund a controlled pilot. "
         "**Guardrail:** high test ROC-AUC does not guarantee future performance without live testing."),
    ]
    for title, expanded, body in roles:
        with st.expander(title, expanded=expanded):
            st.markdown(body)

    section_label("READ THE SCORE")
    cal_bound = (f", equivalent to {calibrated_threshold:.4f} after {calibrator_method} calibration"
                 if calibrator_method and calibrated_threshold is not None else "")
    show_table(pd.DataFrame([
        ("Low", f"raw score below {threshold * 0.55:.2f}", "Routine handling; no extra contact required."),
        ("Medium", f"raw score {threshold * 0.55:.2f} to {threshold:.2f}", "Include in the normal confirmation flow; monitor."),
        ("High", f"raw score {threshold:.2f} or above", "Prioritise a confirmation conversation; review the top factors."),
    ], columns=["Band", "Raw score band", "Suggested use"]))
    st.caption(f"Bands and the review flag use the raw ranking score against threshold {threshold:.2f}{cal_bound}. "
               "Risk Prediction displays the calibrated probability and keeps the raw score visible.")

    section_label("WHAT THIS PROJECT ADDS")
    left, right = st.columns(2)
    left.markdown("- A **majority-class baseline** showing why accuracy alone misleads.\n- Three classifier families under one leakage-controlled pipeline.\n"
                  "- Grouped CV and a validation-only threshold choice.\n- A **cost-sensitive threshold table** (1:1 to 10:1).\n- **Cumulative gains and lift** for limited contact capacity.")
    right.markdown("- **Bootstrap confidence intervals** on untouched test metrics.\n- A **segment x lead-time risk matrix**.\n- TreeSHAP global, dependence, and local explanations.\n"
                   "- A 2015–2016 → 2017 temporal robustness check.\n- Validation-fitted **Platt/isotonic calibration**, **PSI drift monitoring**, and **randomized replay + power analysis**.")

    section_label("WHAT CHANGED AND WHY")
    show_table(pd.DataFrame(CHANGES, columns=["Type", "Change", "Why"]))
    section_label("BENEFITS AND GUARDRAILS")
    st.markdown(
        "**Benefits.** Turns a model score into a prioritised workflow with gains, cost trade-offs, drift monitoring, and SHAP explanations.\n\n"
        "**Guardrails.** Historical, observational, two-hotel data with no inventory, competitor pricing, weather, or contact-centre features. "
        "Any guest-facing action requires human review and a fair-treatment policy.\n\n"
        f"Full methodology and change log: [project guide]({REPOSITORY_URL}/blob/main/docs/PROJECT_GUIDE.md)."
    )


def render_about() -> None:
    page_header("ABOUT THE PROJECT", "Built on real reservations, transparent choices.",
                "Hotel Cancellation Risk Manager is an academic end-to-end machine learning project focused on booking-time "
                "cancellation risk, leakage control, explainability, and a usable decision-support interface.")
    left, right = st.columns([1.2, 1])
    with left:
        section_label("PROBLEM AND USE CASE")
        st.markdown("Cancellations create revenue uncertainty and disrupt staffing. This tool uses only booking-time fields to return "
                    "a calibrated probability, raw ranking score, thresholded review flag, and local SHAP explanation.")
        section_label("DATASET AND LEAKAGE CONTROLS")
        st.markdown(f"**Hotel Booking Demand** · [Kaggle source]({DATASET_URL}) · CC BY 4.0 · 119,390 raw reservations (2015–2017). "
                    "Excluded post-booking/outcome fields: `reservation_status`, `reservation_status_date`, `assigned_room_type`, "
                    "`booking_changes`, `days_in_waiting_list`, plus arrival year, week, and day.")
        section_label("METHOD")
        st.markdown("1. Inspect missingness, duplicates, invalid stays, and ADR outliers.\n2. Retain exact duplicate profiles with a **group-aware stratified** 60/20/20 split.\n"
                    "3. Engineer party size, stay length, family, agent, and company flags.\n4. Fit median/robust scaling and one-hot encoding on training data only.\n"
                    "5. Compare logistic regression, random forest, and gradient boosting.\n6. Tune the random forest via grouped CV; pick threshold on validation F1.\n"
                    "7. Score untouched test set once and run 2015–2016 → 2017 temporal check.\n8. Explain with TreeSHAP.\n"
                    "9. Quantify cost-sensitive thresholds, cumulative gains/lift, bootstrap CIs, and segment matrix.\n"
                    "10. Fit calibration, monitor PSI drift, and run randomized replay + pilot power analysis.")
    with right:
        section_label("PROJECT FACTS")
        show_table(pd.DataFrame([(k, str(v)) for k, v in [
            ("Task", "Binary classification"), ("Target", "is_canceled (0 / 1)"),
            ("Selected model", metadata.get("model", {}).get("selected", "Random Forest")),
            ("Cleaned bookings", fmt_int(metadata.get("dataset", {}).get("rows_clean"))),
            ("Encoded features", metadata.get("preprocessing", {}).get("encoded_features")),
            ("Test ROC-AUC", fmt_num(final_metrics.get("roc_auc"))), ("Test F1", fmt_num(final_metrics.get("f1"))),
            ("Operating threshold", f"{threshold:.2f}"), ("Explainability", "TreeSHAP (global and local)"),
            ("Production checks", "Calibration, PSI drift monitoring, randomized replay"),
        ]], columns=["Item", "Value"]))
        section_label("RUN IT LOCALLY")
        st.code(f"git clone {REPOSITORY_URL}.git\ncd Hotel-Cancellation-Risk-Manager\npython -m venv .venv\n"
                ".venv\\Scripts\\activate\npip install -r requirements.txt\n# download hotel_bookings.csv to data/\nstreamlit run app.py", language="bash")
        section_label("LIMITATIONS")
        st.markdown("- Historical, two-hotel sample: external validity is limited.\n- Observational associations, not causal effects.\n"
                    "- Raw forest scores are ranking signals; Risk Prediction applies validation-fitted isotonic calibration with safe raw fallback.\n"
                    "- No inventory, competitor pricing, weather, or contact-centre data.\n- Threshold is a documented operating choice, not universal.\n"
                    "- Randomized replay measures targeting efficiency, not causal retention uplift.")
        callout(f'<strong>Repository</strong><br><a href="{REPOSITORY_URL}" target="_blank" style="color:{GOLD};">{REPOSITORY_URL}</a>')

    section_label("WHAT WAS ADDED, CHANGED, OR REMOVED")
    show_table(pd.DataFrame(CHANGES, columns=["Type", "Change", "Why"]))
    section_label("BENEFITS")
    st.markdown("- **Operational focus:** gains curve converts ranking into a contact plan.\n- **Transparent policy:** cost table ties threshold to error costs.\n"
                "- **Honest evidence:** grouped split, one-time test, bootstrap CIs, temporal holdout.\n- **Explainability:** SHAP supports human conversations.\n"
                "- **Operational readiness:** calibration, PSI drift, replay, and pilot protocol.\n- **Reproducibility:** one saved pipeline, small repo footprint.")
    st.markdown(f"Complete methodology, output guide, and change log: [project guide]({REPOSITORY_URL}/blob/main/docs/PROJECT_GUIDE.md).")


PAGES = {
    "Overview": render_overview,
    "Risk Prediction": render_prediction,
    "Model Insights": render_model_insights,
    "Production": render_production,
    "User Guide": render_user_guide,
    "About": render_about,
}
PAGES[page]()
footer()
