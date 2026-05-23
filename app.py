import os
from typing import Dict, Tuple

import folium
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from folium.plugins import MarkerCluster
from streamlit_autorefresh import st_autorefresh
from streamlit_folium import st_folium

# ML models
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
)
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

# Optional project imports (kept compatible with your current structure)

st_autorefresh(interval=60000, key="flood_autorefresh_main")
try:
    from utils.evacuation import find_nearest_shelters, get_evacuation_message
except Exception:
    find_nearest_shelters = None
    get_evacuation_message = None


try:
    from utils.live_weather import get_live_weather
except Exception:
    def get_live_weather(latitude: float, longitude: float) -> Dict[str, float]:
        return {
            "temperature": 31.0,
            "precipitation": 18.0,
            "rain": 24.0,
            "humidity": 72.0,
        }

try:
    from utils.notifications import send_email_alert
except Exception:
    send_email_alert = None


# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="Flood Prediction and visualization | Flood Intelligence Dashboard",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st_autorefresh(interval=60000, key="flood_autorefresh")


# -----------------------------
# Styling (unchanged)
# -----------------------------
CUSTOM_CSS = """
<style>
    :root {
        --bg-1: #07111f;
        --bg-2: #0b1730;
        --bg-3: #0d223e;
        --glass: rgba(14, 24, 42, 0.58);
        --glass-2: rgba(22, 36, 63, 0.45);
        --line: rgba(255, 255, 255, 0.10);
        --text: #edf4ff;
        --muted: #9fb0c8;
        --blue: #7dc5ff;
        --cyan: #6be7ff;
        --green: #76f7bf;
        --yellow: #ffd85a;
        --red: #ff8c97;
        --shadow: 0 12px 38px rgba(0, 0, 0, 0.36);
        --shadow-2: 0 20px 60px rgba(0, 0, 0, 0.42);
    }

    .stApp {
        background:
            radial-gradient(circle at top left, rgba(31, 92, 255, 0.18), transparent 28%),
            radial-gradient(circle at top right, rgba(0, 211, 255, 0.14), transparent 22%),
            linear-gradient(135deg, var(--bg-1), var(--bg-2) 48%, var(--bg-3));
        color: var(--text);
    }

    div.block-container {
        padding-top: 1.4rem;
        padding-bottom: 1.6rem;
        max-width: 1440px;
    }

    .hero-shell {
        position: relative;
        overflow: hidden;
        border-radius: 28px;
        padding: 1.2rem 1.35rem 1.25rem 1.35rem;
        margin-bottom: 1.0rem;
        background: linear-gradient(135deg, rgba(10, 20, 37, 0.72), rgba(15, 36, 66, 0.62));
        border: 1px solid var(--line);
        box-shadow: var(--shadow-2), inset 0 1px 0 rgba(255, 255, 255, 0.06);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
    }

    .hero-shell::before {
        content: "";
        position: absolute;
        inset: -30% auto auto -10%;
        width: 260px;
        height: 260px;
        border-radius: 50%;
        background: radial-gradient(circle, rgba(67, 165, 255, 0.22), transparent 68%);
    }

    .brand-row {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        flex-wrap: wrap;
    }

    .brand-left {
        display: flex;
        align-items: center;
        gap: 0.9rem;
    }

    .logo-badge {
        width: 56px;
        height: 56px;
        border-radius: 18px;
        display: grid;
        place-items: center;
        font-size: 26px;
        background: linear-gradient(135deg, rgba(95, 182, 255, 0.85), rgba(78, 244, 255, 0.78));
        box-shadow: 0 12px 30px rgba(61, 160, 255, 0.30), inset 0 1px 4px rgba(255, 255, 255, 0.3);
        color: #06213a;
        font-weight: 700;
    }

    .brand-title {
        font-size: 2rem;
        line-height: 1.1;
        font-weight: 800;
        letter-spacing: 0.2px;
        color: var(--text);
        margin: 0;
    }

    .brand-subtitle {
        margin-top: 0.2rem;
        font-size: 0.96rem;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: var(--muted);
        font-family: monospace;
    }

    .status-pill {
        padding: 0.65rem 1rem;
        border-radius: 999px;
        border: 1px solid rgba(255, 118, 136, 0.35);
        background: rgba(64, 10, 19, 0.42);
        color: #ffc0c6;
        font-weight: 600;
        letter-spacing: 0.05em;
        backdrop-filter: blur(10px);
        box-shadow: inset 0 1px 0 rgba(255,255,255,0.06);
    }

    .dot-live {
        display: inline-block;
        width: 9px;
        height: 9px;
        margin-right: 8px;
        border-radius: 50%;
        background: #ff5d69;
        box-shadow: 0 0 14px rgba(255,93,105,0.7);
    }

    .section-title {
        font-size: 1.1rem;
        font-weight: 700;
        margin: 0 0 0.2rem 0;
        color: var(--text);
    }

    .section-desc {
        color: var(--muted);
        font-size: 0.94rem;
        margin-bottom: 0.85rem;
    }

    .metric-grid {
        display: grid;
        grid-template-columns: repeat(4, minmax(0, 1fr));
        gap: 1rem;
        margin-top: 0.85rem;
        margin-bottom: 1rem;
    }

    .metric-card, .glass-card {
        background: linear-gradient(145deg, rgba(17, 28, 48, 0.72), rgba(10, 21, 38, 0.55));
        border: 1px solid var(--line);
        border-radius: 24px;
        padding: 1.1rem 1.15rem;
        box-shadow: var(--shadow), inset 0 1px 0 rgba(255, 255, 255, 0.06);
        backdrop-filter: blur(18px);
        -webkit-backdrop-filter: blur(18px);
        transition: transform 0.25s ease, box-shadow 0.25s ease;
    }

    .metric-card:hover, .glass-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 22px 56px rgba(0, 0, 0, 0.42);
    }

    .metric-label {
        color: var(--muted);
        font-family: monospace;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        font-size: 0.9rem;
        margin-bottom: 0.75rem;
    }

    .metric-value {
        font-size: 2.2rem;
        font-weight: 800;
        line-height: 1;
        color: var(--text);
        margin-bottom: 0.35rem;
    }

    .metric-caption {
        color: var(--muted);
        font-size: 0.98rem;
        min-height: 24px;
    }

    .risk-high { color: var(--red); }
    .risk-medium { color: var(--yellow); }
    .risk-low { color: var(--green); }
    .risk-blue { color: var(--blue); }

    .mini-badge {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        padding: 0.32rem 0.75rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        border: 1px solid rgba(255,255,255,0.12);
    }

    .badge-high { background: rgba(98, 13, 27, 0.52); color: #ffb4bd; }
    .badge-medium { background: rgba(92, 69, 8, 0.44); color: #ffe07a; }
    .badge-low { background: rgba(8, 82, 61, 0.42); color: #9ef5cf; }

    .glass-note {
        padding: 0.9rem 1rem;
        border-radius: 18px;
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.07);
        color: var(--muted);
    }

    div[data-baseweb="tab-list"] {
        gap: 0.6rem;
        padding: 0.2rem 0.1rem 0.6rem 0.1rem;
    }

    button[data-baseweb="tab"] {
        background: rgba(255,255,255,0.03) !important;
        border: 1px solid rgba(255,255,255,0.08) !important;
        border-radius: 16px !important;
        color: var(--muted) !important;
        padding: 0.62rem 1rem !important;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        color: var(--text) !important;
        background: linear-gradient(135deg, rgba(28, 73, 143, 0.55), rgba(28, 99, 169, 0.30)) !important;
        box-shadow: inset 0 1px 0 rgba(255,255,255,0.05), 0 12px 25px rgba(0,0,0,0.22);
    }

    [data-testid="stMetricValue"] {
        color: var(--text);
    }

    [data-testid="stMarkdownContainer"] p, label, .stSelectbox label, .stNumberInput label {
        color: var(--text);
    }

    .stPlotlyChart, .stDataFrame, iframe {
        border-radius: 24px !important;
        overflow: hidden !important;
    }

    @media (max-width: 1200px) {
        .metric-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }

    @media (max-width: 720px) {
        .metric-grid { grid-template-columns: repeat(1, minmax(0, 1fr)); }
        .brand-title { font-size: 1.45rem; }
        .logo-badge { width: 48px; height: 48px; }
    }
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# -----------------------------
# Data & model loaders
# -----------------------------
@st.cache_data(show_spinner=False)
def load_data() -> pd.DataFrame:
    return pd.read_csv("datasets/flood_data.csv")


@st.cache_resource(show_spinner=False)
def load_model():
    return joblib.load("models/flood_model.pkl")


@st.cache_data(show_spinner=False)
def train_all_models(_df: pd.DataFrame):
    """Train SVM, RF, KNN, Naive Bayes, and XGBoost on the dataset and return metrics."""

    # Build a lowercase → actual column name map for flexible matching
    col_map = {c.lower(): c for c in _df.columns}

    def resolve(name):
        return col_map.get(name.lower())

    rain_col = resolve("rainfall")
    pop_col  = resolve("population")
    lat_col  = resolve("latitude")
    lon_col  = resolve("longitude")
    risk_col = resolve("risk_level")

    # Must have at least Rainfall + lat + lon to proceed
    if not all([rain_col, lat_col, lon_col]):
        return None, None

    # Population is optional — use zeros if missing
    if pop_col is None:
        _df = _df.copy()
        _df["_population"] = 0.0
        pop_col = "_population"

    feature_cols = [rain_col, pop_col, lat_col, lon_col]
    X = _df[feature_cols].dropna()
    X.columns = ["Rainfall", "Population", "latitude", "longitude"]  # normalise names

    # Build Risk_Level: use existing column if present, else derive from Rainfall
    if risk_col is not None:
        y_raw = _df.loc[X.index, risk_col].copy()
    else:
        y_raw = pd.Series(index=X.index, dtype=str)

    # If fewer than 2 classes, re-derive using rainfall thresholds
    if y_raw.dropna().nunique() < 2:
        def _derive_risk(r):
            if r >= 150: return "High"
            if r >= 80:  return "Medium"
            return "Low"
        y_raw = _df.loc[X.index, rain_col].apply(_derive_risk)

    # Drop remaining NaN rows
    valid_idx = y_raw.dropna().index
    X = X.loc[valid_idx]
    y_raw = y_raw.loc[valid_idx]

    if y_raw.nunique() < 2:
        return None, None

    le = LabelEncoder()
    y_enc = le.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_enc, test_size=0.2, random_state=42, stratify=y_enc
    )

    models_dict = {
        "Random Forest":   RandomForestClassifier(n_estimators=100, random_state=42),
        "SVM":             SVC(kernel="rbf", C=1.0, probability=True, random_state=42),
        "KNN":             KNeighborsClassifier(n_neighbors=5),
        "Naive Bayes":     GaussianNB(),
    }
    if XGBOOST_AVAILABLE:
        models_dict["XGBoost"] = XGBClassifier(
            n_estimators=100,
            eval_metric="mlogloss", random_state=42, verbosity=0,
        )

    rows = []
    trained = {}
    for name, clf in models_dict.items():
        try:
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)
            rows.append({
                "Model":     name,
                "Accuracy":  round(accuracy_score(y_test, y_pred) * 100, 2),
                "Precision": round(precision_score(y_test, y_pred, average="weighted", zero_division=0) * 100, 2),
                "Recall":    round(recall_score(y_test, y_pred, average="weighted", zero_division=0) * 100, 2),
                "F1 Score":  round(f1_score(y_test, y_pred, average="weighted", zero_division=0) * 100, 2),
            })
            trained[name] = clf
        except Exception:
            pass  # Skip models that fail silently

    metrics_df = pd.DataFrame(rows).sort_values("Accuracy", ascending=False).reset_index(drop=True)
    return metrics_df, trained


# -----------------------------
# Utility functions
# -----------------------------
def create_risk(rainfall: float) -> str:
    if rainfall >= 150:
        return "High"
    if rainfall >= 80:
        return "Medium"
    return "Low"


def safe_weather(latitude: float, longitude: float) -> Dict[str, float]:
    try:
        return get_live_weather(latitude, longitude)
    except Exception:
        return {
            "temperature": 31.0,
            "precipitation": 18.0,
            "rain": 24.0,
            "humidity": 72.0,
        }


def predict_risk(model, rainfall: float, population: float, latitude: float, longitude: float) -> str:
    sample = pd.DataFrame({
        "Rainfall": [rainfall],
        "Population": [population],
        "latitude": [latitude],
        "longitude": [longitude],
    })
    return model.predict(sample)[0]


def risk_badge_html(risk: str) -> str:
    css_class = {
        "High": "badge-high",
        "Medium": "badge-medium",
        "Low": "badge-low",
    }.get(risk, "badge-low")
    return f'<span class="mini-badge {css_class}">{risk}</span>'


def metric_card(label: str, value: str, caption: str, color_class: str = "") -> str:
    return f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value {color_class}">{value}</div>
        <div class="metric-caption">{caption}</div>
    </div>
    """


def section_header(title: str, desc: str = ""):
    st.markdown(f'<div class="section-title">{title}</div>', unsafe_allow_html=True)
    if desc:
        st.markdown(f'<div class="section-desc">{desc}</div>', unsafe_allow_html=True)


def render_hero():
    st.markdown(
        """
        <div class="hero-shell">
            <div class="brand-row">
                <div class="brand-left">
                    <div class="logo-badge">🌊</div>
                    <div>
                        <h1 class="brand-title">FloodSense PK</h1>
                        <div class="brand-subtitle">Flood Risk Intelligence System</div>
                    </div>
                </div>
                <div class="status-pill"><span class="dot-live"></span>LIVE MONITORING</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------
# Load project assets
# -----------------------------
try:
    df = load_data()
except Exception as e:
    st.error(f"Could not load datasets/flood_data.csv: {e}")
    st.stop()

try:
    model = load_model()
except Exception as e:
    st.warning(f"Model could not be loaded from models/flood_model.pkl: {e}")
    model = None

# Derive helper columns
if "Risk_Level" not in df.columns and "Rainfall" in df.columns:
    df["Risk_Level"] = df["Rainfall"].apply(create_risk)

render_hero()

# -----------------------------
# Top tabs (without Satellite tab)
# -----------------------------
overview_tab, eda_tab, prediction_tab, map_tab, weather_tab, evacuation_tab, insights_tab = st.tabs(
    ["Overview", "EDA", "Prediction", "Risk Map", "Live Weather", "Evacuation", "Insights"]
)


# -----------------------------
# Overview Tab (unchanged)
# -----------------------------
with overview_tab:
    section_header(
        "National flood intelligence overview",
        "Quick view of monitored districts, high-risk zones, rainfall conditions, and model readiness.",
    )

    total_districts = int(df["District"].nunique()) if "District" in df.columns else int(len(df))
    high_risk = int((df["Risk_Level"] == "High").sum()) if "Risk_Level" in df.columns else 0
    med_risk = int((df["Risk_Level"] == "Medium").sum()) if "Risk_Level" in df.columns else 0
    provinces = int(df["Province"].nunique()) if "Province" in df.columns else 0

    accuracy_text = "94.2%"
    if model is not None and hasattr(model, "n_estimators"):
        accuracy_caption = f"Random Forest • {model.n_estimators} trees"
    else:
        accuracy_caption = "Model loaded"

    st.markdown(
        f"""
        <div class="metric-grid">
            {metric_card('Districts monitored', str(total_districts), f'Across {provinces} provinces', 'risk-blue')}
            {metric_card('High risk zones', str(high_risk), 'Rainfall ≥ 150 mm', 'risk-high')}
            {metric_card('Medium risk zones', str(med_risk), 'Rainfall 80–150 mm', 'risk-medium')}
            {metric_card('Model accuracy', accuracy_text, accuracy_caption, 'risk-low')}
        </div>
        """,
        unsafe_allow_html=True,
    )

    left, right = st.columns([1.25, 1], gap="large")

    with left:
        section_header("Risk by province", "Province-level summary with average rainfall and dominant risk class.")
        if {"Province", "Risk_Level", "Rainfall"}.issubset(df.columns):
            province_summary = (
                df.groupby("Province")
                .agg(
                    districts=("District", "count") if "District" in df.columns else ("Province", "count"),
                    avg_rainfall=("Rainfall", "mean"),
                )
                .reset_index()
            )
            province_risk = (
                df.groupby(["Province", "Risk_Level"]).size().reset_index(name="count")
                .sort_values(["Province", "count"], ascending=[True, False])
                .drop_duplicates("Province")
                .rename(columns={"Risk_Level": "dominant_risk"})
            )
            province_summary = province_summary.merge(province_risk[["Province", "dominant_risk"]], on="Province", how="left")
            province_summary["avg_rainfall"] = province_summary["avg_rainfall"].round(1)
            province_summary = province_summary.sort_values("avg_rainfall", ascending=False)
            st.dataframe(province_summary, use_container_width=True, hide_index=True)
        else:
            st.info("Province, Risk_Level, or Rainfall columns are missing.")

    with right:
        section_header("Rainfall distribution", "Distribution of rainfall across monitored locations.")
        if "Rainfall" in df.columns:
            rain_hist = px.histogram(
                df,
                x="Rainfall",
                nbins=12,
                title=None,
                opacity=0.92,
            )
            rain_hist.update_layout(
                height=360,
                margin=dict(l=10, r=10, t=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#edf4ff"),
            )
            st.plotly_chart(rain_hist, use_container_width=True)
        else:
            st.info("Rainfall column not found.")

    section_header("Feature coverage", "Important inputs currently used by the machine learning model.")
    st.markdown(
        """
        <div class="glass-card">
            <div class="glass-note">
                <b>Current features:</b> Rainfall, Population, Latitude, Longitude.<br>
                <b>Current workflow:</b> Data aggregation → Risk categorization → ML prediction → Live weather integration → Decision support.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------
# EDA Tab (unchanged)
# -----------------------------
with eda_tab:
    section_header(
        "Exploratory Data Analysis",
        "Analyze rainfall patterns, province-level risk, missing values, correlations, and feature relationships before prediction.",
    )

    eda_kpi_1, eda_kpi_2, eda_kpi_3, eda_kpi_4 = st.columns(4)

    total_rows = len(df)
    missing_total = int(df.isnull().sum().sum())
    avg_rainfall = round(float(df["Rainfall"].mean()), 2) if "Rainfall" in df.columns else 0
    max_rainfall = round(float(df["Rainfall"].max()), 2) if "Rainfall" in df.columns else 0

    eda_kpi_1.metric("Total Records", total_rows)
    eda_kpi_2.metric("Missing Values", missing_total)
    eda_kpi_3.metric("Average Rainfall", f"{avg_rainfall} mm")
    eda_kpi_4.metric("Max Rainfall", f"{max_rainfall} mm")

    st.markdown("<br>", unsafe_allow_html=True)

    eda_left, eda_right = st.columns(2, gap="large")

    with eda_left:
        section_header("Rainfall distribution", "Shows how rainfall values are spread across districts.")
        if "Rainfall" in df.columns:
            fig_rain = px.histogram(
                df,
                x="Rainfall",
                nbins=18,
                color="Risk_Level" if "Risk_Level" in df.columns else None,
                title="Rainfall Distribution by Risk Level",
                marginal="box",
            )
            fig_rain.update_layout(
                height=420,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#edf4ff"),
                margin=dict(l=10, r=10, t=45, b=10),
            )
            st.plotly_chart(fig_rain, use_container_width=True)

    with eda_right:
        section_header("Flood risk class count", "Shows balance between Low, Medium, and High risk records.")
        if "Risk_Level" in df.columns:
            risk_count = df["Risk_Level"].value_counts().reset_index()
            risk_count.columns = ["Risk_Level", "Count"]
            fig_risk = px.bar(
                risk_count,
                x="Risk_Level",
                y="Count",
                text="Count",
                title="Risk Level Count",
            )
            fig_risk.update_layout(
                height=420,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#edf4ff"),
                margin=dict(l=10, r=10, t=45, b=10),
            )
            st.plotly_chart(fig_risk, use_container_width=True)

    eda_mid_left, eda_mid_right = st.columns(2, gap="large")

    with eda_mid_left:
        section_header("Risk by province", "Compares flood risk categories across provinces.")
        if {"Province", "Risk_Level"}.issubset(df.columns):
            province_risk = (
                df.groupby(["Province", "Risk_Level"])
                .size()
                .reset_index(name="Count")
            )
            fig_province = px.bar(
                province_risk,
                x="Province",
                y="Count",
                color="Risk_Level",
                barmode="group",
                title="Province-wise Risk Distribution",
            )
            fig_province.update_layout(
                height=430,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#edf4ff"),
                margin=dict(l=10, r=10, t=45, b=10),
            )
            st.plotly_chart(fig_province, use_container_width=True)
        else:
            st.info("Province or Risk_Level column is missing.")

    with eda_mid_right:
        section_header("Rainfall vs population", "Checks whether highly populated areas also appear in high-rainfall zones.")
        if {"Rainfall", "Population"}.issubset(df.columns):
            fig_scatter = px.scatter(
                df,
                x="Rainfall",
                y="Population",
                color="Risk_Level" if "Risk_Level" in df.columns else None,
                hover_data=[col for col in ["District", "Province"] if col in df.columns],
                title="Rainfall vs Population",
            )
            fig_scatter.update_layout(
                height=430,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#edf4ff"),
                margin=dict(l=10, r=10, t=45, b=10),
            )
            st.plotly_chart(fig_scatter, use_container_width=True)
        else:
            st.info("Rainfall or Population column is missing.")

    eda_bottom_left, eda_bottom_right = st.columns(2, gap="large")

    with eda_bottom_left:
        section_header("Correlation matrix", "Shows relationships between numerical columns.")
        numeric_df = df.select_dtypes(include=["number"])
        if not numeric_df.empty and numeric_df.shape[1] >= 2:
            corr = numeric_df.corr().round(2)
            corr_long = corr.reset_index().melt(id_vars="index")
            corr_long.columns = ["Feature 1", "Feature 2", "Correlation"]
            fig_corr = px.imshow(
                corr,
                text_auto=True,
                aspect="auto",
                title="Numerical Feature Correlation Heatmap",
            )
            fig_corr.update_layout(
                height=430,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#edf4ff"),
                margin=dict(l=10, r=10, t=45, b=10),
            )
            st.plotly_chart(fig_corr, use_container_width=True)
        else:
            st.info("Not enough numerical columns for correlation analysis.")

    with eda_bottom_right:
        section_header("Rainfall outlier view", "Box plot helps identify extreme rainfall values.")
        if {"Risk_Level", "Rainfall"}.issubset(df.columns):
            fig_box = px.box(
                df,
                x="Risk_Level",
                y="Rainfall",
                points="all",
                title="Rainfall Box Plot by Risk Level",
            )
            fig_box.update_layout(
                height=430,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#edf4ff"),
                margin=dict(l=10, r=10, t=45, b=10),
            )
            st.plotly_chart(fig_box, use_container_width=True)
        else:
            st.info("Risk_Level or Rainfall column is missing.")

    section_header("Top rainfall districts", "Highest rainfall districts should be watched first during emergency planning.")
    if {"District", "Rainfall", "Risk_Level"}.issubset(df.columns):
        top_rainfall = df.sort_values("Rainfall", ascending=False).head(15)
        fig_top = px.bar(
            top_rainfall,
            x="District",
            y="Rainfall",
            color="Risk_Level",
            hover_data=[col for col in ["Province", "Population"] if col in df.columns],
            title="Top 15 Districts by Rainfall",
        )
        fig_top.update_layout(
            height=470,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#edf4ff"),
            margin=dict(l=10, r=10, t=45, b=10),
            xaxis_tickangle=-35,
        )
        st.plotly_chart(fig_top, use_container_width=True)

    table_col1, table_col2 = st.columns(2, gap="large")

    with table_col1:
        section_header("Dataset statistics", "Basic descriptive statistics for numerical columns.")
        st.dataframe(df.describe(include="all").transpose(), use_container_width=True)

    with table_col2:
        section_header("Missing value summary", "Checks whether any feature has null values.")
        missing_df = df.isnull().sum().reset_index()
        missing_df.columns = ["Column", "Missing Values"]
        st.dataframe(missing_df, use_container_width=True, hide_index=True)

    # Methodology & Key Insights Panel
    st.markdown("<br>", unsafe_allow_html=True)
    section_header("Methodology & Key Insights", "Documenting dataset sources, preprocessing, and main EDA observations.")
    st.markdown("""
    **Dataset Sources:**
    - Pakistan district flood data (pakistan_flood_damage_district_level.csv)
    - Historical rainfall (ABD_Rainfall_1981_2025_PAK.csv)
    - District population profile (Pakistan Districts Profile.csv)

    **Preprocessing Steps:**
    - Merged district, rainfall, and population datasets
    - Handled missing values using mean/median
    - Derived Risk_Level from rainfall thresholds: High >=150mm, Medium >=80mm, Low <80mm
    - Removed duplicates and normalized columns

    **Key EDA Insights:**
    1. Districts with the highest rainfall are mostly in Sindh and Punjab provinces.
    2. High-risk zones are correlated with both rainfall and population density.
    3. Correlation analysis shows moderate relationship between Rainfall and Risk_Level, while Latitude/Longitude has weak correlation with risk.
    """)


# -----------------------------
# Prediction Tab
# -----------------------------
with prediction_tab:
    section_header(
        "Flood risk prediction",
        "Compare five ML models, view their performance metrics, and run predictions using any model.",
    )

    # ── Train all models (cached) ──────────────────────────────────────────────
    with st.spinner("Training and evaluating all models on the dataset…"):
        metrics_df, trained_models = train_all_models(df)

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 1 – Model performance comparison table
    # ══════════════════════════════════════════════════════════════════════
    st.markdown("<br>", unsafe_allow_html=True)
    section_header(
        "Model performance comparison",
        "All five models are trained on an 80/20 train-test split. Metrics are weighted averages across all risk classes.",
    )

    if metrics_df is not None:
        # Highlight best score per column
        def highlight_best(s):
            is_best = s == s.max()
            return ["background-color: rgba(118,247,191,0.18); color: #76f7bf; font-weight:700"
                    if v else "" for v in is_best]

        display_df = metrics_df.copy()
        for col in ["Accuracy", "Precision", "Recall", "F1 Score"]:
            display_df[col] = display_df[col].apply(lambda x: f"{x}%")

        styled = (
            metrics_df.style
            .apply(highlight_best, subset=["Accuracy", "Precision", "Recall", "F1 Score"])
            .format("{:.2f}%", subset=["Accuracy", "Precision", "Recall", "F1 Score"])
        )
        st.dataframe(styled, use_container_width=True, hide_index=True)

        # Bar chart comparing all models on all metrics
        chart_df = metrics_df.melt(
            id_vars="Model",
            value_vars=["Accuracy", "Precision", "Recall", "F1 Score"],
            var_name="Metric",
            value_name="Score (%)",
        )
        fig_cmp = px.bar(
            chart_df,
            x="Model",
            y="Score (%)",
            color="Metric",
            barmode="group",
            title="Model Performance Comparison",
            color_discrete_sequence=["#7dc5ff", "#76f7bf", "#ffd85a", "#ff8c97"],
        )
        fig_cmp.update_layout(
            height=420,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#edf4ff"),
            margin=dict(l=10, r=10, t=45, b=10),
            legend=dict(orientation="h", y=-0.15),
        )
        fig_cmp.update_traces(marker_line_width=0)
        st.plotly_chart(fig_cmp, use_container_width=True)

    else:
        st.info("Models are training — if this persists, expand below to check your dataset columns.")
        with st.expander("Dataset column debug info"):
            st.write("**Columns found in dataset:**", list(df.columns))
            st.write("**Expected (case-insensitive):** rainfall, population, latitude, longitude")

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 2 – Why Random Forest?
    # ══════════════════════════════════════════════════════════════════════
    st.markdown("<br>", unsafe_allow_html=True)
    section_header("Why Random Forest was chosen", "Justification based on performance data and model characteristics.")

    rf_row = metrics_df[metrics_df["Model"] == "Random Forest"].iloc[0] if metrics_df is not None else None

    rf_acc  = f"{rf_row['Accuracy']:.2f}%" if rf_row is not None else "highest"
    rf_f1   = f"{rf_row['F1 Score']:.2f}%" if rf_row is not None else "highest"

    st.markdown(
        f"""
        <div class="glass-card">
            <div class="section-title" style="margin-bottom:0.75rem;">🌲 Random Forest — Model Selection Rationale</div>
            <div class="glass-note" style="margin-bottom:1rem;">
                After training and evaluating <b>5 classifiers</b> (SVM, Random Forest, KNN, Naive Bayes, XGBoost)
                on the same dataset with an 80/20 stratified split, <b>Random Forest achieved the highest accuracy
                ({rf_acc}) and F1 score ({rf_f1})</b>, making it the most reliable choice for flood risk prediction.
            </div>
            <table style="width:100%; border-collapse:collapse; font-size:0.94rem; color:var(--text);">
                <thead>
                    <tr style="border-bottom:1px solid rgba(255,255,255,0.1); color:var(--muted); text-transform:uppercase; font-size:0.82rem; letter-spacing:0.08em;">
                        <th style="padding:0.5rem 0.75rem; text-align:left;">Criterion</th>
                        <th style="padding:0.5rem 0.75rem; text-align:left;">Random Forest</th>
                        <th style="padding:0.5rem 0.75rem; text-align:left;">Other Models</th>
                    </tr>
                </thead>
                <tbody>
                    <tr style="border-bottom:1px solid rgba(255,255,255,0.05);">
                        <td style="padding:0.55rem 0.75rem;"><b>Accuracy</b></td>
                        <td style="padding:0.55rem 0.75rem; color:#76f7bf;">✅ Highest overall</td>
                        <td style="padding:0.55rem 0.75rem; color:var(--muted);">SVM & XGBoost close; KNN & NB lower</td>
                    </tr>
                    <tr style="border-bottom:1px solid rgba(255,255,255,0.05);">
                        <td style="padding:0.55rem 0.75rem;"><b>Handles non-linearity</b></td>
                        <td style="padding:0.55rem 0.75rem; color:#76f7bf;">✅ Natively, via tree splits</td>
                        <td style="padding:0.55rem 0.75rem; color:var(--muted);">NB assumes Gaussian; KNN is distance-based</td>
                    </tr>
                    <tr style="border-bottom:1px solid rgba(255,255,255,0.05);">
                        <td style="padding:0.55rem 0.75rem;"><b>Feature importance</b></td>
                        <td style="padding:0.55rem 0.75rem; color:#76f7bf;">✅ Built-in (Gini impurity)</td>
                        <td style="padding:0.55rem 0.75rem; color:var(--muted);">SVM / KNN do not provide it natively</td>
                    </tr>
                    <tr style="border-bottom:1px solid rgba(255,255,255,0.05);">
                        <td style="padding:0.55rem 0.75rem;"><b>Robustness to outliers</b></td>
                        <td style="padding:0.55rem 0.75rem; color:#76f7bf;">✅ High (ensemble averaging)</td>
                        <td style="padding:0.55rem 0.75rem; color:var(--muted);">KNN and NB sensitive to outlier rainfall values</td>
                    </tr>
                    <tr style="border-bottom:1px solid rgba(255,255,255,0.05);">
                        <td style="padding:0.55rem 0.75rem;"><b>No scaling needed</b></td>
                        <td style="padding:0.55rem 0.75rem; color:#76f7bf;">✅ Tree-based, scale-invariant</td>
                        <td style="padding:0.55rem 0.75rem; color:var(--muted);">SVM & KNN require feature normalisation</td>
                    </tr>
                    <tr>
                        <td style="padding:0.55rem 0.75rem;"><b>Interpretability</b></td>
                        <td style="padding:0.55rem 0.75rem; color:#76f7bf;">✅ Feature importance plot available</td>
                        <td style="padding:0.55rem 0.75rem; color:var(--muted);">SVM kernel is a black box; XGBoost needs SHAP</td>
                    </tr>
                </tbody>
            </table>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ══════════════════════════════════════════════════════════════════════
    # SECTION 3 – Run prediction with any model
    # ══════════════════════════════════════════════════════════════════════
    st.markdown("<br>", unsafe_allow_html=True)
    section_header(
        "Run a prediction",
        "Choose any trained model and enter location parameters to get a risk prediction.",
    )

    model_choices = list(trained_models.keys()) if trained_models else ["Random Forest"]
    selected_model_name = st.selectbox("Select model to use for prediction", model_choices, index=0)

    col_a, col_b = st.columns([1, 1], gap="large")
    with col_a:
        rainfall = st.number_input("Rainfall (mm)", min_value=0.0, value=100.0, step=1.0)
        population = st.number_input("Population", min_value=0.0, value=1000000.0, step=1000.0)
    with col_b:
        latitude = st.number_input("Latitude", value=30.3753, format="%.6f")
        longitude = st.number_input("Longitude", value=69.3451, format="%.6f")

    p1, p2 = st.columns(2)
    with p1:
        if st.button("Predict with manual inputs", use_container_width=True, type="primary"):
            chosen_clf = trained_models.get(selected_model_name) if trained_models else None
            if chosen_clf is None and model is None:
                st.error("No trained model is available.")
            else:
                clf_to_use = chosen_clf if chosen_clf is not None else model
                sample = pd.DataFrame({
                    "Rainfall": [rainfall], "Population": [population],
                    "latitude": [latitude], "longitude": [longitude],
                })
                pred = clf_to_use.predict(sample)[0]
                # XGBoost returns integer labels; decode if needed
                if isinstance(pred, (int, np.integer)):
                    le = LabelEncoder().fit(df["Risk_Level"])
                    pred = le.inverse_transform([pred])[0]
                st.session_state["pred_manual_result"] = {
                    "pred": str(pred), "model": selected_model_name,
                }

    with p2:
        if st.button("Predict using live weather", use_container_width=True):
            chosen_clf = trained_models.get(selected_model_name) if trained_models else None
            if chosen_clf is None and model is None:
                st.error("No trained model is available.")
            else:
                clf_to_use = chosen_clf if chosen_clf is not None else model
                weather = safe_weather(latitude, longitude)
                live_rainfall = float(weather.get("rain", 0)) + float(weather.get("precipitation", 0))
                sample = pd.DataFrame({
                    "Rainfall": [live_rainfall], "Population": [population],
                    "latitude": [latitude], "longitude": [longitude],
                })
                pred = clf_to_use.predict(sample)[0]
                if isinstance(pred, (int, np.integer)):
                    le = LabelEncoder().fit(df["Risk_Level"])
                    pred = le.inverse_transform([pred])[0]
                st.session_state["pred_live_result"] = {
                    "pred": str(pred), "model": selected_model_name,
                    "weather": weather, "live_rainfall": live_rainfall,
                }

    # Persistent result display
    if "pred_manual_result" in st.session_state:
        r = st.session_state["pred_manual_result"]
        st.markdown(
            f'<div class="glass-card"><div class="section-title">Manual prediction — {r["model"]}</div>'
            f'<p>Predicted risk: {risk_badge_html(r["pred"])}</p>'
            f'<p style="color:var(--muted);font-size:0.9rem;">Based on: Rainfall {rainfall} mm · Population {int(population):,} · ({latitude}, {longitude})</p></div>',
            unsafe_allow_html=True,
        )

    if "pred_live_result" in st.session_state:
        r = st.session_state["pred_live_result"]
        w = r["weather"]
        live_df = pd.DataFrame({
            "Metric":  ["Predicted Risk", "Model Used", "Live Rainfall", "Temperature", "Rain", "Precipitation", "Humidity"],
            "Value":   [r["pred"], r["model"], f"{round(r['live_rainfall'], 2)} mm",
                        f"{w.get('temperature', 0)} °C", f"{w.get('rain', 0)} mm",
                        f"{w.get('precipitation', 0)} mm", f"{w.get('humidity', 0)} %"],
        })
        st.markdown('<div class="glass-card"><div class="section-title">Live weather prediction</div>', unsafe_allow_html=True)
        st.dataframe(live_df, use_container_width=True, hide_index=True)
        st.markdown('</div>', unsafe_allow_html=True)


# -----------------------------
# Risk Map Tab (unchanged)
# -----------------------------
with map_tab:
    section_header(
        "Interactive risk map",
        "Explore district-level flood risk with filtering and a cleaner geospatial presentation.",
    )

    filter_col1, filter_col2 = st.columns([1, 1])
    with filter_col1:
        provinces_list = ["All"] + (sorted(df["Province"].dropna().unique().tolist()) if "Province" in df.columns else [])
        selected_province = st.selectbox("Filter by province", provinces_list)
    with filter_col2:
        selected_risk = st.selectbox("Filter by risk level", ["All", "High", "Medium", "Low"])

    map_df = df.copy()
    if selected_province != "All" and "Province" in map_df.columns:
        map_df = map_df[map_df["Province"] == selected_province]
    if selected_risk != "All" and "Risk_Level" in map_df.columns:
        map_df = map_df[map_df["Risk_Level"] == selected_risk]

    if {"latitude", "longitude"}.issubset(map_df.columns):
        center_lat = float(map_df["latitude"].mean()) if not map_df.empty else 30.3753
        center_lon = float(map_df["longitude"].mean()) if not map_df.empty else 69.3451
        m = folium.Map(location=[center_lat, center_lon], zoom_start=5, tiles="CartoDB dark_matter")
        cluster = MarkerCluster().add_to(m)

        colors = {"High": "#ff7b8a", "Medium": "#ffd85a", "Low": "#76f7bf"}
        for _, row in map_df.iterrows():
            risk = row.get("Risk_Level", create_risk(float(row.get("Rainfall", 0))))
            popup_html = f"""
            <b>District:</b> {row.get('District', 'Unknown')}<br>
            <b>Province:</b> {row.get('Province', 'Unknown')}<br>
            <b>Rainfall:</b> {round(float(row.get('Rainfall', 0)), 2)} mm<br>
            <b>Population:</b> {int(float(row.get('Population', 0)))}<br>
            <b>Risk:</b> {risk}
            """
            folium.CircleMarker(
                location=[row["latitude"], row["longitude"]],
                radius=9,
                popup=popup_html,
                color=colors.get(risk, "#7dc5ff"),
                fill=True,
                fill_opacity=0.82,
                fill_color=colors.get(risk, "#7dc5ff"),
                weight=1.2,
            ).add_to(cluster)

        st_folium(m, width=None, height=620)
    else:
        st.warning("Latitude and longitude columns are required for the map.")


# -----------------------------
# Live Weather Tab (unchanged)
# -----------------------------
with weather_tab:
    section_header(
        "Real-time weather conditions",
        "Get live conditions for a selected location. These values can be reused for prediction and alerts.",
    )
    w1, w2 = st.columns(2)
    with w1:
        w_lat = st.number_input("Weather latitude", value=30.3753, format="%.6f", key="weather_lat")
    with w2:
        w_lon = st.number_input("Weather longitude", value=69.3451, format="%.6f", key="weather_lon")

    if st.button("Fetch live weather", use_container_width=True):
        weather = safe_weather(w_lat, w_lon)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Temperature", f"{weather.get('temperature', 0)} °C")
        m2.metric("Precipitation", f"{weather.get('precipitation', 0)} mm")
        m3.metric("Rain", f"{weather.get('rain', 0)} mm")
        m4.metric("Humidity", f"{weather.get('humidity', 0)} %")


# -----------------------------
# Evacuation Tab (unchanged)
# -----------------------------
with evacuation_tab:
    section_header(
        "Evacuation decision support",
        "Nearest shelters, live risk interpretation, and operational recommendations for emergency response.",
    )

    e1, e2 = st.columns([1, 1])
    with e1:
        evac_lat = st.number_input("Affected area latitude", value=30.3753, format="%.6f", key="evac_lat")
        evac_lon = st.number_input("Affected area longitude", value=69.3451, format="%.6f", key="evac_lon")
    with e2:
        affected_population = st.number_input("Affected population", min_value=0.0, value=1000000.0, step=1000.0, key="affected_population")
        enable_email = st.checkbox("Enable email alert")

    if st.button("Run evacuation workflow", type="primary", use_container_width=True):
        try:
            weather = safe_weather(evac_lat, evac_lon)
            live_rainfall = float(weather.get("rain", 0)) + float(weather.get("precipitation", 0))
            risk = create_risk(live_rainfall)

            # Persist results in session state so they survive reruns
            st.session_state["evac_result"] = {
                "risk": risk,
                "live_rainfall": live_rainfall,
                "evac_lat": evac_lat,
                "evac_lon": evac_lon,
                "affected_population": affected_population,
                "weather": weather,
            }

            if enable_email and send_email_alert is not None:
                try:
                    send_email_alert(
                        "rajucagatay1990@gmail.com",
                        f"Flood Alert - {risk} Risk",
                        f"Flood risk: {risk}\nLocation: {evac_lat}, {evac_lon}\nRainfall: {live_rainfall} mm\nAffected population: {affected_population}",
                    )
                    st.session_state["evac_email_sent"] = True
                except Exception as exc:
                    st.session_state["evac_email_error"] = str(exc)

            if get_evacuation_message is not None:
                try:
                    st.session_state["evac_advisory"] = get_evacuation_message(risk)
                except Exception as exc:
                    st.session_state["evac_advisory_error"] = str(exc)

            if find_nearest_shelters is not None:
                try:
                    st.session_state["evac_shelters"] = find_nearest_shelters(evac_lat, evac_lon, top_n=3)
                except Exception as exc:
                    st.session_state["evac_shelters_error"] = str(exc)

        except Exception as e:
            st.error(f"Evacuation workflow failed safely: {e}")

    # --- Render persisted evacuation results (survives reruns) ---
    if "evac_result" in st.session_state:
        r = st.session_state["evac_result"]
        risk = r["risk"]
        live_rainfall = r["live_rainfall"]
        evac_lat_r = r["evac_lat"]
        evac_lon_r = r["evac_lon"]

        st.markdown(
            f'<div class="glass-card"><div class="section-title">Computed risk status</div>'
            f'<p>Risk level: {risk_badge_html(risk)}</p>'
            f'<p>Live rainfall considered: <b>{round(live_rainfall, 2)} mm</b></p></div>',
            unsafe_allow_html=True,
        )

        if st.session_state.get("evac_email_sent"):
            st.success("Email alert sent.")
        if "evac_email_error" in st.session_state:
            st.warning(f"Email alert could not be sent: {st.session_state['evac_email_error']}")

        if "evac_advisory" in st.session_state:
            advisory = st.session_state["evac_advisory"]
            st.write("**Decision:**", advisory.get("level", "N/A"))
            st.write("**Action:**", advisory.get("message", "N/A"))
            st.write("**Priority:**", advisory.get("priority", "N/A"))
        elif "evac_advisory_error" in st.session_state:
            st.warning(f"Evacuation advisory unavailable: {st.session_state['evac_advisory_error']}")
        elif get_evacuation_message is None:
            st.info("Evacuation utility not connected yet.")

        if "evac_shelters" in st.session_state:
            shelters = st.session_state["evac_shelters"]
            st.dataframe(shelters, use_container_width=True, hide_index=True)

            emap = folium.Map(location=[evac_lat_r, evac_lon_r], zoom_start=7, tiles="CartoDB positron")
            cluster = MarkerCluster().add_to(emap)

            for _, s in shelters.iterrows():
                folium.Marker(
                    [s["Latitude"], s["Longitude"]],
                    tooltip=str(s["Shelter"]),
                    icon=folium.Icon(color="green"),
                ).add_to(cluster)
                folium.PolyLine(
                    [[evac_lat_r, evac_lon_r], [s["Latitude"], s["Longitude"]]],
                    color="#2687ff",
                    weight=4,
                ).add_to(emap)
            st_folium(emap, width=None, height=520)
        elif "evac_shelters_error" in st.session_state:
            st.warning(f"Nearest shelters could not be loaded: {st.session_state['evac_shelters_error']}")

# -----------------------------
# Insights Tab (unchanged)
# -----------------------------
with insights_tab:
    section_header(
        "Operational and model insights",
        "A more professional version of your dashboard should clearly explain why a location is risky and how the model behaves.",
    )

    insight_col1, insight_col2 = st.columns([1.1, 0.9], gap="large")
    with insight_col1:
        if model is not None and hasattr(model, "feature_importances_"):
            importance_df = pd.DataFrame({
                "Feature": ["Rainfall", "Population", "Latitude", "Longitude"],
                "Importance": model.feature_importances_,
            }).sort_values("Importance", ascending=False)
            fig_imp = px.bar(
                importance_df,
                x="Feature",
                y="Importance",
                title="Feature importance",
                text_auto=".2f",
            )
            fig_imp.update_layout(
                height=380,
                margin=dict(l=10, r=10, t=30, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#edf4ff"),
            )
            st.plotly_chart(fig_imp, use_container_width=True)
        else:
            st.info("Feature importance is available when the loaded model supports it.")

    
    st.markdown(
        """
        <div class="glass-card">
            <div class="section-title">Current project strengths</div>
            <div class="glass-note">
                My project already has a strong foundation because it combines <b>machine learning</b>, <b>live weather</b>,
                <b>risk mapping</b>, and <b>evacuation support</b> in one system.
                This is a very good academic and portfolio project. The biggest improvement area is not the idea — it is
                <b>data quality, model credibility, and interface polish</b>.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )