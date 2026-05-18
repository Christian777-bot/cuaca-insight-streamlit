from __future__ import annotations

import json
import warnings
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any, Dict, List

import altair as alt
import joblib
import pandas as pd
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "weather_xgboost.joblib"
METRICS_PATH = ROOT_DIR / "models" / "metrics.json"

st.set_page_config(
    page_title="CuacaInsight",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ------------------------------------------------------------
# Design tokens inspired by the uploaded design reference
# ------------------------------------------------------------
BRAND = {
    "green": "#00ED64",
    "green_dark": "#00684A",
    "green_soft": "#E3FCF7",
    "teal_deep": "#001E2B",
    "teal_mid": "#0B3B46",
    "canvas": "#FFFFFF",
    "canvas_dark": "#061621",
    "surface": "#F5F7FA",
    "surface_soft": "#EEF5F2",
    "hairline": "#D9E3E0",
    "ink": "#001E2B",
    "charcoal": "#21313C",
    "slate": "#5C6C75",
    "steel": "#718096",
    "warning_bg": "#FFF7D6",
    "warning_text": "#7A4E00",
}

WEATHER_COPY = {
    "Cloudy": {
        "id": "Berawan",
        "icon": "☁️",
        "tone": "Cuaca cenderung berawan. Aktivitas luar ruangan masih memungkinkan, tetapi tetap perlu memantau perubahan cuaca.",
        "action": "Cocok untuk aktivitas ringan di luar ruangan. Bawa payung kecil bila ingin lebih aman.",
        "color": "#7C8A99",
        "tag": "Aman bersyarat",
    },
    "Rainy": {
        "id": "Hujan",
        "icon": "🌧️",
        "tone": "Model membaca sinyal hujan yang kuat dari kelembapan, tutupan awan, dan peluang hujan.",
        "action": "Bawa payung atau jas hujan, hati-hati jalan licin, dan kurangi aktivitas luar ruangan yang tidak perlu.",
        "color": "#2563EB",
        "tag": "Perlu persiapan",
    },
    "Snowy": {
        "id": "Bersalju",
        "icon": "❄️",
        "tone": "Kondisi mengarah ke cuaca sangat dingin. Gunakan perlindungan tambahan jika harus keluar.",
        "action": "Gunakan pakaian hangat, cek jarak pandang, dan hindari perjalanan yang tidak mendesak.",
        "color": "#38BDF8",
        "tag": "Waspada dingin",
    },
    "Sunny": {
        "id": "Cerah",
        "icon": "☀️",
        "tone": "Cuaca diperkirakan cerah. Cocok untuk kegiatan luar ruangan, terutama jika angin dan UV masih aman.",
        "action": "Gunakan topi, sunscreen, dan bawa air minum jika berada di luar ruangan cukup lama.",
        "color": "#F59E0B",
        "tag": "Baik untuk outdoor",
    },
}

CATEGORY_DISPLAY = {
    "Cloud Cover": {
        "clear": "Cerah",
        "cloudy": "Berawan",
        "overcast": "Mendung tebal",
        "partly cloudy": "Sebagian berawan",
    },
    "Season": {
        "Autumn": "Gugur",
        "Spring": "Semi",
        "Summer": "Panas/Kemarau",
        "Winter": "Dingin/Hujan",
    },
    "Location": {
        "coastal": "Pesisir",
        "inland": "Daratan",
        "mountain": "Pegunungan",
    },
}

NUMERIC_LABELS = {
    "Temperature": "Suhu (°C)",
    "Humidity": "Kelembapan (%)",
    "Wind Speed": "Kecepatan Angin",
    "Precipitation (%)": "Peluang Hujan (%)",
    "Atmospheric Pressure": "Tekanan Udara",
    "UV Index": "Indeks UV",
    "Visibility (km)": "Jarak Pandang (km)",
}

NUMERIC_HELP = {
    "Temperature": "Semakin rendah suhu, semakin besar sinyal cuaca dingin. Semakin tinggi suhu, semakin condong ke cerah/panas.",
    "Humidity": "Kelembapan tinggi sering berkaitan dengan awan tebal atau hujan.",
    "Wind Speed": "Angin tinggi membuat aktivitas luar ruangan lebih berisiko.",
    "Precipitation (%)": "Semakin tinggi, semakin kuat sinyal hujan.",
    "Atmospheric Pressure": "Tekanan udara rendah sering berkaitan dengan cuaca tidak stabil.",
    "UV Index": "UV tinggi biasanya muncul saat cuaca cerah dan paparan matahari kuat.",
    "Visibility (km)": "Jarak pandang rendah bisa menandakan hujan, kabut, salju, atau kondisi kurang aman.",
}

SCENARIOS = {
    "Normal berawan": {
        "Temperature": 24.0,
        "Humidity": 70.0,
        "Wind Speed": 10.0,
        "Precipitation (%)": 40.0,
        "Atmospheric Pressure": 1008.0,
        "UV Index": 4.0,
        "Visibility (km)": 7.0,
        "Cloud Cover": "cloudy",
        "Season": "Summer",
        "Location": "inland",
    },
    "Hujan kuat": {
        "Temperature": 22.0,
        "Humidity": 90.0,
        "Wind Speed": 18.0,
        "Precipitation (%)": 88.0,
        "Atmospheric Pressure": 998.0,
        "UV Index": 1.0,
        "Visibility (km)": 3.0,
        "Cloud Cover": "overcast",
        "Season": "Autumn",
        "Location": "coastal",
    },
    "Cerah outdoor": {
        "Temperature": 32.0,
        "Humidity": 45.0,
        "Wind Speed": 7.0,
        "Precipitation (%)": 5.0,
        "Atmospheric Pressure": 1012.0,
        "UV Index": 9.0,
        "Visibility (km)": 15.0,
        "Cloud Cover": "clear",
        "Season": "Summer",
        "Location": "coastal",
    },
    "Dingin pegunungan": {
        "Temperature": -2.0,
        "Humidity": 78.0,
        "Wind Speed": 14.0,
        "Precipitation (%)": 35.0,
        "Atmospheric Pressure": 1018.0,
        "UV Index": 2.0,
        "Visibility (km)": 6.0,
        "Cloud Cover": "overcast",
        "Season": "Winter",
        "Location": "mountain",
    },
}


def apply_css() -> None:
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Source+Code+Pro:wght@400;500&display=swap');

        :root {{
            --green: {BRAND['green']};
            --green-dark: {BRAND['green_dark']};
            --green-soft: {BRAND['green_soft']};
            --teal-deep: {BRAND['teal_deep']};
            --teal-mid: {BRAND['teal_mid']};
            --canvas: {BRAND['canvas']};
            --surface: {BRAND['surface']};
            --surface-soft: {BRAND['surface_soft']};
            --hairline: {BRAND['hairline']};
            --ink: {BRAND['ink']};
            --charcoal: {BRAND['charcoal']};
            --slate: {BRAND['slate']};
            --steel: {BRAND['steel']};
        }}

        html, body, [class*="css"] {{
            font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
        }}

        .stApp {{
            background: linear-gradient(180deg, #F7FBFA 0%, #FFFFFF 38%, #F8FAFC 100%);
            color: var(--ink);
        }}

        header[data-testid="stHeader"], #MainMenu, footer {{
            visibility: hidden;
            height: 0;
        }}

        .block-container {{
            max-width: 1280px;
            padding-top: 1.15rem;
            padding-bottom: 4rem;
        }}

        section[data-testid="stSidebar"] {{
            background: #FFFFFF;
            border-right: 1px solid #D9E3E0;
            box-shadow: rgba(0, 30, 43, 0.04) 8px 0 24px;
        }}

        section[data-testid="stSidebar"] * {{
            color: var(--ink);
        }}

        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {{
            color: var(--slate);
        }}

        .sidebar-title {{
            color: var(--ink);
            font-size: 1.45rem;
            font-weight: 800;
            line-height: 1.2;
            margin: .25rem 0 .15rem;
        }}
        .sidebar-subtitle {{
            color: var(--slate);
            font-size: .92rem;
            line-height: 1.5;
            margin-bottom: 1rem;
        }}

        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-testid="stNumberInputContainer"] {{
            background: #FFFFFF !important;
            border: 1px solid #B8C4C2 !important;
            border-radius: 8px !important;
            min-height: 44px;
            color: var(--ink) !important;
        }}

        input, textarea {{
            color: var(--ink) !important;
            -webkit-text-fill-color: var(--ink) !important;
        }}

        [data-testid="stSlider"] label p,
        [data-testid="stSelectbox"] label p {{
            font-weight: 700 !important;
            color: var(--charcoal) !important;
        }}

        [data-testid="stSlider"] [data-baseweb="slider"] div {{
            color: var(--green-dark);
        }}

        .topnav {{
            height: 64px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            background: rgba(255,255,255,.90);
            border: 1px solid var(--hairline);
            border-radius: 9999px;
            padding: 0 18px 0 22px;
            margin-bottom: 18px;
            box-shadow: rgba(0, 30, 43, 0.04) 0px 1px 2px;
            backdrop-filter: blur(10px);
        }}
        .brand {{
            display:flex;
            align-items:center;
            gap:10px;
            font-weight:800;
            letter-spacing:0;
            color:var(--ink);
        }}
        .brand-mark {{
            width:28px;
            height:28px;
            border-radius:9999px;
            background: var(--green);
            box-shadow: 0 0 0 6px rgba(0,237,100,.10);
        }}
        .nav-links {{
            display:flex;
            gap:22px;
            align-items:center;
            color:var(--slate);
            font-size:.94rem;
            font-weight:600;
        }}
        .nav-links a {{
            color:var(--slate);
            text-decoration:none;
            font-weight:800;
        }}
        .nav-links a:hover {{
            color:var(--ink);
        }}
        .nav-cta {{
            background:var(--green);
            color:#001E2B;
            padding:10px 18px;
            border-radius:9999px;
            font-weight:800;
            box-shadow: rgba(0, 237, 100, .18) 0 8px 24px;
        }}
        .nav-links a.nav-cta {{
            color:#001E2B;
        }}

        .hero-band {{
            position:relative;
            overflow:hidden;
            background:
                linear-gradient(135deg, #001E2B 0%, #07313E 55%, #001A25 100%);
            border-radius: 8px;
            padding: 70px 60px;
            color:white;
            margin-bottom: 28px;
            box-shadow: rgba(0, 30, 43, 0.16) 0px 16px 48px -8px;
        }}
        .hero-grid {{
            display:grid;
            grid-template-columns: 1.18fr .82fr;
            gap: 34px;
            align-items: center;
        }}
        .eyebrow {{
            display:inline-flex;
            align-items:center;
            gap:8px;
            background: rgba(0,237,100,.12);
            border:1px solid rgba(0,237,100,.35);
            color: #B6FFD2;
            border-radius:9999px;
            padding:6px 12px;
            font-size: .78rem;
            font-weight:800;
            text-transform: uppercase;
            letter-spacing:0;
            margin-bottom: 18px;
        }}
        .hero-title {{
            font-size: clamp(2.45rem, 5vw, 4.85rem);
            line-height:1.05;
            letter-spacing:0;
            font-weight:800;
            margin:0 0 18px;
        }}
        .hero-subtitle {{
            color: rgba(255,255,255,.78);
            font-size:1.13rem;
            line-height:1.65;
            max-width:720px;
            margin-bottom: 26px;
        }}
        .hero-actions {{
            display:flex;
            flex-wrap:wrap;
            gap:12px;
            align-items:center;
            margin-top: 6px;
        }}
        .hero-actions a {{
            text-decoration:none;
        }}
        .pill-primary, .pill-secondary {{
            display:inline-flex;
            align-items:center;
            justify-content:center;
            border-radius:9999px;
            padding: 11px 20px;
            font-weight:800;
            font-size:.95rem;
        }}
        .pill-primary {{
            background:var(--green);
            color:#001E2B;
        }}
        .pill-secondary {{
            color:white;
            border:1px solid rgba(255,255,255,.25);
            background:rgba(255,255,255,.04);
        }}
        .terminal-card {{
            background:#061621;
            border:1px solid rgba(255,255,255,.10);
            border-radius:8px;
            padding:20px;
            box-shadow: rgba(0, 30, 43, 0.12) 0px 12px 24px -4px;
            color:#D7FFE9;
            font-family:"Source Code Pro", "SF Mono", Menlo, Consolas, monospace;
        }}
        .terminal-dot-row {{
            display:flex;
            gap:7px;
            margin-bottom:14px;
        }}
        .terminal-dot {{ width:10px;height:10px;border-radius:999px;background:#334E59; }}
        .terminal-line {{
            font-size:.88rem;
            line-height:1.75;
            white-space:normal;
        }}
        .code-key {{ color:#00ED64; }}
        .code-muted {{ color:#7AA4A4; }}

        .section-title {{
            color:var(--ink);
            font-size: clamp(1.65rem, 2.3vw, 2.35rem);
            line-height:1.18;
            letter-spacing:0;
            font-weight:800;
            margin: 4px 0 10px;
        }}
        .section-subtitle {{
            color:var(--slate);
            font-size:1rem;
            line-height:1.65;
            margin-bottom: 18px;
        }}

        .card {{
            background: var(--canvas);
            border: 1px solid var(--hairline);
            border-radius: 8px;
            padding: 24px;
            box-shadow: rgba(0, 30, 43, 0.08) 0px 4px 12px 0px;
            height: 100%;
        }}
        .card-flat {{
            background: var(--canvas);
            border: 1px solid var(--hairline);
            border-radius: 8px;
            padding: 20px;
            height:100%;
        }}
        .featured-card {{
            background: linear-gradient(180deg, #E3FCF7 0%, #FFFFFF 92%);
            border: 2px solid var(--green);
            border-radius: 8px;
            padding: 24px;
            box-shadow: rgba(0, 237, 100, .10) 0 14px 34px;
            height: 100%;
        }}
        .dark-card {{
            background: linear-gradient(135deg, #001E2B 0%, #0B3B46 100%);
            color:white;
            border-radius:8px;
            padding:24px;
            border:1px solid rgba(255,255,255,.12);
            height:100%;
        }}
        .mini-label {{
            color:var(--slate);
            font-size:.85rem;
            font-weight:700;
            text-transform:uppercase;
            letter-spacing:0;
            margin-bottom:8px;
        }}
        .big-result {{
            display:flex;
            align-items:center;
            gap:18px;
            margin: 8px 0 12px;
        }}
        .weather-icon {{
            width:72px;
            height:72px;
            border-radius:8px;
            display:flex;
            align-items:center;
            justify-content:center;
            font-size:2.3rem;
            background:white;
            border:1px solid var(--hairline);
            box-shadow: rgba(0, 30, 43, 0.08) 0px 8px 20px;
        }}
        .weather-name {{
            color:var(--ink);
            font-size: clamp(2.3rem, 4vw, 3.35rem);
            line-height:1;
            font-weight:800;
            letter-spacing:0;
        }}
        .badge-soft {{
            display:inline-flex;
            align-items:center;
            gap:6px;
            background: var(--green-soft);
            color: var(--green-dark);
            border: 1px solid rgba(0,104,74,.18);
            padding: 5px 11px;
            border-radius:9999px;
            font-size:.84rem;
            font-weight:800;
            margin-top:8px;
        }}
        .badge-dark {{
            display:inline-flex;
            align-items:center;
            background: var(--teal-deep);
            color: var(--green);
            padding: 5px 11px;
            border-radius:9999px;
            font-size:.82rem;
            font-weight:800;
            margin-bottom:8px;
        }}
        .confidence-number {{
            color:var(--ink);
            font-size:3.25rem;
            font-weight:800;
            letter-spacing:0;
            line-height:1;
        }}
        .muted {{ color:var(--slate); line-height:1.6; }}

        .status-strip {{
            display:grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap:12px;
            margin: 14px 0 0;
        }}
        .status-item {{
            background:#FFFFFF;
            border:1px solid var(--hairline);
            border-radius:8px;
            padding:14px;
            min-height:86px;
        }}
        .status-value {{
            color:var(--ink);
            font-weight:800;
            font-size:1.15rem;
            line-height:1.2;
            overflow-wrap:anywhere;
        }}
        .risk-meter {{
            background:#EEF5F2;
            border-radius:999px;
            height:12px;
            overflow:hidden;
            border:1px solid #D9E3E0;
            margin: 12px 0 10px;
        }}
        .risk-fill {{
            height:100%;
            border-radius:999px;
        }}
        .risk-factor {{
            display:inline-flex;
            align-items:center;
            margin: 0 6px 6px 0;
            padding:5px 9px;
            border-radius:999px;
            background:#F5F7FA;
            border:1px solid var(--hairline);
            color:var(--charcoal);
            font-weight:700;
            font-size:.82rem;
        }}
        .history-empty {{
            border:1px dashed #B8C4C2;
            border-radius:8px;
            padding:18px;
            color:var(--slate);
            background:#FFFFFF;
            line-height:1.55;
        }}

        .recommendation {{
            display:flex;
            gap:14px;
            padding:16px;
            border-radius:8px;
            border:1px solid var(--hairline);
            background:#FFFFFF;
            margin-bottom:10px;
        }}
        .recommendation-icon {{
            width:38px;
            height:38px;
            flex:0 0 38px;
            border-radius:8px;
            display:flex;
            align-items:center;
            justify-content:center;
            background:#E3FCF7;
            font-size:1.25rem;
        }}
        .recommendation-title {{
            color:var(--ink);
            font-weight:800;
            margin-bottom:3px;
        }}
        .recommendation-text {{
            color:var(--slate);
            line-height:1.55;
            font-size:.94rem;
        }}

        .metric-grid {{
            display:grid;
            grid-template-columns: repeat(3, 1fr);
            gap:14px;
            margin: 16px 0;
        }}
        .metric-card {{
            background:#FFFFFF;
            border:1px solid var(--hairline);
            border-radius:8px;
            padding:18px;
        }}
        .metric-value {{
            color:var(--ink);
            font-size:2rem;
            font-weight:800;
            letter-spacing:0;
        }}
        .metric-caption {{
            color:var(--slate);
            font-size:.9rem;
            line-height:1.5;
        }}
        .course-grid {{
            display:grid;
            grid-template-columns: repeat(3, 1fr);
            gap:16px;
            margin-top: 12px;
        }}
        .course-tile {{
            background:#FFFFFF;
            border:1px solid var(--hairline);
            border-radius:8px;
            padding:20px;
            height:100%;
        }}
        .tag {{
            display:inline-flex;
            border-radius:6px;
            padding:4px 8px;
            color:white;
            font-size:.72rem;
            font-weight:800;
            text-transform:uppercase;
            letter-spacing:0;
            margin-bottom:12px;
        }}
        .tag.green {{ background:#00684A; }}
        .tag.orange {{ background:#B45309; }}
        .tag.purple {{ background:#6D28D9; }}
        .tile-title {{
            color:var(--ink);
            font-weight:800;
            font-size:1.02rem;
            margin-bottom:7px;
        }}
        .tile-text {{
            color:var(--slate);
            line-height:1.55;
            font-size:.92rem;
        }}
        .cta-banner {{
            margin-top: 28px;
            background: linear-gradient(135deg, #001E2B 0%, #0B3B46 100%);
            color:white;
            border-radius: 8px;
            padding: 28px;
            border:1px solid rgba(255,255,255,.12);
        }}
        .cta-banner h3 {{
            margin:0 0 8px;
            font-size:1.45rem;
            letter-spacing:0;
        }}
        .cta-banner p {{
            color:rgba(255,255,255,.76);
            margin:0;
            line-height:1.6;
        }}

        .weather-dashboard-card {{
            background: rgba(255,255,255,.96);
            color: var(--ink);
            border-radius: 8px;
            padding: 22px;
            border: 1px solid rgba(255,255,255,.28);
            box-shadow: rgba(0, 30, 43, 0.18) 0px 18px 42px -10px;
        }}
        .weather-dashboard-header {{
            display:flex;
            align-items:center;
            justify-content:space-between;
            gap:10px;
            margin-bottom:16px;
        }}
        .weather-dashboard-title {{
            font-weight:800;
            color:var(--ink);
            letter-spacing:0;
        }}
        .weather-dashboard-pill {{
            background:#E3FCF7;
            border:1px solid rgba(0,104,74,.18);
            color:#00684A;
            border-radius:999px;
            padding:5px 10px;
            font-weight:800;
            font-size:.78rem;
        }}
        .weather-dashboard-grid {{
            display:grid;
            grid-template-columns:1fr 1fr;
            gap:12px;
        }}
        .weather-mini-card {{
            border:1px solid #D9E3E0;
            background:#F8FBFA;
            border-radius:8px;
            padding:14px;
        }}
        .weather-mini-label {{
            color:var(--slate);
            font-size:.78rem;
            font-weight:700;
            margin-bottom:8px;
        }}
        .weather-mini-value {{
            color:var(--ink);
            font-size:1.45rem;
            font-weight:800;
            letter-spacing:0;
        }}
        .signal-line {{
            margin-top:16px;
            height:10px;
            border-radius:999px;
            background:linear-gradient(90deg, #00ED64 0%, #00ED64 64%, #E6ECEA 64%, #E6ECEA 100%);
        }}
        .small-note {{
            margin-top:12px;
            color:var(--slate);
            font-size:.88rem;
            line-height:1.55;
        }}

        .stTabs [data-baseweb="tab-list"] {{
            gap: 10px;
            background:transparent;
        }}
        .stTabs [data-baseweb="tab"] {{
            border:1px solid var(--hairline);
            border-radius:9999px;
            padding: 8px 16px;
            background:white;
            color:var(--slate);
            font-weight:800;
        }}
        .stTabs [aria-selected="true"] {{
            background: var(--ink) !important;
            color: white !important;
            border-color: var(--ink) !important;
        }}

        div.stButton > button,
        div[data-testid="stDownloadButton"] > button {{
            border-radius: 9999px !important;
            border: 1px solid var(--green-dark) !important;
            background: var(--green) !important;
            color: var(--ink) !important;
            font-weight: 800 !important;
            min-height: 42px;
            padding: 8px 18px;
        }}

        div[data-testid="stDataFrame"] {{
            border-radius: 8px;
            overflow: hidden;
            border: 1px solid var(--hairline);
        }}

        @media (max-width: 900px) {{
            .hero-band {{ padding: 48px 26px; }}
            .hero-grid {{ grid-template-columns: 1fr; }}
            .nav-links {{ display:none; }}
            .course-grid, .metric-grid, .status-strip {{ grid-template-columns: 1fr; }}
            .weather-name {{ font-size:2.1rem; }}
            .confidence-number {{ font-size:2.35rem; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def load_artifact() -> Dict[str, Any]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def load_metrics_from_json() -> Dict[str, Any]:
    if METRICS_PATH.exists():
        with METRICS_PATH.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def slider_step(column: str, minimum: float, maximum: float) -> float:
    if column in {"Atmospheric Pressure"}:
        return 0.1
    if maximum - minimum > 60:
        return 1.0
    return 0.1


def fmt_value(value: float) -> str:
    if abs(value) >= 100:
        return f"{value:,.1f}"
    return f"{value:.1f}"


def render_topnav() -> None:
    st.markdown(
        """
        <div class="topnav">
            <div class="brand"><span class="brand-mark"></span><span>CuacaInsight</span></div>
            <div class="nav-links">
                <a href="#hasil-prediksi">Prediksi</a>
                <a href="#rekomendasi">Rekomendasi</a>
                <a href="#performa-model">Evaluasi Model</a>
                <a class="nav-cta" href="#hasil-prediksi">Coba Sekarang</a>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero() -> None:
    st.markdown(
        """
        <section class="hero-band">
            <div class="hero-grid">
                <div>
                    <div class="eyebrow">🌦️ Dashboard Prediksi Cuaca</div>
                    <h1 class="hero-title">Prediksi cuaca yang rapi, natural, dan mudah dipahami.</h1>
                    <div class="hero-subtitle">
                        Masukkan kondisi lingkungan, lalu aplikasi akan menampilkan tipe cuaca, tingkat keyakinan, alasan prediksi, dan rekomendasi aktivitas secara sederhana.
                    </div>
                    <div class="hero-actions">
                        <a class="pill-primary" href="#hasil-prediksi">Lihat hasil prediksi</a>
                        <a class="pill-secondary" href="#performa-model">Model XGBoost · Akurasi ±91%</a>
                    </div>
                </div>
                <div class="weather-dashboard-card">
                    <div class="weather-dashboard-header">
                        <div class="weather-dashboard-title">Cuaca Hari Ini</div>
                        <div class="weather-dashboard-pill">Live demo</div>
                    </div>
                    <div class="weather-dashboard-grid">
                        <div class="weather-mini-card">
                            <div class="weather-mini-label">Suhu</div>
                            <div class="weather-mini-value">24°C</div>
                        </div>
                        <div class="weather-mini-card">
                            <div class="weather-mini-label">Kelembapan</div>
                            <div class="weather-mini-value">70%</div>
                        </div>
                        <div class="weather-mini-card">
                            <div class="weather-mini-label">Peluang Hujan</div>
                            <div class="weather-mini-value">40%</div>
                        </div>
                        <div class="weather-mini-card">
                            <div class="weather-mini-label">Prediksi</div>
                            <div class="weather-mini-value">Berawan</div>
                        </div>
                    </div>
                    <div class="signal-line"></div>
                    <div class="small-note">Visual dibuat seperti dashboard data sederhana, tanpa foto/gambar generatif yang terlihat berlebihan.</div>
                </div>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def display_name_for_category(column: str, value: str) -> str:
    return CATEGORY_DISPLAY.get(column, {}).get(value, value)


def value_from_display(column: str, display_value: str, options: List[str]) -> str:
    mapping = CATEGORY_DISPLAY.get(column, {})
    reverse = {display: raw for raw, display in mapping.items()}
    return reverse.get(display_value, display_value if display_value in options else options[0])


def collect_inputs(metadata: Dict[str, Any]) -> Dict[str, Any]:
    with st.sidebar:
        st.markdown('<div class="sidebar-title">Kontrol Prediksi</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sidebar-subtitle">Pilih preset cepat atau geser nilai sesuai kondisi yang ingin diuji.</div>',
            unsafe_allow_html=True,
        )

        scenario_name = st.selectbox(
            "Preset kondisi",
            list(SCENARIOS.keys()),
            index=0,
            help="Preset hanya sebagai contoh awal. Nilai tetap bisa kamu ubah manual.",
        )
        scenario = SCENARIOS[scenario_name]

        st.markdown("### Data Numerik")
        user_input: Dict[str, Any] = {}
        for column, values in metadata["numeric"].items():
            minimum = float(values["min"])
            maximum = float(values["max"])
            default = float(scenario.get(column, values.get("mean", minimum)))
            default = clamp(default, minimum, maximum)
            step = slider_step(column, minimum, maximum)
            user_input[column] = st.slider(
                NUMERIC_LABELS.get(column, column),
                min_value=minimum,
                max_value=maximum,
                value=float(round(default, 2)),
                step=step,
                format="%.2f" if step < 1 else "%.0f",
                help=NUMERIC_HELP.get(column, "Atur nilai sesuai kondisi yang ingin diuji."),
            )

        st.markdown("### Data Kategori")
        for column, options in metadata["categorical"].items():
            display_options = [display_name_for_category(column, opt) for opt in options]
            default_raw = scenario.get(column, options[0])
            default_display = display_name_for_category(column, default_raw)
            default_index = display_options.index(default_display) if default_display in display_options else 0
            selected_display = st.selectbox(
                column.replace("Cloud Cover", "Kondisi Awan").replace("Season", "Musim").replace("Location", "Lokasi"),
                display_options,
                index=default_index,
            )
            user_input[column] = value_from_display(column, selected_display, options)

        st.caption("Catatan: nilai input mengikuti rentang data training agar model tetap membaca data secara wajar.")

    return user_input


def confidence_label(confidence: float) -> str:
    if confidence >= 0.85:
        return "Keyakinan tinggi"
    if confidence >= 0.65:
        return "Keyakinan cukup"
    return "Keyakinan rendah"


def decision_status(prediction: str, confidence: float, rain_prob: float, uv_index: float, wind_speed: float, visibility: float) -> Dict[str, str]:
    if prediction == "Rainy" or rain_prob >= 0.55:
        return {
            "title": "Waspada hujan",
            "text": "Sebaiknya siapkan payung/jas hujan dan kurangi aktivitas luar ruangan yang tidak penting.",
            "icon": "🌧️",
        }
    if prediction == "Snowy":
        return {
            "title": "Waspada suhu dingin",
            "text": "Gunakan pakaian hangat dan perhatikan jarak pandang sebelum bepergian.",
            "icon": "❄️",
        }
    if uv_index >= 8 and prediction == "Sunny":
        return {
            "title": "Cerah, tetapi UV tinggi",
            "text": "Aktivitas luar ruangan memungkinkan, tetapi gunakan sunscreen/topi dan cukup minum.",
            "icon": "☀️",
        }
    if wind_speed >= 25 or visibility <= 4:
        return {
            "title": "Aman bersyarat",
            "text": "Cuaca utama masih bisa diterima, tetapi angin atau jarak pandang perlu diperhatikan.",
            "icon": "⚠️",
        }
    return {
        "title": "Aman untuk aktivitas ringan",
        "text": "Kondisi umum cukup mendukung untuk kegiatan sehari-hari dengan pemantauan normal.",
        "icon": "✅",
    }


def build_recommendations(prediction: str, inputs: Dict[str, Any], rain_prob: float) -> List[Dict[str, str]]:
    base = WEATHER_COPY[prediction]
    recs: List[Dict[str, str]] = [
        {"icon": base["icon"], "title": f"Kesimpulan: {base['id']}", "text": base["action"]},
    ]

    precip = float(inputs.get("Precipitation (%)", 0))
    humidity = float(inputs.get("Humidity", 0))
    uv = float(inputs.get("UV Index", 0))
    wind = float(inputs.get("Wind Speed", 0))
    visibility = float(inputs.get("Visibility (km)", 0))
    temp = float(inputs.get("Temperature", 0))
    cloud_cover = str(inputs.get("Cloud Cover", ""))

    if rain_prob >= 0.30 or precip >= 50 or humidity >= 80 or cloud_cover in {"overcast", "cloudy"}:
        recs.append({
            "icon": "☂️",
            "title": "Siapkan perlengkapan hujan",
            "text": "Ada sinyal hujan/awan yang cukup kuat. Payung kecil atau jas hujan akan membantu.",
        })
    if uv >= 7:
        recs.append({
            "icon": "🧴",
            "title": "Lindungi diri dari matahari",
            "text": "Indeks UV tinggi. Gunakan sunscreen, topi, dan hindari paparan terlalu lama.",
        })
    if wind >= 25:
        recs.append({
            "icon": "💨",
            "title": "Perhatikan angin",
            "text": "Kecepatan angin cukup tinggi. Hindari area terbuka atau benda yang mudah tertiup.",
        })
    if visibility <= 4:
        recs.append({
            "icon": "👀",
            "title": "Jarak pandang terbatas",
            "text": "Berhati-hati saat berkendara karena pandangan bisa kurang jelas.",
        })
    if temp <= 5:
        recs.append({
            "icon": "🧥",
            "title": "Gunakan pakaian hangat",
            "text": "Suhu sangat rendah. Jaket atau pakaian berlapis lebih aman.",
        })

    if len(recs) == 1:
        recs.append({
            "icon": "🎒",
            "title": "Aktivitas harian cukup aman",
            "text": "Tidak ada sinyal risiko besar. Tetap pantau kondisi sekitar sebelum berangkat.",
        })
    return recs[:5]


def build_insights(inputs: Dict[str, Any]) -> List[Dict[str, str]]:
    insights: List[Dict[str, str]] = []
    temp = float(inputs.get("Temperature", 0))
    humidity = float(inputs.get("Humidity", 0))
    precip = float(inputs.get("Precipitation (%)", 0))
    pressure = float(inputs.get("Atmospheric Pressure", 0))
    uv = float(inputs.get("UV Index", 0))
    visibility = float(inputs.get("Visibility (km)", 0))
    wind = float(inputs.get("Wind Speed", 0))
    cloud = str(inputs.get("Cloud Cover", ""))

    if precip >= 70:
        insights.append({"icon": "🌧️", "title": "Peluang hujan tinggi", "text": "Nilai precipitation besar, sehingga model mendapat sinyal kuat ke arah hujan."})
    elif precip >= 35:
        insights.append({"icon": "🌦️", "title": "Ada sinyal hujan", "text": "Peluang hujan berada di level sedang, jadi cuaca bisa berubah."})
    else:
        insights.append({"icon": "☀️", "title": "Peluang hujan rendah", "text": "Nilai precipitation kecil, sehingga sinyal hujan tidak dominan."})

    if cloud in {"overcast", "cloudy"}:
        insights.append({"icon": "☁️", "title": "Tutupan awan terlihat kuat", "text": f"Kondisi awan: {display_name_for_category('Cloud Cover', cloud)}. Ini mendukung prediksi berawan/hujan."})
    elif cloud == "clear":
        insights.append({"icon": "🔆", "title": "Langit relatif cerah", "text": "Kondisi awan clear biasanya memberi sinyal ke cuaca cerah."})

    if humidity >= 80:
        insights.append({"icon": "💧", "title": "Kelembapan tinggi", "text": "Udara lembap sering membuat peluang awan tebal atau hujan meningkat."})
    if uv >= 7:
        insights.append({"icon": "🟡", "title": "Indeks UV tinggi", "text": "Paparan matahari cukup kuat, cocok dikaitkan dengan cuaca cerah."})
    if temp <= 5:
        insights.append({"icon": "❄️", "title": "Suhu sangat dingin", "text": "Suhu rendah dapat memperkuat sinyal cuaca dingin atau bersalju."})
    elif temp >= 30:
        insights.append({"icon": "🔥", "title": "Suhu tinggi", "text": "Suhu panas sering berkaitan dengan cuaca cerah atau kondisi kering."})
    if pressure < 1000:
        insights.append({"icon": "📉", "title": "Tekanan udara rendah", "text": "Tekanan rendah dapat menandakan cuaca lebih tidak stabil."})
    if wind >= 25:
        insights.append({"icon": "💨", "title": "Angin cukup kuat", "text": "Angin tinggi dapat memengaruhi kenyamanan dan keamanan aktivitas luar ruangan."})
    if visibility <= 4:
        insights.append({"icon": "🌫️", "title": "Jarak pandang terbatas", "text": "Visibility rendah perlu diperhatikan, terutama untuk berkendara."})

    return insights[:6]


def render_recommendations(recs: List[Dict[str, str]]) -> None:
    for rec in recs:
        st.markdown(
            f"""
            <div class="recommendation">
                <div class="recommendation-icon">{escape(rec['icon'])}</div>
                <div>
                    <div class="recommendation-title">{escape(rec['title'])}</div>
                    <div class="recommendation-text">{escape(rec['text'])}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_insights(insights: List[Dict[str, str]]) -> None:
    for item in insights:
        st.markdown(
            f"""
            <div class="recommendation">
                <div class="recommendation-icon">{escape(item['icon'])}</div>
                <div>
                    <div class="recommendation-title">{escape(item['title'])}</div>
                    <div class="recommendation-text">{escape(item['text'])}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def probability_chart(probability_df: pd.DataFrame) -> alt.Chart:
    color_domain = [WEATHER_COPY[c]["id"] for c in WEATHER_COPY]
    color_range = [WEATHER_COPY[c]["color"] for c in WEATHER_COPY]
    return (
        alt.Chart(probability_df)
        .mark_bar()
        .encode(
            x=alt.X("Jenis Cuaca:N", sort="-y", title=None, axis=alt.Axis(labelAngle=0, labelFontSize=13, labelColor=BRAND["slate"])),
            y=alt.Y("Peluang:Q", title="Peluang (%)", scale=alt.Scale(domain=[0, 100])),
            color=alt.Color("Jenis Cuaca:N", scale=alt.Scale(domain=color_domain, range=color_range), legend=None),
            tooltip=[
                alt.Tooltip("Jenis Cuaca:N", title="Jenis Cuaca"),
                alt.Tooltip("Peluang:Q", title="Peluang", format=".1f"),
            ],
        )
        .properties(height=360)
        .configure_axis(gridColor="#E6ECEA", domain=False, tickColor="#D9E3E0")
        .configure_view(strokeWidth=0)
    )


def render_metric_grid(metrics: Dict[str, Any]) -> None:
    accuracy = float(metrics.get("accuracy", 0))
    f1_macro = float(metrics.get("f1_macro", 0))
    test_rows = int(metrics.get("test_rows", 0) or 0)
    st.markdown(
        f"""
        <div class="metric-grid">
            <div class="metric-card">
                <div class="mini-label">Akurasi</div>
                <div class="metric-value">{accuracy*100:.1f}%</div>
                <div class="metric-caption">Perkiraan jumlah prediksi benar dari seluruh data uji.</div>
            </div>
            <div class="metric-card">
                <div class="mini-label">F1 Macro</div>
                <div class="metric-value">{f1_macro*100:.1f}%</div>
                <div class="metric-caption">Menunjukkan keseimbangan performa pada semua kelas cuaca.</div>
            </div>
            <div class="metric-card">
                <div class="mini-label">Data Uji</div>
                <div class="metric-value">{test_rows:,}</div>
                <div class="metric-caption">Jumlah data yang dipakai untuk mengevaluasi model.</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def report_table(metrics: Dict[str, Any]) -> pd.DataFrame:
    report = metrics.get("classification_report", {})
    rows = []
    for cls in ["Cloudy", "Rainy", "Snowy", "Sunny"]:
        data = report.get(cls, {})
        rows.append(
            {
                "Jenis Cuaca": f"{WEATHER_COPY[cls]['icon']} {WEATHER_COPY[cls]['id']}",
                "Precision": round(float(data.get("precision", 0)) * 100, 1),
                "Recall": round(float(data.get("recall", 0)) * 100, 1),
                "F1-score": round(float(data.get("f1-score", 0)) * 100, 1),
                "Support": int(data.get("support", 0) or 0),
            }
        )
    return pd.DataFrame(rows)


def input_summary_table(inputs: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for key, value in inputs.items():
        if key in CATEGORY_DISPLAY:
            display_value = display_name_for_category(key, str(value))
        else:
            display_value = fmt_value(float(value))
        rows.append({"Fitur": NUMERIC_LABELS.get(key, key), "Nilai yang Dipakai": display_value})
    return pd.DataFrame(rows)


def predict_weather(
    pipeline: Any,
    label_encoder: Any,
    metadata: Dict[str, Any],
    inputs: Dict[str, Any],
) -> tuple[pd.DataFrame, str, pd.DataFrame]:
    input_df = pd.DataFrame([inputs], columns=metadata["feature_columns"])
    encoded_prediction = int(pipeline.predict(input_df)[0])
    prediction = str(label_encoder.inverse_transform([encoded_prediction])[0])
    probabilities = pipeline.predict_proba(input_df)[0]
    probability_df = pd.DataFrame(
        {
            "Weather Type": label_encoder.classes_,
            "Jenis Cuaca": [WEATHER_COPY.get(cls, {}).get("id", cls) for cls in label_encoder.classes_],
            "Icon": [WEATHER_COPY.get(cls, {}).get("icon", "🌦️") for cls in label_encoder.classes_],
            "Peluang": [float(p) * 100 for p in probabilities],
            "Probability": [float(p) for p in probabilities],
        }
    ).sort_values("Peluang", ascending=False).reset_index(drop=True)
    return input_df, prediction, probability_df


def risk_assessment(inputs: Dict[str, Any], prediction: str, rain_probability: float) -> Dict[str, Any]:
    score = 0
    factors: List[str] = []
    precip = float(inputs.get("Precipitation (%)", 0))
    humidity = float(inputs.get("Humidity", 0))
    uv = float(inputs.get("UV Index", 0))
    wind = float(inputs.get("Wind Speed", 0))
    visibility = float(inputs.get("Visibility (km)", 0))
    temp = float(inputs.get("Temperature", 0))

    if prediction == "Rainy" or rain_probability >= 0.55:
        score += 34
        factors.append("risiko hujan")
    if precip >= 60:
        score += 18
        factors.append("precipitation tinggi")
    if humidity >= 82:
        score += 10
        factors.append("lembap")
    if uv >= 8:
        score += 14
        factors.append("UV tinggi")
    if wind >= 25:
        score += 14
        factors.append("angin kuat")
    if visibility <= 4:
        score += 14
        factors.append("jarak pandang rendah")
    if temp <= 5:
        score += 12
        factors.append("suhu dingin")

    score = min(score, 100)
    if score >= 70:
        label = "Risiko tinggi"
        color = "#DC2626"
    elif score >= 40:
        label = "Risiko sedang"
        color = "#B45309"
    else:
        label = "Risiko rendah"
        color = "#00684A"

    return {
        "score": score,
        "label": label,
        "color": color,
        "factors": factors or ["kondisi stabil"],
    }


def render_status_strip(inputs: Dict[str, Any], top_probability: float, risk: Dict[str, Any]) -> None:
    st.markdown(
        f"""
        <div class="status-strip">
            <div class="status-item">
                <div class="mini-label">Confidence</div>
                <div class="status-value">{top_probability*100:.1f}%</div>
            </div>
            <div class="status-item">
                <div class="mini-label">Risiko</div>
                <div class="status-value" style="color:{escape(str(risk['color']))};">{escape(str(risk['label']))}</div>
            </div>
            <div class="status-item">
                <div class="mini-label">UV Index</div>
                <div class="status-value">{fmt_value(float(inputs.get("UV Index", 0)))}</div>
            </div>
            <div class="status-item">
                <div class="mini-label">Jarak Pandang</div>
                <div class="status-value">{fmt_value(float(inputs.get("Visibility (km)", 0)))} km</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_risk_panel(risk: Dict[str, Any]) -> None:
    factors = "".join(f'<span class="risk-factor">{escape(str(item))}</span>' for item in risk["factors"])
    st.markdown(
        f"""
        <div class="card-flat">
            <div class="mini-label">Skor Risiko Aktivitas</div>
            <div class="status-value" style="font-size:1.55rem;color:{escape(str(risk['color']))};">{escape(str(risk['label']))} · {int(risk['score'])}/100</div>
            <div class="risk-meter"><div class="risk-fill" style="width:{int(risk['score'])}%;background:{escape(str(risk['color']))};"></div></div>
            <div>{factors}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def scenario_comparison_table(pipeline: Any, label_encoder: Any, metadata: Dict[str, Any], current_input: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    scenarios = {"Input sekarang": current_input, **SCENARIOS}
    for name, values in scenarios.items():
        _, prediction, probabilities_df = predict_weather(pipeline, label_encoder, metadata, values)
        top_probability = float(probabilities_df.iloc[0]["Probability"])
        rain_row = probabilities_df.loc[probabilities_df["Weather Type"] == "Rainy", "Probability"]
        rain_probability = float(rain_row.iloc[0]) if not rain_row.empty else 0.0
        copy = WEATHER_COPY.get(prediction, WEATHER_COPY["Cloudy"])
        risk = risk_assessment(values, prediction, rain_probability)
        rows.append(
            {
                "Skenario": name,
                "Prediksi": f"{copy['icon']} {copy['id']}",
                "Confidence": f"{top_probability*100:.1f}%",
                "Peluang Hujan": f"{rain_probability*100:.1f}%",
                "Risiko": risk["label"],
            }
        )
    return pd.DataFrame(rows)


def confusion_matrix_chart(metrics: Dict[str, Any]) -> alt.Chart | None:
    matrix = metrics.get("confusion_matrix")
    classes = metrics.get("classes", ["Cloudy", "Rainy", "Snowy", "Sunny"])
    if not matrix:
        return None

    rows = []
    for actual_idx, actual in enumerate(classes):
        for pred_idx, predicted in enumerate(classes):
            rows.append(
                {
                    "Aktual": WEATHER_COPY.get(actual, {}).get("id", actual),
                    "Prediksi": WEATHER_COPY.get(predicted, {}).get("id", predicted),
                    "Jumlah": int(matrix[actual_idx][pred_idx]),
                }
            )
    data = pd.DataFrame(rows)
    return (
        alt.Chart(data)
        .mark_rect()
        .encode(
            x=alt.X("Prediksi:N", title="Prediksi", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Aktual:N", title="Aktual"),
            color=alt.Color("Jumlah:Q", scale=alt.Scale(scheme="greens"), legend=alt.Legend(title="Jumlah")),
            tooltip=["Aktual:N", "Prediksi:N", "Jumlah:Q"],
        )
        .properties(height=320)
        .configure_view(strokeWidth=0)
    )


def batch_template(metadata: Dict[str, Any]) -> pd.DataFrame:
    rows = []
    for name, values in SCENARIOS.items():
        row = {"Nama Skenario": name}
        row.update({column: values[column] for column in metadata["feature_columns"]})
        rows.append(row)
    return pd.DataFrame(rows)


def prepare_batch_dataframe(raw_df: pd.DataFrame, metadata: Dict[str, Any]) -> tuple[pd.DataFrame | None, List[str]]:
    errors: List[str] = []
    missing = [column for column in metadata["feature_columns"] if column not in raw_df.columns]
    if missing:
        errors.append("Kolom belum lengkap: " + ", ".join(missing))
        return None, errors

    batch_df = raw_df[metadata["feature_columns"]].copy()
    for column in metadata["numeric"]:
        batch_df[column] = pd.to_numeric(batch_df[column], errors="coerce")
        if batch_df[column].isna().any():
            errors.append(f"Kolom {column} harus berisi angka.")
    for column, options in metadata["categorical"].items():
        invalid_values = sorted(set(batch_df[column].dropna().astype(str)) - set(options))
        if invalid_values:
            errors.append(f"Kolom {column} berisi nilai tidak valid: {', '.join(invalid_values)}.")
    if errors:
        return None, errors
    return batch_df, []


def render_batch_tools(pipeline: Any, label_encoder: Any, metadata: Dict[str, Any]) -> None:
    template_df = batch_template(metadata)
    st.download_button(
        "Download template batch CSV",
        data=template_df.to_csv(index=False).encode("utf-8"),
        file_name="template_batch_cuaca.csv",
        mime="text/csv",
        use_container_width=True,
    )
    uploaded = st.file_uploader("Upload CSV untuk prediksi banyak data", type=["csv"])
    if uploaded is None:
        st.info("Upload CSV dengan kolom yang sama seperti template untuk menjalankan prediksi batch.")
        return

    try:
        raw_df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"CSV tidak bisa dibaca: {exc}")
        return

    batch_df, errors = prepare_batch_dataframe(raw_df, metadata)
    if errors:
        for error in errors:
            st.error(error)
        st.dataframe(raw_df.head(20), use_container_width=True)
        return

    encoded = pipeline.predict(batch_df)
    predictions = label_encoder.inverse_transform(encoded.astype(int))
    probabilities = pipeline.predict_proba(batch_df)
    result_df = raw_df.copy()
    result_df["Prediksi"] = [WEATHER_COPY.get(pred, {}).get("id", pred) for pred in predictions]
    result_df["Confidence"] = [f"{float(max(row))*100:.1f}%" for row in probabilities]
    for index, cls in enumerate(label_encoder.classes_):
        result_df[f"Peluang {WEATHER_COPY.get(cls, {}).get('id', cls)}"] = [f"{float(row[index])*100:.1f}%" for row in probabilities]

    st.success(f"Berhasil memprediksi {len(result_df):,} baris data.")
    st.dataframe(result_df, hide_index=True, use_container_width=True)
    st.download_button(
        "Download hasil batch",
        data=result_df.to_csv(index=False).encode("utf-8"),
        file_name="hasil_batch_prediksi_cuaca.csv",
        mime="text/csv",
        use_container_width=True,
    )


def render_history_controls(inputs: Dict[str, Any], prediction: str, top_probability: float, rain_probability: float, risk: Dict[str, Any]) -> None:
    if "prediction_history" not in st.session_state:
        st.session_state.prediction_history = []

    c1, c2 = st.columns([1, 1], gap="small")
    with c1:
        if st.button("Simpan hasil ke riwayat", use_container_width=True):
            copy = WEATHER_COPY.get(prediction, WEATHER_COPY["Cloudy"])
            row = {
                "Waktu": datetime.now().strftime("%d/%m/%Y %H:%M:%S"),
                "Prediksi": copy["id"],
                "Confidence": f"{top_probability*100:.1f}%",
                "Peluang Hujan": f"{rain_probability*100:.1f}%",
                "Risiko": risk["label"],
                "Suhu": fmt_value(float(inputs.get("Temperature", 0))),
                "Kelembapan": fmt_value(float(inputs.get("Humidity", 0))),
            }
            st.session_state.prediction_history = [row, *st.session_state.prediction_history][:10]
    with c2:
        if st.button("Bersihkan riwayat", use_container_width=True):
            st.session_state.prediction_history = []

    if st.session_state.prediction_history:
        history_df = pd.DataFrame(st.session_state.prediction_history)
        st.dataframe(history_df, hide_index=True, use_container_width=True)
        st.download_button(
            "Download riwayat",
            data=history_df.to_csv(index=False).encode("utf-8"),
            file_name="riwayat_prediksi_cuaca.csv",
            mime="text/csv",
            use_container_width=True,
        )
    else:
        st.markdown(
            '<div class="history-empty">Belum ada riwayat. Simpan hasil prediksi jika ingin membandingkan beberapa kondisi.</div>',
            unsafe_allow_html=True,
        )


def main() -> None:
    apply_css()
    render_topnav()

    if not MODEL_PATH.exists():
        st.error("Model belum tersedia. Pastikan file `models/weather_xgboost.joblib` sudah ada di GitHub.")
        st.stop()

    with st.spinner("Memuat model prediksi..."):
        artifact = load_artifact()

    pipeline = artifact["pipeline"]
    label_encoder = artifact["label_encoder"]
    metadata = artifact["feature_metadata"]
    metrics = artifact.get("metrics", {}) or load_metrics_from_json()

    user_input = collect_inputs(metadata)
    input_df, prediction, probability_df = predict_weather(pipeline, label_encoder, metadata, user_input)

    top_probability = float(probability_df.iloc[0]["Probability"])
    rain_row = probability_df.loc[probability_df["Weather Type"] == "Rainy", "Probability"]
    rain_probability = float(rain_row.iloc[0]) if not rain_row.empty else 0.0
    copy = WEATHER_COPY.get(prediction, WEATHER_COPY["Cloudy"])
    risk = risk_assessment(user_input, prediction, rain_probability)
    status = decision_status(
        prediction,
        top_probability,
        rain_probability,
        float(user_input.get("UV Index", 0)),
        float(user_input.get("Wind Speed", 0)),
        float(user_input.get("Visibility (km)", 0)),
    )
    recs = build_recommendations(prediction, user_input, rain_probability)
    insights = build_insights(user_input)

    render_hero()
    st.markdown('<div id="hasil-prediksi"></div>', unsafe_allow_html=True)

    left, right = st.columns([1.55, 1], gap="large")
    with left:
        st.markdown(
            f"""
            <div class="featured-card">
                <div class="badge-dark">{escape(copy['tag'])}</div>
                <div class="mini-label">Hasil Prediksi Utama</div>
                <div class="big-result">
                    <div class="weather-icon">{escape(copy['icon'])}</div>
                    <div>
                        <div class="weather-name">{escape(copy['id'])}</div>
                        <div class="badge-soft">↗ {top_probability*100:.1f}% · {confidence_label(top_probability)}</div>
                    </div>
                </div>
                <p class="muted">{escape(copy['tone'])}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_status_strip(user_input, top_probability, risk)

    with right:
        st.markdown(
            f"""
            <div class="card">
                <div class="mini-label">Status Keputusan</div>
                <div class="big-result" style="gap:14px; margin-bottom:8px;">
                    <div class="weather-icon" style="width:56px;height:56px;border-radius:8px;font-size:1.85rem;">{escape(status['icon'])}</div>
                    <div>
                        <div style="font-size:1.55rem;font-weight:800;color:var(--ink);line-height:1.15;">{escape(status['title'])}</div>
                        <div class="muted" style="font-size:.95rem;">{escape(status['text'])}</div>
                    </div>
                </div>
                <div class="mini-label" style="margin-top:18px;">Peluang Hujan</div>
                <div class="confidence-number">{rain_probability*100:.1f}%</div>
                <div class="muted">Angka ini membantu user awam memahami risiko hujan, bukan hanya kelas prediksi utama.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_risk_panel(risk)

    st.write("")
    tab_summary, tab_probability, tab_recommendation, tab_batch, tab_model = st.tabs(
        ["Ringkasan", "Peluang Cuaca", "Rekomendasi", "Batch CSV", "Performa Model"]
    )

    with tab_summary:
        st.markdown('<div class="section-title">Kenapa hasilnya seperti itu?</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-subtitle">Bagian ini menerjemahkan input teknis menjadi alasan yang bisa dipahami orang awam.</div>',
            unsafe_allow_html=True,
        )
        c1, c2 = st.columns([1, 1], gap="large")
        with c1:
            render_insights(insights)
        with c2:
            st.markdown(
                """
                <div class="dark-card">
                    <div class="mini-label" style="color:rgba(255,255,255,.64);">Cara membaca hasil</div>
                    <div style="font-size:1.6rem;font-weight:800;line-height:1.2;margin-bottom:10px;">Bukan sekadar angka, tapi rekomendasi.</div>
                    <div style="color:rgba(255,255,255,.76);line-height:1.65;">
                        Model melihat pola dari suhu, kelembapan, awan, hujan, tekanan udara, UV, jarak pandang, musim, dan lokasi. Hasil tertinggi menjadi prediksi utama, lalu sistem memberi saran praktis agar pengguna tahu tindakan berikutnya.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.dataframe(input_summary_table(user_input), hide_index=True, use_container_width=True)
        st.markdown("#### Riwayat prediksi")
        render_history_controls(user_input, prediction, top_probability, rain_probability, risk)

    with tab_probability:
        st.markdown('<div class="section-title">Peluang setiap jenis cuaca</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-subtitle">Grafik ini menunjukkan kelas mana yang paling dipercaya model. Semakin tinggi bar, semakin besar peluangnya.</div>',
            unsafe_allow_html=True,
        )
        st.altair_chart(probability_chart(probability_df), use_container_width=True)
        pretty_prob = probability_df[["Icon", "Jenis Cuaca", "Peluang"]].copy()
        pretty_prob["Peluang"] = pretty_prob["Peluang"].map(lambda x: f"{x:.1f}%")
        st.dataframe(pretty_prob, hide_index=True, use_container_width=True)
        st.markdown("#### Bandingkan dengan preset lain")
        st.dataframe(
            scenario_comparison_table(pipeline, label_encoder, metadata, user_input),
            hide_index=True,
            use_container_width=True,
        )

    with tab_recommendation:
        st.markdown('<div id="rekomendasi"></div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Rekomendasi untuk pengguna</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-subtitle">Saran ini dibuat supaya aplikasi terasa berguna untuk kegiatan sehari-hari, bukan hanya demo machine learning.</div>',
            unsafe_allow_html=True,
        )
        render_recommendations(recs)
        st.markdown(
            """
            <div class="course-grid">
                <div class="course-tile"><div class="tag green">Outdoor</div><div class="tile-title">Aktivitas luar ruangan</div><div class="tile-text">Gunakan status keputusan untuk menentukan apakah kegiatan luar ruangan aman, perlu persiapan, atau sebaiknya ditunda.</div></div>
                <div class="course-tile"><div class="tag orange">Safety</div><div class="tile-title">Persiapan bepergian</div><div class="tile-text">Perhatikan hujan, jarak pandang, angin, dan UV agar pengguna tidak hanya tahu cuaca, tetapi juga risiko praktisnya.</div></div>
                <div class="course-tile"><div class="tag purple">Explainable</div><div class="tile-title">Mudah dijelaskan</div><div class="tile-text">Setiap hasil memiliki alasan sederhana sehingga cocok dipakai saat presentasi kepada dosen atau pengguna awam.</div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with tab_batch:
        st.markdown('<div class="section-title">Prediksi banyak data</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-subtitle">Gunakan template CSV, isi banyak baris kondisi cuaca, lalu upload kembali untuk mendapatkan hasil prediksi massal.</div>',
            unsafe_allow_html=True,
        )
        render_batch_tools(pipeline, label_encoder, metadata)

    with tab_model:
        st.markdown('<div id="performa-model"></div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Performa model</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-subtitle">Angka evaluasi dibuat dalam persen supaya lebih mudah dibaca. Akurasi sekitar 91% berarti model cukup kuat untuk demo klasifikasi cuaca.</div>',
            unsafe_allow_html=True,
        )
        render_metric_grid(metrics)
        st.markdown("#### Detail performa per kelas")
        st.dataframe(report_table(metrics), hide_index=True, use_container_width=True)
        matrix_chart = confusion_matrix_chart(metrics)
        if matrix_chart is not None:
            st.markdown("#### Confusion matrix")
            st.altair_chart(matrix_chart, use_container_width=True)
        with st.expander("Lihat data teknis input dan output"):
            st.write("Input yang dikirim ke model:")
            st.dataframe(input_df, hide_index=True, use_container_width=True)
            technical_prob = probability_df[["Weather Type", "Probability"]].copy()
            st.write("Probabilitas asli dari model:")
            st.dataframe(technical_prob, hide_index=True, use_container_width=True)

    export_df = input_df.copy()
    export_df["Prediksi"] = copy["id"]
    export_df["Confidence"] = f"{top_probability*100:.1f}%"
    csv_data = export_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download hasil prediksi (CSV)",
        data=csv_data,
        file_name="hasil_prediksi_cuaca.csv",
        mime="text/csv",
    )

    st.markdown(
        """
        <div class="cta-banner">
            <h3>Catatan penting</h3>
            <p>Aplikasi ini adalah demo klasifikasi cuaca berbasis machine learning dari dataset yang tersedia. Untuk keputusan kritis seperti penerbangan, pelayaran, atau mitigasi bencana, tetap gunakan sumber resmi cuaca real-time.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
