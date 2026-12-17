"""
Automobile Sales & Price Analysis — Streamlit Dashboard
=======================================================
Turns the whole notebook project into one interactive app:

  1. Data loading + cleaning pipeline (mileage / price / engine parsing,
     missing values, duplicates, IQR outlier capping, mileage category)
  2. EDA charts (brand, mileage, fuel, transmission, year, price, correlation)
  3. The 8 SQLite queries from the notebook (run live on the filtered data)
  4. Dashboard KPIs, price ranges, accident history, mileage categories
  5. Searchable data explorer + CSV download

Every categorical column (brand, model, fuel type, transmission, accident,
clean title, colours, mileage category, price range) is shown with ALL of its
categories side by side in their own columns / rows. Nothing is merged into an
"Other" bucket.

Run:
    pip install streamlit pandas numpy plotly matplotlib
    streamlit run streamlit_app.py

Data (any ONE of these works, checked in this order):
    * a CSV uploaded in the sidebar (raw used_cars.csv OR the cleaned CSV)
    * automobile_cleaned.csv or 'automobile_cleaned (1).csv' next to this file
      (or Automobile_Sales_Analysis/data/processed/automobile_cleaned.csv)
    * used_cars.csv  (same folder as this file, or ./data/used_cars.csv)
"""

import re
import sqlite3
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ----------------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Automobile Analytics Dashboard",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

pd.set_option("styler.render.max_elements", 5_000_000)

# Works on old and new Streamlit versions (use_container_width was replaced by width="stretch")
_ver = tuple(int(x) for x in re.findall(r"\d+", st.__version__)[:2])
STRETCH = {"width": "stretch"} if _ver >= (1, 50) else {"use_container_width": True}

HERE = Path(__file__).resolve().parent
CURRENT_YEAR = date.today().year

# Netflix-inspired palette: black canvas, signature red, ember / amber / ash accents
PALETTE = [
    "#E50914", "#FF6B4A", "#F5A623", "#C9C9D1", "#B20710",
    "#FF3D5A", "#FFD166", "#8E8E99", "#7A0A10", "#FF9E7A",
]
GRADIENTS = [
    "linear-gradient(135deg,#E50914,#7A0A10)",
    "linear-gradient(135deg,#34343d,#0f0f13)",
    "linear-gradient(135deg,#FF6B4A,#B20710)",
    "linear-gradient(135deg,#F5A623,#B3450B)",
    "linear-gradient(135deg,#8E0A24,#2B0510)",
    "linear-gradient(135deg,#4a4a55,#17171c)",
    "linear-gradient(135deg,#FF3D5A,#7D1240)",
    "linear-gradient(135deg,#C9102A,#3A0508)",
]
INK = "#F5F5F7"        # main text (light, on the black canvas)
MUTED = "#A3A3AD"      # secondary text
RED = "#E50914"

NF_RED = ["#5a070c", "#B20710", "#E50914", "#FF6B4A", "#FFC4A8"]
NF_AMBER = ["#5c3300", "#B36B00", "#F5A623", "#FFD166", "#FFF0C2"]
NF_FIRE = ["#4a0a05", "#B20710", "#FF4D2E", "#FF9E3D", "#FFE08A"]
NF_DIV = [[0, "#9CA3AF"], [0.5, "#1B1B20"], [1, "#E50914"]]

# Matplotlib colormaps used by the HTML tables (dark -> bright, so every cell glows red/amber/ash)
CMAP_DEFS = {
    "nf_crimson": ["#2a0508", "#7a0a10", "#E50914", "#FF5A5F"],
    "nf_fire":    ["#2b0a05", "#B20710", "#FF6A00", "#FFD166"],
    "nf_amber":   ["#2a1a05", "#A35A00", "#F5A623", "#FFE29A"],
    "nf_ember":   ["#1a0f05", "#7A2E0E", "#FF7A45", "#FFD9C2"],
    "nf_ash":     ["#16161b", "#3D3D48", "#8E8E99", "#E5E5EA"],
    "nf_rose":    ["#240612", "#7D1240", "#E83E8C", "#FFC2DD"],
    "nf_wine":    ["#1a0510", "#4A0F2E", "#9B1D52", "#E07A9F"],
    "nf_gold":    ["#1f1705", "#8A6B0A", "#FFC400", "#FFF1B8"],
    "nf_diverge": ["#9CA3AF", "#1B1B20", "#E50914"],
}
CMAP_ALIAS = {
    "Blues": "nf_crimson", "Reds": "nf_crimson", "PuBu": "nf_ember", "YlOrRd": "nf_fire",
    "OrRd": "nf_fire", "Oranges": "nf_amber", "GnBu": "nf_ash", "RdPu": "nf_rose",
    "PuRd": "nf_rose", "BuPu": "nf_wine", "Purples": "nf_wine", "YlGn": "nf_gold",
    "Greens": "nf_ash", "BuGn": "nf_ash", "YlGnBu": "nf_fire", "RdBu_r": "nf_diverge",
}
try:
    from matplotlib import colormaps as _mpl_cmaps
    from matplotlib.colors import LinearSegmentedColormap

    for _n, _c in CMAP_DEFS.items():
        if _n not in _mpl_cmaps:
            _mpl_cmaps.register(LinearSegmentedColormap.from_list(_n, _c), name=_n)
except Exception:  # noqa: BLE001  (fall back to the built-in colormap names)
    CMAP_ALIAS = {}


def cm(name: str) -> str:
    return CMAP_ALIAS.get(name, name)


MILEAGE_ORDER = ["Low Mileage", "Medium Mileage", "High Mileage"]
PRICE_RANGE_ORDER = ["Below 25K", "25K - 50K", "50K - 100K", "Above 100K"]
IQR_COLUMNS = ["price", "milage", "engine_capacity"]
CATEGORICAL_COLUMNS = [
    "brand", "model", "fuel_type", "transmission",
    "accident", "clean_title", "ext_col", "int_col",
]

LABELS = {
    "brand": "Brand", "model": "Model", "model_year": "Model Year",
    "milage": "Mileage", "fuel_type": "Fuel Type", "engine": "Engine",
    "transmission": "Transmission", "ext_col": "Exterior Colour",
    "int_col": "Interior Colour", "accident": "Accident History",
    "clean_title": "Clean Title", "price": "Price",
    "engine_capacity": "Engine Capacity (L)", "horsepower": "Horsepower",
    "mileage_category": "Mileage Category", "price_range": "Price Range",
    "car_age": "Car Age (yrs)", "miles_per_year": "Miles / Year",
    "price_per_mile": "Price / Mile", "mileage_source": "Mileage Source",
}

# ----------------------------------------------------------------------------
# STYLING (CSS) — black & red "streaming" glass theme
# ----------------------------------------------------------------------------
GLASS_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

:root {
  --red:#E50914; --red-dark:#B20710; --red-soft:#FF6B4A;
  --txt:__TXT__; --muted:__MUTED__;
  --glass: rgba(255,255,255,.055); --glass-strong: rgba(255,255,255,.09);
  --glass-border: rgba(255,255,255,.13);
}
html, body, [class*="css"], .stApp { font-family:'Poppins', sans-serif; }

/* ---------- CANVAS ---------- */
.stApp {
  color: var(--txt);
  background:
    radial-gradient(1100px 560px at 8% -8%,  rgba(229,9,20,.26), transparent 60%),
    radial-gradient(900px 520px at 100% 6%,  rgba(178,7,16,.20), transparent 58%),
    radial-gradient(800px 600px at 50% 120%, rgba(229,9,20,.14), transparent 60%),
    #0A0A0D;
  background-attachment: fixed;
}
.block-container { padding-top:1.2rem; padding-bottom:3rem; max-width:1500px; }
header[data-testid="stHeader"] { background: transparent; }

/* every piece of text readable on black, in any Streamlit theme */
.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp h5,.stApp p,.stApp label,.stApp li,
.stApp span, .stApp .stMarkdown, .stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stMarkdownContainer"] { color: var(--txt); }
.stApp [data-testid="stCaptionContainer"], .stApp small { color: var(--muted) !important; }

/* ---------- HERO ---------- */
.hero {
  position:relative; overflow:hidden; border-radius:28px; padding:36px 42px; margin-bottom:22px;
  color:#fff; border:1px solid var(--glass-border);
  background:
    radial-gradient(520px 260px at 88% 10%, rgba(229,9,20,.75), transparent 62%),
    linear-gradient(120deg,#0b0b0e 0%,#1d0507 55%,#46060b 100%);
  background-size:140% 140%; animation: heroShift 16s ease-in-out infinite;
  box-shadow: 0 22px 50px rgba(229,9,20,.28), inset 0 1px 0 rgba(255,255,255,.14);
}
.hero:before {
  content:""; position:absolute; left:0; top:0; bottom:0; width:7px;
  background:linear-gradient(180deg,#FF3D4A,#E50914 55%,#7A0A10);
  box-shadow:0 0 24px rgba(229,9,20,.9);
}
.hero .hero-title { color:#fff !important; font-weight:800; font-size:2.35rem; margin:0 0 8px 0; letter-spacing:-.01em; line-height:1.2; }
.hero .hero-title .accent { color:#E50914 !important; text-shadow:0 0 22px rgba(229,9,20,.7); }
.hero p  { color:rgba(255,255,255,.80) !important; margin:0; font-size:1.02rem; }
.hero .pill {
  display:inline-block; margin:16px 8px 0 0; padding:6px 15px; border-radius:30px;
  background:rgba(255,255,255,.08); border:1px solid rgba(255,255,255,.16);
  backdrop-filter: blur(10px); font-size:.82rem; color:#fff; transition:all .25s ease;
}
.hero .pill:hover { background:rgba(229,9,20,.35); border-color:rgba(229,9,20,.8); transform:translateY(-2px); }
@keyframes heroShift { 0%,100% {background-position:0% 50%;} 50% {background-position:100% 50%;} }

/* ---------- KPI CARDS (glass over colour) ---------- */
.kpi {
  position:relative; overflow:hidden; border-radius:20px; padding:20px 22px; color:#fff; min-height:132px;
  border:1px solid rgba(255,255,255,.16); backdrop-filter: blur(12px);
  box-shadow: 0 12px 28px rgba(0,0,0,.55), inset 0 1px 0 rgba(255,255,255,.18);
  transition: transform .25s ease, box-shadow .25s ease, border-color .25s ease;
}
.kpi:before {
  content:""; position:absolute; inset:0; pointer-events:none;
  background:linear-gradient(160deg, rgba(255,255,255,.22) 0%, rgba(255,255,255,0) 46%);
}
.kpi:hover { transform:translateY(-5px); border-color:rgba(255,255,255,.4);
  box-shadow: 0 16px 38px rgba(229,9,20,.45), inset 0 1px 0 rgba(255,255,255,.25); }
.kpi-label { font-size:.76rem; letter-spacing:.1em; text-transform:uppercase; opacity:.88; font-weight:600; }
.kpi-value { font-size:1.85rem; font-weight:800; line-height:1.25; margin:4px 0 2px; word-break:break-word; color:#fff; }
.kpi-sub   { font-size:.8rem; opacity:.82; }

/* ---------- CATEGORY CARDS ---------- */
.cat {
  position:relative; overflow:hidden; border-radius:18px; padding:16px 18px; color:#fff; min-height:128px;
  border:1px solid rgba(255,255,255,.15); backdrop-filter: blur(10px); margin-bottom:14px;
  box-shadow: 0 10px 24px rgba(0,0,0,.5), inset 0 1px 0 rgba(255,255,255,.16);
  transition: transform .25s ease, box-shadow .25s ease;
}
.cat:before { content:""; position:absolute; inset:0; pointer-events:none;
  background:linear-gradient(160deg, rgba(255,255,255,.2), rgba(255,255,255,0) 45%); }
.cat:hover { transform:translateY(-4px); box-shadow: 0 14px 32px rgba(229,9,20,.4), inset 0 1px 0 rgba(255,255,255,.22); }
.cat-name  { font-weight:700; font-size:.98rem; margin-bottom:6px; word-break:break-word; color:#fff; }
.cat-count { font-size:1.55rem; font-weight:800; line-height:1.1; color:#fff; }
.cat-meta  { font-size:.78rem; opacity:.92; margin-top:4px; color:#fff; }
.cat-bar   { height:6px; border-radius:6px; background:rgba(0,0,0,.35); margin-top:10px; }
.cat-bar > div { height:6px; border-radius:6px; background:#fff; box-shadow:0 0 10px rgba(255,255,255,.7); }

/* ---------- SECTION TITLES ---------- */
.sec { font-weight:700; font-size:1.25rem; margin:26px 0 12px 0; color:var(--txt);
  display:flex; align-items:center; gap:10px; }
.sec:before { content:""; width:6px; height:26px; border-radius:6px;
  background:linear-gradient(180deg,#FF3D4A,#E50914 60%,#7A0A10); box-shadow:0 0 14px rgba(229,9,20,.8); }
.sub { color:var(--muted); font-size:.9rem; margin:-6px 0 12px 16px; }

/* ---------- TABS ---------- */
.stTabs [data-baseweb="tab-list"] {
  gap:6px; background:var(--glass); padding:8px; border-radius:18px; flex-wrap:wrap;
  border:1px solid var(--glass-border); backdrop-filter: blur(14px);
  box-shadow: 0 10px 26px rgba(0,0,0,.45), inset 0 1px 0 rgba(255,255,255,.08);
}
.stTabs [data-baseweb="tab"] {
  height:44px; border-radius:12px; padding:0 18px !important; font-weight:600;
  background:transparent; transition:all .22s ease;
}
.stTabs [data-baseweb="tab"] p { color:var(--muted) !important; }
.stTabs [data-baseweb="tab"]:hover { background:rgba(229,9,20,.16); }
.stTabs [data-baseweb="tab"]:hover p { color:#fff !important; }
.stTabs [aria-selected="true"] {
  background:linear-gradient(120deg,#E50914,#B20710) !important;
  box-shadow:0 0 20px rgba(229,9,20,.6), inset 0 1px 0 rgba(255,255,255,.3);
}
.stTabs [aria-selected="true"] p { color:#fff !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display:none; }

/* ---------- CHART CARDS (glass) ---------- */
[data-testid="stPlotlyChart"] {
  background:var(--glass); border:1px solid var(--glass-border); border-radius:20px; padding:10px;
  backdrop-filter: blur(14px);
  box-shadow: 0 12px 30px rgba(0,0,0,.5), inset 0 1px 0 rgba(255,255,255,.08);
  transition: border-color .25s ease, box-shadow .25s ease;
}
[data-testid="stPlotlyChart"]:hover { border-color:rgba(229,9,20,.55);
  box-shadow: 0 14px 34px rgba(229,9,20,.25), inset 0 1px 0 rgba(255,255,255,.1); }

/* ---------- GLASS TABLES ---------- */
.tbl-wrap {
  border-radius:18px; overflow:auto; margin-bottom:12px; background:var(--glass);
  border:1px solid var(--glass-border); backdrop-filter: blur(14px);
  box-shadow: 0 12px 30px rgba(0,0,0,.5), inset 0 1px 0 rgba(255,255,255,.08);
}
.tbl-wrap table { border-collapse:collapse; width:100%; font-size:.86rem; }
.tbl-wrap th {
  position:sticky; top:0; z-index:2; padding:13px 14px; text-align:center !important;
  color:#fff !important; font-weight:600; letter-spacing:.03em; border:0 !important;
  background:linear-gradient(120deg,#5a070c,#B20710 45%,#E50914) !important;
  box-shadow:0 2px 12px rgba(229,9,20,.35);
}
.tbl-wrap td { padding:9px 14px; text-align:center; color:var(--txt);
  border-bottom:1px solid rgba(255,255,255,.07); transition:filter .15s ease; }
.tbl-wrap tbody tr:nth-child(even) td { background-color:rgba(255,255,255,.03); }
.tbl-wrap tbody tr:hover td { filter:brightness(1.25) saturate(1.1); }
.tbl-wrap::-webkit-scrollbar { height:9px; width:9px; }
.tbl-wrap::-webkit-scrollbar-thumb { background:rgba(229,9,20,.6); border-radius:8px; }

/* ---------- SIDEBAR ---------- */
section[data-testid="stSidebar"] {
  background: linear-gradient(180deg, rgba(24,8,10,.96) 0%, rgba(12,12,15,.98) 60%, rgba(30,5,8,.97) 100%);
  border-right:1px solid rgba(229,9,20,.35); backdrop-filter: blur(18px);
}
section[data-testid="stSidebar"] * { color:var(--txt); }
.brand-box {
  background:var(--glass-strong); border:1px solid var(--glass-border); border-radius:18px;
  padding:16px 18px; margin-bottom:14px; backdrop-filter: blur(10px);
  box-shadow: inset 0 1px 0 rgba(255,255,255,.12), 0 8px 22px rgba(0,0,0,.4);
}
.brand-box h2 { margin:0; font-size:1.4rem; font-weight:800; color:#fff !important; letter-spacing:-.01em; }
.brand-box h2 span { color:#E50914 !important; text-shadow:0 0 16px rgba(229,9,20,.7); }
.brand-box p { margin:2px 0 0 0; font-size:.78rem; color:var(--muted) !important; }

/* ---------- INPUTS (glass) ---------- */
/* control boxes: works with both old (data-baseweb) and new Streamlit markup */
[data-testid="stMultiSelect"] > div:last-child > div,
[data-testid="stSelectbox"] > div:last-child > div,
[data-testid="stTextInput"] div:has(> input),
[data-testid="stNumberInput"] div:has(> input),
[data-testid="stTextArea"] div:has(> textarea),
.stApp [data-baseweb="select"] > div, .stApp [data-baseweb="input"] > div, .stApp [data-baseweb="textarea"] > div {
  background:rgba(255,255,255,.07) !important; color:var(--txt) !important;
  border:1px solid rgba(255,255,255,.16) !important; border-radius:12px !important;
  transition:border-color .2s ease, box-shadow .2s ease;
}
[data-testid="stMultiSelect"] > div:last-child > div:hover,
[data-testid="stSelectbox"] > div:last-child > div:hover,
[data-testid="stMultiSelect"] > div:last-child > div:focus-within,
[data-testid="stSelectbox"] > div:last-child > div:focus-within,
[data-testid="stTextInput"] div:has(> input):focus-within,
[data-testid="stTextArea"] div:has(> textarea):focus-within {
  border-color:rgba(229,9,20,.9) !important; box-shadow:0 0 0 3px rgba(229,9,20,.22);
}
.stApp input, .stApp textarea { background:transparent !important; border:0 !important; color:var(--txt) !important; box-shadow:none !important; }
.stApp input::placeholder, .stApp textarea::placeholder { color:var(--muted) !important; opacity:1; }
[data-testid="stSelectbox"] > div:last-child > div, [data-testid="stSelectbox"] > div:last-child > div * { color:var(--txt) !important; }
[data-testid="stMultiSelect"] > div:last-child > div { color:var(--txt) !important; }

/* dropdown lists */
div[data-testid="stSelectboxVirtualDropdown"], [role="listbox"], ul[role="listbox"],
[data-baseweb="popover"] [role="listbox"], [data-baseweb="menu"] {
  background:#17171c !important; border:1px solid rgba(229,9,20,.45); border-radius:12px;
}
[role="option"], [role="option"] * { color:var(--txt) !important; background:transparent !important; }
[role="option"]:hover, [role="option"][aria-selected="true"] { background:rgba(229,9,20,.28) !important; }
[data-baseweb="popover"] > div { background:transparent !important; }

/* selected tags in multiselects */
[data-testid="stMultiSelectTagsContainer"] [data-baseweb="tag"], .stApp [data-baseweb="tag"] {
  background:linear-gradient(120deg,#E50914,#B20710) !important; border-radius:8px !important;
}
[data-testid="stMultiSelectTagsContainer"] [data-baseweb="tag"] *, .stApp [data-baseweb="tag"] * { color:#fff !important; }

[data-testid="stSlider"] [role="slider"] { background:#E50914 !important; box-shadow:0 0 12px rgba(229,9,20,.9); border-color:#fff !important; }
[data-testid="stSliderThumbValue"], [data-testid="stSliderTickBarMin"], [data-testid="stSliderTickBarMax"] { color:#FF6B6B !important; }

[data-testid="stFileUploader"] section {
  background:var(--glass); border:1px dashed rgba(229,9,20,.6); border-radius:14px;
}
[data-testid="stFileUploader"] section * { color:var(--txt) !important; }
[data-testid="stFileUploader"] button { background:rgba(255,255,255,.1) !important; border:1px solid rgba(255,255,255,.25) !important; }

[data-testid="stExpander"] { background:var(--glass); border:1px solid var(--glass-border); border-radius:14px; }
[data-testid="stExpander"] summary p { color:var(--txt) !important; }
[data-testid="stCode"] pre, [data-testid="stCode"] code { background:#101014 !important; color:#F5F5F7 !important; }
[data-testid="stAlert"] { background:rgba(229,9,20,.10) !important; border:1px solid rgba(229,9,20,.4); border-radius:14px; }
[data-testid="stAlert"] * { color:var(--txt) !important; }

div[data-testid="stDownloadButton"] button, .stButton button {
  background:linear-gradient(120deg,#E50914,#B20710); color:#fff !important; border:1px solid rgba(255,255,255,.2);
  border-radius:12px; font-weight:600; padding:.55rem 1.2rem; transition:all .22s ease;
  box-shadow:0 6px 18px rgba(229,9,20,.35);
}
div[data-testid="stDownloadButton"] button:hover, .stButton button:hover {
  transform:translateY(-2px); box-shadow:0 10px 26px rgba(229,9,20,.6); filter:brightness(1.1);
}
div[data-testid="stDownloadButton"] button p, .stButton button p { color:#fff !important; }
</style>
""".replace("__TXT__", INK).replace("__MUTED__", MUTED)

st.markdown(GLASS_CSS, unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# DATA LOADING + CLEANING (mirrors the notebook step by step)
# ----------------------------------------------------------------------------
def _detect_outliers(data: pd.DataFrame, column: str):
    q1, q3 = data[column].quantile(0.25), data[column].quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_out = int(((data[column] < lower) | (data[column] > upper)).sum())
    return q1, q3, iqr, lower, upper, n_out


def clean_raw(df_raw: pd.DataFrame):
    """Full cleaning pipeline from the notebook. Returns (clean_df, log)."""
    df = df_raw.copy()
    log = {"raw_rows": len(df), "raw_cols": df.shape[1]}

    # Missing report BEFORE cleaning
    log["missing_before"] = pd.DataFrame(
        {
            "Missing Values": df.isnull().sum(),
            "Missing Percentage": df.isnull().mean() * 100,
        }
    ).sort_values("Missing Values", ascending=False)

    # Mileage / price / year
    df["milage"] = pd.to_numeric(
        df["milage"].astype("string").str.extract(r"([\d,]+(?:\.\d+)?)")[0]
        .str.replace(",", "", regex=False),
        errors="coerce",
    )
    df["price"] = pd.to_numeric(
        df["price"].astype("string").str.replace(r"[$,]", "", regex=True).str.strip(),
        errors="coerce",
    )
    df["model_year"] = pd.to_numeric(df["model_year"], errors="coerce")

    # Engine capacity + horsepower
    df["engine_capacity"] = pd.to_numeric(
        df["engine"].astype("string").str.extract(r"(\d+(?:\.\d+)?)\s*L", expand=False),
        errors="coerce",
    )
    df["horsepower"] = pd.to_numeric(
        # NOTE: the notebook used r"(\d+)\s*HP", which on "300.0HP" captures only the "0".
        # This version captures the full number (300.0).
        df["engine"].astype("string").str.extract(r"(\d+(?:\.\d+)?)\s*HP", expand=False),
        errors="coerce",
    )

    # Plain float columns (avoids nullable-Int64 issues when imputing medians)
    for col in ["milage", "price", "model_year", "engine_capacity", "horsepower"]:
        df[col] = df[col].astype("float64")

    # Categorical missing values -> "Unknown"
    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].astype("string").str.strip()
        df[col] = df[col].replace(["", "nan", "None", "?", "N/A"], pd.NA).fillna("Unknown").astype(str)

    # Drop rows without target price; median-impute numeric columns
    df = df.dropna(subset=["price"]).copy()
    log["rows_no_price_dropped"] = log["raw_rows"] - len(df)
    for col in ["milage", "engine_capacity", "horsepower"]:
        med = df[col].median()
        if pd.notna(med):
            df[col] = df[col].fillna(med)

    # Duplicates
    before = len(df)
    df = df.drop_duplicates().copy()
    log["duplicates_removed"] = before - len(df)

    # IQR outlier capping (keep originals)
    out_rows = []
    for col in IQR_COLUMNS:
        q1, q3, iqr, lower, upper, n_out = _detect_outliers(df, col)
        df[col + "_original"] = df[col].copy()
        df[col] = df[col].clip(lower=lower, upper=upper)
        out_rows.append(
            {"Column": LABELS.get(col, col), "Q1": q1, "Q3": q3, "IQR": iqr,
             "Lower Limit": lower, "Upper Limit": upper, "Outliers Capped": n_out}
        )
    log["outliers"] = pd.DataFrame(out_rows)
    log["final_rows"] = len(df)
    log["was_raw"] = True
    return df.reset_index(drop=True), log


def prepare_cleaned(df: pd.DataFrame):
    """Light-touch preparation for an already cleaned CSV."""
    df = df.copy()
    for col in CATEGORICAL_COLUMNS:
        if col in df:
            df[col] = df[col].astype("string").fillna("Unknown").astype(str)
    log = {"raw_rows": len(df), "final_rows": len(df), "was_raw": False,
           "duplicates_removed": 0, "rows_no_price_dropped": 0}

    # The notebook's horsepower regex returned 0 for every row. If the cleaned file has that
    # problem and still contains the engine text, re-extract horsepower correctly.
    if "engine" in df.columns and df["horsepower"].nunique() <= 1:
        hp = pd.to_numeric(
            df["engine"].astype("string").str.extract(r"(\d+(?:\.\d+)?)\s*HP", expand=False),
            errors="coerce",
        ).astype("float64")
        if hp.notna().any():
            df["horsepower"] = hp.fillna(hp.median())
            log["hp_fixed"] = True
    out_rows = []
    for col in IQR_COLUMNS:
        orig = col + "_original"
        if orig in df.columns:
            q1, q3, iqr, lower, upper, n_out = _detect_outliers(
                df.assign(**{col: df[orig]}), col
            )
            out_rows.append(
                {"Column": LABELS.get(col, col), "Q1": q1, "Q3": q3, "IQR": iqr,
                 "Lower Limit": lower, "Upper Limit": upper, "Outliers Capped": n_out}
            )
    if out_rows:
        log["outliers"] = pd.DataFrame(out_rows)
    return df, log


MILEAGE_ALIASES = ["milage", "mileage", "miles", "odometer", "mileage_miles"]


def _parse_miles(col: pd.Series) -> pd.Series:
    """Numbers stay numbers; text like '51,000 mi.' is parsed into 51000.0."""
    if pd.api.types.is_numeric_dtype(col):
        return col.astype("float64")
    txt = col.astype("string").str.extract(r"([\d,]+(?:\.\d+)?)")[0].str.replace(",", "", regex=False)
    return pd.to_numeric(txt, errors="coerce").astype("float64")


def normalize_mileage(df: pd.DataFrame, log: dict):
    """Make sure a clean numeric `milage` column exists, whatever the file looked like."""
    df = df.copy()
    src = next((c for c in df.columns if c.lower() in MILEAGE_ALIASES), None)
    if src is None:
        src = next((c for c in df.columns
                    if "mil" in c.lower() and not c.endswith("_original") and c != "mileage_category"), None)
    if src is None:
        df["milage"] = np.nan
    elif src != "milage":
        df["milage"] = df[src]
    df["milage"] = _parse_miles(df["milage"])
    if "milage_original" in df.columns:
        df["milage_original"] = _parse_miles(df["milage_original"])
        # capped column empty/missing -> fall back to the original values
        df["milage"] = df["milage"].fillna(df["milage_original"])
    log["mileage_found"] = int(df["milage"].notna().sum())
    log["mileage_empty"] = int(df["milage"].isna().sum())
    return df, log


def looks_clean(df: pd.DataFrame) -> bool:
    return {"engine_capacity", "horsepower"}.issubset(df.columns) and pd.api.types.is_numeric_dtype(df["price"])


@st.cache_data(show_spinner="Loading and cleaning data…")
def load_data(file_bytes: bytes | None, path_str: str | None):
    import io
    if file_bytes is not None:
        raw = pd.read_csv(io.BytesIO(file_bytes))
    else:
        raw = pd.read_csv(path_str)
    df_out, log_out = clean_raw(raw) if not looks_clean(raw) else prepare_cleaned(raw)
    return normalize_mileage(df_out, log_out)


def find_default_file() -> str | None:
    """Look for the dataset next to this file / in the working folder.
    Handles download names such as 'automobile_cleaned (1).csv'."""
    exact = [
        "Automobile_Sales_Analysis/data/processed/automobile_cleaned.csv",
        "data/processed/automobile_cleaned.csv",
        "automobile_cleaned.csv",
        "used_cars.csv",
        "data/used_cars.csv",
        "/content/used_cars.csv",
    ]
    for c in exact:
        for base in (HERE, Path.cwd()):
            p = (base / c) if not c.startswith("/") else Path(c)
            if p.exists():
                return str(p)
    # Fallback: any CSV whose name contains "automobile_cleaned" or "used_cars"
    for base in (HERE, Path.cwd(), HERE / "data"):
        if base.exists():
            for pattern in ("automobile_cleaned*.csv", "used_cars*.csv"):
                hits = sorted(base.glob(pattern))
                if hits:
                    return str(hits[0])
    return None


def enrich(df: pd.DataFrame, use_capped: bool) -> pd.DataFrame:
    """Derived columns: car age, per-car mileage calculations, mileage category, price range."""
    df = df.copy()
    if not use_capped:
        for col in IQR_COLUMNS:
            if col + "_original" in df.columns:
                df[col] = df[col + "_original"]

    # ---- per-car mileage calculation ------------------------------------
    df["car_age"] = (CURRENT_YEAR - df["model_year"]).clip(lower=0)
    age = df["car_age"].clip(lower=1)                       # a brand-new car counts as 1 year

    known = df["milage"].notna() & age.notna()
    annual = (df.loc[known, "milage"] / age[known]).median() if known.any() else np.nan
    if not np.isfinite(annual) or annual <= 0:
        annual = 12000.0                                    # typical US annual mileage

    df["mileage_source"] = np.where(df["milage"].notna(), "Recorded", "Estimated")
    est_age = age.fillna(age.median() if age.notna().any() else 5.0)
    df["milage"] = df["milage"].fillna(est_age * annual).round(0)   # estimate = age x median miles/year

    df["miles_per_year"] = df["milage"] / age
    df["price_per_mile"] = df["price"] / df["milage"].clip(lower=1)

    # ---- categories -------------------------------------------------------
    df["mileage_category"] = np.select(
        [df["milage"] < 30000, df["milage"] < 70000],
        ["Low Mileage", "Medium Mileage"],
        default="High Mileage",
    )
    df["price_range"] = np.select(
        [df["price"] < 25000, df["price"] < 50000, df["price"] < 100000],
        ["Below 25K", "25K - 50K", "50K - 100K"],
        default="Above 100K",
    )
    return df


# ----------------------------------------------------------------------------
# UI HELPERS
# ----------------------------------------------------------------------------
def money(v, decimals=0):
    return "–" if pd.isna(v) else f"${v:,.{decimals}f}"


def section(title: str, subtitle: str | None = None):
    st.markdown(f'<div class="sec">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<div class="sub">{subtitle}</div>', unsafe_allow_html=True)


def kpi(label, value, sub="", idx=0):
    return (
        f'<div class="kpi" style="background:{GRADIENTS[idx % len(GRADIENTS)]}">'
        f'<div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div></div>'
    )


def kpi_row(items):
    cols = st.columns(len(items))
    for i, (c, it) in enumerate(zip(cols, items)):
        c.markdown(kpi(*it, idx=i), unsafe_allow_html=True)


def category_cards(df, col, order=None, per_row=4):
    """One card (own column) per category. No categories are merged."""
    g = df.groupby(col, observed=True).agg(cars=("price", "size"), avg=("price", "mean"))
    g = g.reindex(order).dropna(how="all") if order else g.sort_values("cars", ascending=False)
    total = g["cars"].sum()
    max_cars = g["cars"].max()
    cats = list(g.index)
    for start in range(0, len(cats), per_row):
        cols = st.columns(per_row)
        for j, cat in enumerate(cats[start:start + per_row]):
            r = g.loc[cat]
            pct = r["cars"] / total * 100
            width = r["cars"] / max_cars * 100
            cols[j].markdown(
                f'<div class="cat" style="background:{GRADIENTS[(start + j) % len(GRADIENTS)]}">'
                f'<div class="cat-name">{cat}</div>'
                f'<div class="cat-count">{int(r["cars"]):,}</div>'
                f'<div class="cat-meta">{pct:.1f}% of cars · avg {money(r["avg"])}</div>'
                f'<div class="cat-bar"><div style="width:{width:.1f}%"></div></div></div>',
                unsafe_allow_html=True,
            )


def gradient_table(df, gradients=None, formats=None, max_height=430, max_rows=1000):
    """Beautiful HTML table: gradient header + per-column colour gradients."""
    shown = df.head(max_rows)
    shown = shown.copy()
    sty = shown.style.hide(axis="index")
    if formats:
        sty = sty.format({k: v for k, v in formats.items() if k in shown.columns}, na_rep="–")
    for col, cmap in (gradients or {}).items():
        if col in shown.columns and pd.api.types.is_numeric_dtype(shown[col]):
            sty = sty.background_gradient(cmap=cm(cmap), subset=[col])
    html = re.sub(r">\s+<", "><", sty.to_html())
    st.markdown(
        f'<div class="tbl-wrap" style="max-height:{max_height}px">{html}</div>',
        unsafe_allow_html=True,
    )
    if len(df) > max_rows:
        st.caption(f"Showing first {max_rows:,} of {len(df):,} rows — see the Data Explorer tab for everything.")


def style_fig(fig, height=400, legend=True):
    grid = "rgba(255,255,255,.09)"
    fig.update_layout(
        height=height,
        template="plotly_dark",
        font=dict(family="Poppins, sans-serif", color=INK, size=12),
        margin=dict(l=20, r=20, t=55, b=25),
        title=dict(font=dict(size=16, color=INK), x=0.02),
        showlegend=legend,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=-0.2, font=dict(color=INK)),
        hoverlabel=dict(bgcolor="#17171c", bordercolor=RED, font=dict(color="#fff", family="Poppins")),
    )
    fig.update_xaxes(gridcolor=grid, zerolinecolor=grid, linecolor=grid)
    fig.update_yaxes(gridcolor=grid, zerolinecolor=grid, linecolor=grid)
    return fig


def chart(fig, **kw):
    st.plotly_chart(style_fig(fig, **kw), theme=None, **STRETCH)


def topn_slider(label, n, default=15, key=None):
    if n <= 5:
        return n
    return st.slider(label, 5, n, min(default, n), key=key)


def group_stats(df, by):
    g = (
        df.groupby(by, observed=True)
        .agg(
            Cars=("price", "size"),
            Avg_Price=("price", "mean"),
            Median_Price=("price", "median"),
            Min_Price=("price", "min"),
            Max_Price=("price", "max"),
            Avg_Mileage=("milage", "mean"),
            Avg_Horsepower=("horsepower", "mean"),
        )
        .reset_index()
        .sort_values("Cars", ascending=False)
    )
    g["Share_%"] = g["Cars"] / g["Cars"].sum() * 100
    g = g.rename(columns={**LABELS, "Avg_Price": "Avg Price", "Median_Price": "Median Price",
                          "Min_Price": "Min Price", "Max_Price": "Max Price",
                          "Avg_Mileage": "Avg Mileage", "Avg_Horsepower": "Avg HP",
                          "Share_%": "Share %"})
    return g[[by_label for by_label in [LABELS.get(by, by), "Cars", "Share %", "Avg Price", "Median Price",
                                       "Min Price", "Max Price", "Avg Mileage", "Avg HP"]]]


STAT_GRADIENTS = {
    "Cars": "Blues", "Share %": "PuBu", "Avg Price": "YlOrRd", "Median Price": "Oranges",
    "Min Price": "GnBu", "Max Price": "RdPu", "Avg Mileage": "BuPu", "Avg HP": "YlGn",
}
STAT_FORMATS = {
    "Cars": "{:,.0f}", "Share %": "{:.2f}%", "Avg Price": "${:,.0f}", "Median Price": "${:,.0f}",
    "Min Price": "${:,.0f}", "Max Price": "${:,.0f}", "Avg Mileage": "{:,.0f}", "Avg HP": "{:,.0f}",
}

CSS_COLOURS = {
    "black": "#111827", "white": "#F3F4F6", "silver": "#C0C0C0", "gray": "#6B7280",
    "grey": "#6B7280", "blue": "#2563EB", "red": "#DC2626", "green": "#16A34A",
    "brown": "#78350F", "beige": "#D6C6A5", "gold": "#CA8A04", "yellow": "#FACC15",
    "orange": "#F97316", "purple": "#7C3AED", "pink": "#EC4899", "tan": "#C2A878",
    "maroon": "#7F1D1D", "burgundy": "#7F1D1D", "bronze": "#A16207", "graphite": "#374151",
    "charcoal": "#374151", "ebony": "#1F2937", "teal": "#0D9488", "turquoise": "#14B8A6",
    "cream": "#FEF3C7", "ivory": "#FFFBEB", "copper": "#B45309", "navy": "#1E3A8A",
}


def colour_hex(name: str) -> str:
    for word in re.findall(r"[a-z]+", name.lower()):
        if word in CSS_COLOURS:
            return CSS_COLOURS[word]
    return "#94A3B8"


# ----------------------------------------------------------------------------
# SIDEBAR — DATA SOURCE + FILTERS
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div class="brand-box"><h2>Auto<span>Analytics</span></h2>'
        "<p>Automobile Sales &amp; Price Analysis</p></div>",
        unsafe_allow_html=True,
    )
    st.markdown("### 📁 Data")
    uploaded = st.file_uploader("Upload used_cars.csv or the cleaned CSV", type=["csv"])
    use_capped = st.toggle(
        "Use IQR-capped values", value=True,
        help="ON = outliers in price, mileage and engine capacity are capped (as in the notebook). "
             "OFF = original values.",
    )

default_path = find_default_file()
if uploaded is None and default_path is None:
    st.markdown(
        '<div class="hero"><h1>🚗 Automobile Analytics Dashboard</h1>'
        "<p>Upload your dataset in the sidebar to get started.</p></div>",
        unsafe_allow_html=True,
    )
    st.info(
        "No dataset found. Upload **used_cars.csv** (raw) or **automobile_cleaned.csv** in the sidebar, "
        "or place one of them next to `streamlit_app.py`."
    )
    st.stop()

try:
    base_df, load_log = load_data(uploaded.getvalue() if uploaded else None, default_path)
except Exception as exc:  # noqa: BLE001
    st.error(f"Could not read the dataset: {exc}")
    st.stop()

full_df = enrich(base_df, use_capped)

with st.sidebar:
    st.markdown("### 🎛️ Filters")
    st.caption("Leave a filter empty to include every category.")
    sel_brand = st.multiselect("Brand", sorted(full_df["brand"].unique()), placeholder="All brands")
    sel_fuel = st.multiselect("Fuel type", sorted(full_df["fuel_type"].unique()), placeholder="All fuel types")
    sel_trans = st.multiselect("Transmission", sorted(full_df["transmission"].unique()), placeholder="All transmissions")
    sel_acc = st.multiselect("Accident history", sorted(full_df["accident"].unique()), placeholder="All")
    sel_mil = st.multiselect("Mileage category", MILEAGE_ORDER, placeholder="All")

    y_lo, y_hi = int(full_df["model_year"].min()), int(full_df["model_year"].max())
    year_rng = st.slider("Model year", y_lo, y_hi, (y_lo, y_hi)) if y_lo < y_hi else (y_lo, y_hi)

    p_lo, p_hi = int(full_df["price"].min()), int(full_df["price"].max())
    price_rng = st.slider("Price (USD)", p_lo, p_hi, (p_lo, p_hi), step=max(1, (p_hi - p_lo) // 200)) if p_lo < p_hi else (p_lo, p_hi)

df = full_df.copy()
if sel_brand:
    df = df[df["brand"].isin(sel_brand)]
if sel_fuel:
    df = df[df["fuel_type"].isin(sel_fuel)]
if sel_trans:
    df = df[df["transmission"].isin(sel_trans)]
if sel_acc:
    df = df[df["accident"].isin(sel_acc)]
if sel_mil:
    df = df[df["mileage_category"].isin(sel_mil)]
df = df[df["model_year"].between(*year_rng) & df["price"].between(*price_rng)]

with st.sidebar:
    st.markdown("---")
    st.markdown(f"**{len(df):,}** of **{len(full_df):,}** cars match")

# ----------------------------------------------------------------------------
# HERO
# ----------------------------------------------------------------------------
st.markdown(
    f"""
<div class="hero">
  <div class="hero-title">🚗 Automobile <span class="accent">Analytics</span> Dashboard</div>
  <p>Sales and price analysis across brands, fuel types, transmissions, model years and condition.</p>
  <span class="pill">📦 {len(df):,} vehicles</span>
  <span class="pill">🏷️ {df['brand'].nunique()} brands</span>
  <span class="pill">⛽ {df['fuel_type'].nunique()} fuel types</span>
  <span class="pill">⚙️ {df['transmission'].nunique()} transmissions</span>
  <span class="pill">{'✂️ Outliers capped' if use_capped else '📏 Original values'}</span>
</div>
""",
    unsafe_allow_html=True,
)

if df.empty:
    st.warning("No cars match the current filters. Loosen a filter in the sidebar.")
    st.stop()

tabs = st.tabs([
    "📊 Overview", "🏷️ Brands", "⛽ Fuel & Transmission", "📅 Year & Mileage",
    "🛡️ Condition & Colours", "🔗 Correlation", "🧮 SQL Insights",
    "🗂️ Data Explorer", "🧹 Data Quality",
])

# ============================================================================
# TAB 1 — OVERVIEW
# ============================================================================
with tabs[0]:
    section("Key Metrics")
    kpi_row([
        ("Total Automobiles", f"{len(df):,}", "Available records"),
        ("Average Price", money(df["price"].mean()), "Average listed price"),
        ("Median Price", money(df["price"].median()), "Middle listed price"),
        ("Highest Price", money(df["price"].max()), "Most expensive listing"),
        ("Average Mileage", f"{df['milage'].mean():,.0f} mi", "Average miles driven"),
    ])
    st.write("")
    kpi_row([
        ("Most Common Brand", df["brand"].mode()[0], f"{(df['brand'] == df['brand'].mode()[0]).sum():,} cars"),
        ("Most Common Fuel", df["fuel_type"].mode()[0], f"{(df['fuel_type'] == df['fuel_type'].mode()[0]).sum():,} cars"),
        ("Most Common Transmission", df["transmission"].mode()[0], f"{(df['transmission'] == df['transmission'].mode()[0]).sum():,} cars"),
        ("Newest Model Year", f"{int(df['model_year'].max())}", "Latest model"),
        ("Oldest Model Year", f"{int(df['model_year'].min())}", "Earliest model"),
    ])

    section("Price Distribution", "How listing prices are spread, and how many cars sit in each price range.")
    c1, c2 = st.columns([3, 2])
    with c1:
        fig = px.histogram(df, x="price", nbins=40, marginal="box", color_discrete_sequence=["#E50914"],
                           labels={"price": "Price (USD)"}, title="Distribution of Automobile Prices")
        fig.update_traces(marker_line_width=0.5, marker_line_color="#0A0A0D", selector=dict(type="histogram"))
        chart(fig, height=430, legend=False)
    with c2:
        pr = df["price_range"].value_counts().reindex(PRICE_RANGE_ORDER).dropna().reset_index()
        pr.columns = ["Price Range", "Cars"]
        fig = px.bar(pr, x="Price Range", y="Cars", color="Price Range", text="Cars",
                     color_discrete_sequence=PALETTE, title="Cars by Price Range")
        fig.update_traces(textposition="outside")
        chart(fig, height=430, legend=False)

    section("Price Range Categories", "Each price range has its own card.")
    category_cards(df, "price_range", order=PRICE_RANGE_ORDER)

    section("Summary Statistics")
    desc = df[["price", "milage", "model_year", "engine_capacity", "horsepower"]].describe().T.reset_index()
    desc.columns = ["Feature", "Count", "Mean", "Std", "Min", "25%", "50%", "75%", "Max"]
    desc["Feature"] = desc["Feature"].map(lambda x: LABELS.get(x, x))
    gradient_table(
        desc,
        gradients={c: g for c, g in zip(["Mean", "Std", "Min", "25%", "50%", "75%", "Max"],
                                         ["YlOrRd", "Purples", "GnBu", "Blues", "Oranges", "PuRd", "YlGn"])},
        formats={c: "{:,.2f}" for c in desc.columns if c != "Feature"} | {"Count": "{:,.0f}"},
        max_height=300,
    )

# ============================================================================
# TAB 2 — BRANDS
# ============================================================================
with tabs[1]:
    section("Brand Analysis", "Every brand is listed individually — nothing is grouped into 'Other'.")
    n_brands = df["brand"].nunique()
    topn = topn_slider("Brands to show in charts", n_brands, 15, key="brand_n")
    stats = group_stats(df, "brand")

    c1, c2 = st.columns(2)
    with c1:
        top = stats.sort_values("Avg Price", ascending=False).head(topn)
        fig = px.bar(top, x="Brand", y="Avg Price", color="Avg Price", color_continuous_scale=NF_AMBER,
                     title=f"Top {len(top)} Brands by Average Price", text_auto=".2s")
        fig.update_layout(coloraxis_showscale=False)
        chart(fig, height=430, legend=False)
    with c2:
        top = stats.head(topn)
        fig = px.bar(top, x="Brand", y="Cars", color="Cars", color_continuous_scale=NF_RED,
                     title=f"Top {len(top)} Brands by Number of Cars", text_auto=True)
        fig.update_layout(coloraxis_showscale=False)
        chart(fig, height=430, legend=False)

    section("All Brands — Detailed Table")
    gradient_table(stats, STAT_GRADIENTS, STAT_FORMATS, max_height=520)

    section("Brand → Model Drill-down", "Pick a brand to see each of its models separately.")
    brand_pick = st.selectbox("Brand", sorted(df["brand"].unique()), key="brand_pick")
    sub = df[df["brand"] == brand_pick]
    m_stats = group_stats(sub, "model")
    c1, c2 = st.columns([2, 3])
    with c1:
        kpi_row([("Models", f"{sub['model'].nunique()}", brand_pick), ("Cars", f"{len(sub):,}", "in selection")])
    with c2:
        mt = m_stats.sort_values("Avg Price", ascending=False).head(topn_slider("Models to show", sub["model"].nunique(), 12, key="model_n"))
        fig = px.bar(mt, x="Avg Price", y="Model", orientation="h", color="Avg Price",
                     color_continuous_scale=NF_FIRE, title=f"{brand_pick}: Average Price by Model")
        fig.update_layout(coloraxis_showscale=False, yaxis=dict(autorange="reversed"))
        chart(fig, height=max(320, 28 * len(mt) + 120), legend=False)
    gradient_table(m_stats, STAT_GRADIENTS, STAT_FORMATS, max_height=420)

# ============================================================================
# TAB 3 — FUEL & TRANSMISSION
# ============================================================================
with tabs[2]:
    section("Fuel Types", "One card per fuel type.")
    category_cards(df, "fuel_type")

    c1, c2 = st.columns(2)
    fuel_stats = group_stats(df, "fuel_type")
    with c1:
        fig = px.pie(fuel_stats, names="Fuel Type", values="Cars", hole=0.55,
                     color_discrete_sequence=PALETTE, title="Distribution of Automobile Fuel Types")
        fig.update_traces(textinfo="percent", textposition="inside",
                          marker=dict(line=dict(color="#0A0A0D", width=2)))
        chart(fig, height=430)
    with c2:
        fs = fuel_stats.sort_values("Avg Price", ascending=False)
        fig = px.bar(fs, x="Fuel Type", y="Avg Price", color="Fuel Type", text_auto=".3s",
                     color_discrete_sequence=PALETTE, title="Average Automobile Price by Fuel Type")
        chart(fig, height=430, legend=False)
    gradient_table(fuel_stats, STAT_GRADIENTS, STAT_FORMATS, max_height=330)

    section("Transmission", "Every transmission variant is kept as its own category.")
    t_stats = group_stats(df, "transmission")
    n_trans = len(t_stats)
    topn_t = topn_slider("Transmissions to show in charts", n_trans, 12, key="trans_n")
    c1, c2 = st.columns(2)
    with c1:
        tt = t_stats.head(topn_t)
        fig = px.bar(tt, x="Cars", y="Transmission", orientation="h", color="Cars",
                     color_continuous_scale=NF_RED, title="Cars per Transmission", text_auto=True)
        fig.update_layout(coloraxis_showscale=False, yaxis=dict(autorange="reversed"))
        chart(fig, height=max(340, 30 * len(tt) + 120), legend=False)
    with c2:
        order = list(t_stats.head(topn_t)["Transmission"])
        fig = px.box(df[df["transmission"].isin(order)], x="transmission", y="price", color="transmission",
                     category_orders={"transmission": order}, color_discrete_sequence=PALETTE,
                     labels={"transmission": "Transmission", "price": "Price (USD)"},
                     title="Car Price Distribution by Transmission Type")
        fig.update_xaxes(tickangle=-40)
        chart(fig, height=max(340, 30 * len(order) + 120), legend=False)
    gradient_table(t_stats, STAT_GRADIENTS, STAT_FORMATS, max_height=460)

# ============================================================================
# TAB 4 — YEAR & MILEAGE
# ============================================================================
with tabs[3]:
    section("Mileage Categories", "Low < 30,000 mi · Medium < 70,000 mi · High ≥ 70,000 mi")
    category_cards(df, "mileage_category", order=MILEAGE_ORDER, per_row=3)

    c1, c2 = st.columns(2)
    m_stats = group_stats(df, "mileage_category")
    m_stats["__o"] = m_stats["Mileage Category"].map({k: i for i, k in enumerate(MILEAGE_ORDER)})
    m_stats = m_stats.sort_values("__o").drop(columns="__o")
    with c1:
        fig = px.bar(m_stats, x="Mileage Category", y="Cars", color="Mileage Category", text_auto=True,
                     color_discrete_sequence=["#46D369", "#F5A623", "#E50914"], title="Cars by Mileage Category")
        chart(fig, height=400, legend=False)
    with c2:
        fig = px.bar(m_stats, x="Mileage Category", y="Avg Price", color="Mileage Category", text_auto=".3s",
                     color_discrete_sequence=["#46D369", "#F5A623", "#E50914"], title="Average Price by Mileage Category")
        chart(fig, height=400, legend=False)
    gradient_table(m_stats, STAT_GRADIENTS, STAT_FORMATS, max_height=220)

    section("Mileage vs Price")
    sample = df.sample(min(len(df), 6000), random_state=7)
    fig = px.scatter(sample, x="milage", y="price", color="fuel_type", opacity=0.6,
                     color_discrete_sequence=PALETTE, hover_data=["brand", "model", "model_year"],
                     labels={"milage": "Mileage (Miles)", "price": "Price (USD)", "fuel_type": "Fuel Type"},
                     title="Relationship Between Mileage and Car Price")
    chart(fig, height=470)
    if len(df) > len(sample):
        st.caption(f"Scatter shows a random sample of {len(sample):,} cars for speed.")

    section("Model Year Analysis")
    y_stats = (
        df.groupby("model_year")
        .agg(Cars=("price", "size"), Avg_Price=("price", "mean"), Avg_Mileage=("milage", "mean"))
        .reset_index().sort_values("model_year")
    )
    c1, c2 = st.columns(2)
    with c1:
        fig = px.line(y_stats, x="model_year", y="Avg_Price", markers=True,
                      labels={"model_year": "Manufacturing Year", "Avg_Price": "Average Price (USD)"},
                      title="Average Car Price by Manufacturing Year", color_discrete_sequence=["#E50914"])
        fig.update_traces(line=dict(width=3), marker=dict(size=8))
        chart(fig, height=420, legend=False)
    with c2:
        fig = px.bar(y_stats, x="model_year", y="Cars", color="Cars", color_continuous_scale=NF_RED,
                     labels={"model_year": "Model Year"}, title="Vehicles by Model Year")
        fig.update_layout(coloraxis_showscale=False)
        chart(fig, height=420, legend=False)

    yt = y_stats.sort_values("model_year", ascending=False).rename(
        columns={"model_year": "Model Year", "Avg_Price": "Avg Price", "Avg_Mileage": "Avg Mileage"})
    yt["Model Year"] = yt["Model Year"].astype(int).astype(str)
    gradient_table(yt, {"Cars": "Blues", "Avg Price": "YlOrRd", "Avg Mileage": "BuPu"},
                   {"Cars": "{:,.0f}", "Avg Price": "${:,.0f}", "Avg Mileage": "{:,.0f}"}, max_height=420)

    # ------------------------------------------------------------------ per-car mileage
    section(
        "Mileage Calculation for Every Car",
        "Miles / Year = mileage ÷ car age (minimum 1 year) · Price / Mile = price ÷ mileage · "
        "a missing mileage is estimated as car age × the dataset's median miles per year.",
    )
    n_est = int((df["mileage_source"] == "Estimated").sum())
    kpi_row([
        ("Avg Miles / Year", f"{df['miles_per_year'].mean():,.0f}", "Across filtered cars"),
        ("Median Miles / Year", f"{df['miles_per_year'].median():,.0f}", "Typical annual usage"),
        ("Avg Price / Mile", f"${df['price_per_mile'].mean():,.2f}", "Listing price per mile driven"),
        ("Recorded Mileage", f"{len(df) - n_est:,}", f"{(len(df) - n_est) / len(df) * 100:.1f}% of cars"),
        ("Estimated Mileage", f"{n_est:,}", "Calculated from car age"),
    ])
    st.write("")

    by_brand_m = (
        df.groupby("brand")
        .agg(Cars=("price", "size"), Avg_Mileage=("milage", "mean"),
             Avg_Miles_Year=("miles_per_year", "mean"), Avg_Price_Mile=("price_per_mile", "mean"))
        .reset_index().sort_values("Avg_Miles_Year", ascending=False)
    )
    k = topn_slider("Brands to show in the chart", len(by_brand_m), 12, key="mileage_brand_n")
    c1, c2 = st.columns(2)
    with c1:
        cap = df["miles_per_year"].quantile(0.99)
        fig = px.histogram(df[df["miles_per_year"] <= cap], x="miles_per_year", nbins=45,
                           color_discrete_sequence=["#E50914"], labels={"miles_per_year": "Miles per Year"},
                           title="Distribution of Miles Driven per Year")
        fig.update_traces(marker_line_width=0.5, marker_line_color="#0A0A0D")
        chart(fig, height=400, legend=False)
    with c2:
        fig = px.bar(by_brand_m.head(k), x="brand", y="Avg_Miles_Year", color="Avg_Miles_Year",
                     color_continuous_scale=NF_FIRE, text_auto=".3s",
                     labels={"brand": "Brand", "Avg_Miles_Year": "Avg Miles / Year"},
                     title=f"Top {min(k, len(by_brand_m))} Brands by Miles Driven per Year")
        fig.update_layout(coloraxis_showscale=False)
        chart(fig, height=400, legend=False)

    section("Mileage by Brand")
    bm = by_brand_m.rename(columns={"brand": "Brand", "Avg_Mileage": "Avg Mileage",
                                    "Avg_Miles_Year": "Avg Miles / Year", "Avg_Price_Mile": "Avg Price / Mile"})
    gradient_table(bm, {"Cars": "Blues", "Avg Mileage": "BuPu", "Avg Miles / Year": "YlOrRd", "Avg Price / Mile": "YlGn"},
                   {"Cars": "{:,.0f}", "Avg Mileage": "{:,.0f}", "Avg Miles / Year": "{:,.0f}",
                    "Avg Price / Mile": "${:,.2f}"}, max_height=420)

    section("Mileage per Car", "Every car with its calculated mileage figures.")
    cc1, cc2, cc3 = st.columns([2, 2, 3])
    order_pick = cc1.radio("Show", ["Highest mileage", "Lowest mileage", "Most miles / year"], horizontal=False, key="mileage_pick")
    n_cars = cc2.slider("Cars to list", 10, 500, 50, step=10, key="mileage_rows")
    src_pick = cc3.multiselect("Mileage source", ["Recorded", "Estimated"], placeholder="Recorded + Estimated", key="mileage_src")
    pool = df[df["mileage_source"].isin(src_pick)] if src_pick else df
    sort_by, asc_ = {"Highest mileage": ("milage", False), "Lowest mileage": ("milage", True),
                     "Most miles / year": ("miles_per_year", False)}[order_pick]
    per_car = pool.sort_values(sort_by, ascending=asc_).head(n_cars)[
        ["brand", "model", "model_year", "car_age", "milage", "miles_per_year", "price", "price_per_mile", "mileage_source"]
    ].rename(columns=LABELS)
    gradient_table(
        per_car,
        {"Mileage": "BuPu", "Miles / Year": "YlOrRd", "Price": "YlGn", "Price / Mile": "Oranges", "Car Age (yrs)": "GnBu"},
        {"Model Year": "{:.0f}", "Car Age (yrs)": "{:.0f}", "Mileage": "{:,.0f}", "Miles / Year": "{:,.0f}",
         "Price": "${:,.0f}", "Price / Mile": "${:,.2f}"},
        max_height=520, max_rows=n_cars,
    )

# ============================================================================
# TAB 5 — CONDITION & COLOURS
# ============================================================================
with tabs[4]:
    section("Accident History", "One card per accident-history category.")
    category_cards(df, "accident", per_row=3)
    a_stats = group_stats(df, "accident")
    c1, c2 = st.columns(2)
    with c1:
        fig = px.pie(a_stats, names="Accident History", values="Cars", hole=0.55,
                     color_discrete_sequence=PALETTE, title="Accident History Distribution")
        fig.update_traces(marker=dict(line=dict(color="#0A0A0D", width=2)))
        chart(fig, height=400)
    with c2:
        fig = px.bar(a_stats, x="Accident History", y="Avg Price", color="Accident History", text_auto=".3s",
                     color_discrete_sequence=PALETTE, title="Average Price by Accident History")
        chart(fig, height=400, legend=False)
    gradient_table(a_stats, STAT_GRADIENTS, STAT_FORMATS, max_height=260)

    section("Clean Title", "One card per title status.")
    category_cards(df, "clean_title", per_row=3)
    gradient_table(group_stats(df, "clean_title"), STAT_GRADIENTS, STAT_FORMATS, max_height=240)

    section("Exterior & Interior Colours", "Each colour is its own row and bar; the bars use the colour itself where it can be recognised.")
    c1, c2 = st.columns(2)
    for holder, col, title in [(c1, "ext_col", "Exterior Colour"), (c2, "int_col", "Interior Colour")]:
        with holder:
            cs = group_stats(df, col)
            k = topn_slider(f"{title}s to show in chart", len(cs), 12, key=f"{col}_n")
            top = cs.head(k)
            fig = px.bar(top, x="Cars", y=title, orientation="h", text_auto=True,
                         color=title, color_discrete_map={n: colour_hex(n) for n in top[title]},
                         title=f"Cars by {title}")
            fig.update_traces(marker_line_color="rgba(255,255,255,.45)", marker_line_width=1)
            fig.update_layout(yaxis=dict(autorange="reversed"))
            chart(fig, height=max(340, 30 * len(top) + 120), legend=False)
            gradient_table(cs, STAT_GRADIENTS, STAT_FORMATS, max_height=380)

# ============================================================================
# TAB 6 — CORRELATION
# ============================================================================
with tabs[5]:
    section("Correlation Between Automobile Features")
    num_cols = ["price", "milage", "model_year", "engine_capacity", "horsepower"]
    corr = df[num_cols].corr()
    corr.index = [LABELS.get(c, c) for c in corr.index]
    corr.columns = [LABELS.get(c, c) for c in corr.columns]
    c1, c2 = st.columns([3, 2])
    with c1:
        fig = px.imshow(corr, text_auto=".2f", color_continuous_scale=NF_DIV, zmin=-1, zmax=1, aspect="auto",
                        title="Correlation Heatmap")
        chart(fig, height=480, legend=False)
    with c2:
        st.markdown("&nbsp;")
        ct = corr.reset_index().rename(columns={"index": "Feature"})
        gradient_table(ct, {c: "RdBu_r" for c in corr.columns}, {c: "{:.2f}" for c in corr.columns}, max_height=330)
        pc = corr["Price"].drop("Price").sort_values(key=abs, ascending=False)
        st.markdown(f"**Strongest link to price:** {pc.index[0]} ({pc.iloc[0]:+.2f})")

    c1, c2 = st.columns(2)
    sample = df.sample(min(len(df), 6000), random_state=3)
    with c1:
        fig = px.scatter(sample, x="horsepower", y="price", color="fuel_type", opacity=0.6,
                         color_discrete_sequence=PALETTE, title="Horsepower vs Price",
                         labels={"horsepower": "Horsepower", "price": "Price (USD)", "fuel_type": "Fuel Type"})
        chart(fig, height=420)
    with c2:
        fig = px.scatter(sample, x="engine_capacity", y="price", color="fuel_type", opacity=0.6,
                         color_discrete_sequence=PALETTE, title="Engine Capacity vs Price",
                         labels={"engine_capacity": "Engine Capacity (L)", "price": "Price (USD)", "fuel_type": "Fuel Type"})
        chart(fig, height=420)

# ============================================================================
# TAB 7 — SQL INSIGHTS (the 8 notebook queries, run on the filtered data)
# ============================================================================
with tabs[6]:
    section("SQL Insights", "The notebook's SQLite queries, executed live on the currently filtered data (table: automobiles).")

    @st.cache_resource(show_spinner=False)
    def _make_conn(frame_bytes_key: int, _frame: pd.DataFrame):
        conn = sqlite3.connect(":memory:", check_same_thread=False)
        _frame.to_sql("automobiles", conn, index=False, if_exists="replace")
        return conn

    sql_df = df.copy()
    for c in sql_df.columns:
        if sql_df[c].dtype == "object" or str(sql_df[c].dtype).startswith("string"):
            sql_df[c] = sql_df[c].astype(str)
    conn = _make_conn(int(pd.util.hash_pandas_object(sql_df[["price", "milage", "model_year"]], index=False).sum() % (2**31)) ^ len(sql_df), sql_df)

    queries = {
        "Query 1 — Total Automobiles": (
            "SELECT COUNT(*) AS total_automobiles FROM automobiles;", {}),
        "Query 2 — Average Price by Brand": (
            "SELECT brand, ROUND(AVG(price), 2) AS average_price, COUNT(*) AS total_cars "
            "FROM automobiles GROUP BY brand ORDER BY average_price DESC;",
            {"average_price": "YlOrRd", "total_cars": "Blues"}),
        "Query 3 — Top 10 Expensive Cars": (
            "SELECT brand, model, model_year, price, milage FROM automobiles ORDER BY price DESC LIMIT 10;",
            {"price": "YlOrRd", "milage": "BuPu"}),
        "Query 4 — Average Price by Fuel": (
            "SELECT fuel_type, ROUND(AVG(price), 2) AS average_price, COUNT(*) AS total_cars "
            "FROM automobiles GROUP BY fuel_type ORDER BY average_price DESC;",
            {"average_price": "YlOrRd", "total_cars": "Blues"}),
        "Query 5 — Transmission Analysis": (
            "SELECT transmission, COUNT(*) AS total_cars, ROUND(AVG(price), 2) AS average_price "
            "FROM automobiles GROUP BY transmission ORDER BY total_cars DESC;",
            {"average_price": "YlOrRd", "total_cars": "Blues"}),
        "Query 6 — Highest Mileage Cars": (
            "SELECT brand, model, milage, price, model_year FROM automobiles ORDER BY milage DESC LIMIT 10;",
            {"milage": "BuPu", "price": "YlOrRd"}),
        "Query 7 — Average Price by Year": (
            "SELECT model_year, ROUND(AVG(price), 2) AS average_price, COUNT(*) AS total_cars "
            "FROM automobiles GROUP BY model_year ORDER BY model_year DESC;",
            {"average_price": "YlOrRd", "total_cars": "Blues"}),
        "Query 8 — Accident Analysis": (
            "SELECT accident, COUNT(*) AS total_cars, ROUND(AVG(price), 2) AS average_price "
            "FROM automobiles GROUP BY accident ORDER BY total_cars DESC;",
            {"average_price": "YlOrRd", "total_cars": "Blues"}),
    }
    names = list(queries)
    for i in range(0, len(names), 2):
        cols = st.columns(2)
        for holder, name in zip(cols, names[i:i + 2]):
            sql, grads = queries[name]
            with holder:
                st.markdown(f"**{name}**")
                with st.expander("View SQL"):
                    st.code(sql, language="sql")
                res = pd.read_sql_query(sql, conn)
                if "model_year" in res.columns:
                    res["model_year"] = res["model_year"].astype(int).astype(str)
                gradient_table(res, grads, {c: ("{:,.2f}" if "price" in c and c != "price" else "{:,.0f}") for c in res.select_dtypes("number").columns},
                               max_height=340)

    section("Run Your Own Query", "Read-only — SELECT statements on the table `automobiles`.")
    cols_hint = ", ".join(sql_df.columns)
    st.caption(f"Columns: {cols_hint}")
    user_sql = st.text_area(
        "SQL", "SELECT brand, fuel_type, COUNT(*) AS cars, ROUND(AVG(price),0) AS avg_price\n"
                "FROM automobiles\nGROUP BY brand, fuel_type\nORDER BY cars DESC\nLIMIT 25;",
        height=140, label_visibility="collapsed")
    if st.button("▶ Run query"):
        if not re.match(r"^\s*(select|with)\b", user_sql, re.I) or ";" in user_sql.strip().rstrip(";"):
            st.error("Only a single SELECT statement is allowed.")
        else:
            try:
                out = pd.read_sql_query(user_sql, conn)
                gradient_table(out, {c: "YlGnBu" for c in out.select_dtypes("number").columns}, max_height=420)
                st.download_button("⬇ Download result", out.to_csv(index=False), "query_result.csv", "text/csv")
            except Exception as exc:  # noqa: BLE001
                st.error(f"Query failed: {exc}")

# ============================================================================
# TAB 8 — DATA EXPLORER
# ============================================================================
with tabs[7]:
    section("Data Explorer", "Search, choose columns, sort and download the filtered data.")
    c1, c2, c3 = st.columns([3, 2, 2])
    q = c1.text_input("🔎 Search brand, model, fuel type, colour…", "")
    sort_col = c2.selectbox("Sort by", ["price", "milage", "miles_per_year", "price_per_mile", "model_year", "horsepower", "engine_capacity"],
                            format_func=lambda c: LABELS.get(c, c))
    asc = c3.radio("Order", ["Descending", "Ascending"], horizontal=True) == "Ascending"

    default_cols = ["brand", "model", "model_year", "price", "milage", "miles_per_year", "price_per_mile",
                    "mileage_source", "fuel_type", "transmission",
                    "engine_capacity", "horsepower", "accident", "clean_title", "ext_col", "int_col",
                    "mileage_category", "price_range"]
    show_cols = st.multiselect("Columns", [c for c in df.columns if not c.endswith("_original")],
                               default=[c for c in default_cols if c in df.columns],
                               format_func=lambda c: LABELS.get(c, c))
    view = df
    if q.strip():
        mask = np.zeros(len(view), dtype=bool)
        for c in ["brand", "model", "fuel_type", "transmission", "ext_col", "int_col", "accident"]:
            mask |= view[c].astype(str).str.contains(q.strip(), case=False, regex=False).values
        view = view[mask]
    view = view.sort_values(sort_col, ascending=asc)
    st.markdown(f"**{len(view):,}** matching vehicles")
    n_rows = st.slider("Rows to display", 50, min(2000, max(100, len(view))), min(300, max(50, len(view))), step=50) if len(view) > 100 else len(view)
    table = view[show_cols].head(n_rows).rename(columns=LABELS)
    grads = {"Price": "YlOrRd", "Mileage": "BuPu", "Miles / Year": "Oranges", "Price / Mile": "YlGn", "Model Year": "GnBu",
             "Horsepower": "YlGn", "Engine Capacity (L)": "PuRd"}
    fmts = {"Price": "${:,.0f}", "Mileage": "{:,.0f}", "Miles / Year": "{:,.0f}", "Price / Mile": "${:,.2f}", "Model Year": "{:.0f}",
            "Horsepower": "{:,.0f}", "Engine Capacity (L)": "{:.1f}"}
    gradient_table(table, grads, fmts, max_height=620, max_rows=n_rows)
    st.download_button("⬇ Download filtered data (CSV)", view[show_cols].to_csv(index=False),
                       "automobile_filtered.csv", "text/csv")

# ============================================================================
# TAB 9 — DATA QUALITY
# ============================================================================
with tabs[8]:
    section("Data Quality Report")
    kpi_row([
        ("Raw Rows", f"{load_log.get('raw_rows', len(base_df)):,}", "Before cleaning"),
        ("Rows Without Price Dropped", f"{load_log.get('rows_no_price_dropped', 0):,}", "Target price missing"),
        ("Duplicates Removed", f"{load_log.get('duplicates_removed', 0):,}", "Exact duplicate records"),
        ("Final Rows", f"{load_log.get('final_rows', len(base_df)):,}", "Cleaned dataset"),
        ("Missing Values Left", f"{int(base_df[[c for c in base_df.columns if not c.endswith('_original')]].isnull().sum().sum()):,}", "After cleaning"),
    ])

    st.info(
        "ℹ️ **Horsepower fix:** the notebook's regex `(\\d+)\\s*HP` read engine text like `300.0HP` as `0` "
        "for every car. This dashboard uses `(\\d+(?:\\.\\d+)?)\\s*HP`, so horsepower (and its correlation "
        "with price) now reflects the real values."
    )

    c1, c2 = st.columns(2)
    with c1:
        section("Missing Values — Before Cleaning")
        if "missing_before" in load_log:
            mb = load_log["missing_before"].reset_index().rename(columns={"index": "Column"})
            fig = px.bar(mb, x="Column", y="Missing Values", color="Missing Values",
                         color_continuous_scale=NF_RED, title="Missing Values Before Data Cleaning")
            fig.update_layout(coloraxis_showscale=False)
            fig.update_xaxes(tickangle=-40)
            chart(fig, height=380, legend=False)
            gradient_table(mb, {"Missing Values": "Reds", "Missing Percentage": "OrRd"},
                           {"Missing Values": "{:,.0f}", "Missing Percentage": "{:.2f}%"}, max_height=360)
        else:
            st.info("An already-cleaned file was loaded, so the 'before cleaning' report isn't available. "
                    "Upload the raw used_cars.csv to see it.")
    with c2:
        section("Missing Values — After Cleaning")
        data_cols = [c for c in base_df.columns if not c.endswith("_original")]
        ma = pd.DataFrame({"Column": data_cols,
                           "Missing Values": base_df[data_cols].isnull().sum().values,
                           "Missing Percentage": base_df[data_cols].isnull().mean().values * 100})
        gradient_table(ma, {"Missing Values": "Greens", "Missing Percentage": "BuGn"},
                       {"Missing Values": "{:,.0f}", "Missing Percentage": "{:.2f}%"}, max_height=560)

    if "outliers" in load_log:
        section("IQR Outlier Detection", "Q1 − 1.5·IQR to Q3 + 1.5·IQR; values outside are capped when 'Use IQR-capped values' is on.")
        ol = load_log["outliers"]
        gradient_table(ol, {"Outliers Capped": "Reds", "IQR": "Purples", "Upper Limit": "Oranges", "Lower Limit": "Blues"},
                       {c: "{:,.2f}" for c in ["Q1", "Q3", "IQR", "Lower Limit", "Upper Limit"]} | {"Outliers Capped": "{:,.0f}"},
                       max_height=220)
        c1, c2, c3 = st.columns(3)
        for holder, col, colour in zip([c1, c2, c3], IQR_COLUMNS, ["#E50914", "#F5A623", "#FF6B6B"]):
            with holder:
                orig = base_df[col + "_original"] if col + "_original" in base_df else base_df[col]
                fig = go.Figure()
                fig.add_trace(go.Box(y=orig, name="Original", marker_color=colour, boxmean=True))
                fig.add_trace(go.Box(y=base_df[col], name="Capped", marker_color="#94A3B8", boxmean=True))
                fig.update_layout(title=f"{LABELS[col]} Outliers")
                chart(fig, height=380, legend=False)

    section("Mileage Check")
    m_found = load_log.get("mileage_found", int(base_df["milage"].notna().sum()))
    m_empty = load_log.get("mileage_empty", int(base_df["milage"].isna().sum()))
    kpi_row([
        ("Mileage Found in File", f"{m_found:,}", "Parsed to numbers"),
        ("Mileage Empty in File", f"{m_empty:,}", "Estimated from car age"),
        ("Estimated in View", f"{int((df['mileage_source'] == 'Estimated').sum()):,}", "After current filters"),
    ])
    if m_found == 0:
        st.warning("No mileage values were found in this file, so every car's mileage is estimated "
                   "(car age × typical annual miles). Check that your file has a mileage / milage column.")
    st.write("")

    section("Data Types")
    dt = pd.DataFrame({"Column": base_df.columns, "Type": base_df.dtypes.astype(str).values,
                       "Unique Values": [base_df[c].nunique() for c in base_df.columns]})
    gradient_table(dt, {"Unique Values": "YlGnBu"}, {"Unique Values": "{:,.0f}"}, max_height=360)

st.markdown(
    f'<div style="text-align:center;color:#7c7c88;font-size:.8rem;margin-top:30px">'
    f"Automobile Sales &amp; Price Analysis · built with Streamlit &amp; Plotly</div>",
    unsafe_allow_html=True,
)
