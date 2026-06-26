import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import pandas as pd
import joblib
from sidebar_component import render_sidebar
from main_component import render_main
from scenarios.scenario_engine import ScenarioEngine

# ── Page config ──
st.set_page_config(
    page_title="Stablecoin Scenario Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom styling ──
# st.markdown("""
# <style>
#     /* Clean, professional theme */
#     .stApp {
#         background-color: #fafbfc;
#     }
#     section[data-testid="stSidebar"] {
#         background-color: #f0f2f5;
#     }
#     .stMetric {
#         background-color: #ffffff;
#         padding: 12px 16px;
#         border-radius: 8px;
#         border: 1px solid #e2e6ea;
#     }
#     h1 {
#         color: #1a1f36;
#         font-weight: 600;
#     }
#     h2, h3 {
#         color: #2d3748;
#     }
# </style>
# """, unsafe_allow_html=True)

# ── Load artifacts (cached — runs once) ──
@st.cache_resource
def load_engine():
    baselines = joblib.load("artifacts/baselines.joblib")
    last_observed_mcap = joblib.load("artifacts/last_observed_mcap.joblib")

    feature_averages = baselines["Full Sample"]
    arimax_features = feature_averages.index.tolist()

    engine = ScenarioEngine(
        model_path="artifacts/arimax_model.pkl",
        feature_averages=feature_averages,
        arimax_features=arimax_features,
        last_observed_mcap=last_observed_mcap,
    )
    return engine, last_observed_mcap, baselines

@st.cache_data
def load_historical_mcap():
    df = pd.read_csv("data/clean/master_dataset.csv", index_col="date", parse_dates=True)
    return df["total_mcap"]

engine, last_observed_mcap, baselines = load_engine()
historical_mcap = load_historical_mcap()

# ── Assemble ──
inputs = render_sidebar(baselines)
render_main(inputs, engine, last_observed_mcap, historical_mcap)
