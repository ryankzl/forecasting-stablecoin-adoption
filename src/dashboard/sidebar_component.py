import streamlit as st


def render_sidebar(baselines: dict) -> dict:
    """Render sidebar controls and return user inputs."""

    st.sidebar.header("Scenario Controls")
    
    if st.sidebar.button("Reset All", key="reset_all"):
        # clear step function and regime blocks
        st.session_state.steps_list = []
        st.session_state.regime_blocks = []
        # clear slider keys so they revert to baseline defaults
        slider_keys = ["horizon", "vix", "fed_rate", "apy", "yield_spread",
                    "btc_logret", "dxy_logret", "spx_logret",
                    "fed_rate_diff", "apy_diff", "regime_scalar"]
        for k in slider_keys:
            if k in st.session_state:
                del st.session_state[k]
        st.rerun()

    # ── Baseline selector ──
    baseline_name = st.sidebar.selectbox("Baseline Scenario", list(baselines.keys()))
    baseline = baselines[baseline_name]

    # ── Forecast horizon ──
    horizon = st.sidebar.slider("Forecast Horizon (weeks)", min_value=4, max_value=260, value=52, key="horizon",
                                help="Beyond 52 weeks, projections are conditional on assumed macro conditions.")

    # ── Macro Variables: Levels ──
    st.sidebar.subheader("Macro Variables (Levels)")

    vix = st.sidebar.slider("VIX", min_value=10.0, max_value=80.0,
                            value=float(baseline["vix_lag1"]), step=0.5, key="vix")

    yield_spread = st.sidebar.slider("Yield Spread (%)", min_value=-5.0, max_value=10.0,
                                     value=float(baseline["yield_spread_lag1"]), step=0.25, key="yield_spread")

    # ── Macro Variables: Weekly Log Returns ──
    st.sidebar.subheader("Weekly Log Returns")

    btc_logret = st.sidebar.slider("BTC Weekly Log Return", min_value=-0.20, max_value=0.20,
                                    value=float(baseline["btc_price_logret_lag1"]), step=0.005,
                                    format="%.3f", key="btc_logret")

    dxy_logret = st.sidebar.slider("DXY Weekly Log Return", min_value=-0.05, max_value=0.05,
                                    value=float(baseline["dxy_logret_lag1"]), step=0.001,
                                    format="%.4f", key="dxy_logret")

    spx_logret = st.sidebar.slider("S&P 500 Weekly Log Return", min_value=-0.10, max_value=0.10,
                                    value=float(baseline["spx_logret_lag1"]), step=0.005,
                                    format="%.3f", key="spx_logret")

    # ── Changes ──
    st.sidebar.subheader("Rate Changes (Week-over-Week)")

    fed_rate_diff = st.sidebar.slider("Fed Rate Change", min_value=-0.50, max_value=0.50,
                                         value=float(baseline["fed_rate_diff_lag1"]), step=0.01,
                                         format="%.3f", key="fed_rate_diff")

    apy_diff = st.sidebar.slider("APY Change", min_value=-1.0, max_value=1.0,
                                    value=float(baseline["apy_diff_lag1"]), step=0.01,
                                    format="%.3f", key="apy_diff")

    # ── Regime Adjustment ──
    st.sidebar.subheader("Regime Adjustment")
    regime_scalar = st.sidebar.slider("Regime Scalar", min_value=0.5, max_value=2.0,
                                       value=1.0, step=0.1, key="regime_scalar",
                                       help="1.0 = model as-is. >1 = stronger growth. <1 = weaker growth.")

    # ── Build feature_tune dict (matches engine's expected keys) ──
    feature_tune = {
        "vix_lag1": vix,
        "yield_spread_lag1": yield_spread,
        "btc_price_logret_lag1": btc_logret,
        "dxy_logret_lag1": dxy_logret,
        "spx_logret_lag1": spx_logret,
        "fed_rate_diff_lag1": fed_rate_diff,
        "apy_diff_lag1": apy_diff,
    }

    return {
        "horizon": horizon,
        "feature_tune": feature_tune,
        "regime_scalar": regime_scalar,
        "baseline_name": baseline_name,
        "baseline_values": baseline,
    }
