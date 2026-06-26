import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
import sys


# ── Friendly labels for feature names ──
FEATURE_LABELS = {
    "vix_lag1": "VIX",
    # "fed_rate_lag1": "Fed Funds Rate",
    # "apy_lag1": "Stablecoin APY",
    "yield_spread_lag1": "Yield Spread",
    "btc_price_logret_lag1": "BTC Log Return",
    "dxy_logret_lag1": "DXY Log Return",
    "spx_logret_lag1": "S&P 500 Log Return",
    "fed_rate_diff_lag1": "Fed Rate Change",
    "apy_diff_lag1": "APY Change",
}


def render_step_controls(feature_tune: dict, horizon: int) -> dict:
    """Render step function controls. Returns steps dict for the engine."""
    steps = {}

    with st.expander("Step Function — Future Variable Changes", expanded=False):
        st.caption("Set a future week where a variable shifts to a new value.")

        col_feat, col_val, col_week, col_add = st.columns([3, 2, 2, 1])
        with col_feat:
            step_feature = st.selectbox(
                "Variable", list(FEATURE_LABELS.keys()),
                format_func=lambda x: FEATURE_LABELS[x],
                key="step_feature"
            )
        with col_val:
            step_value = st.number_input(
                "New Value", value=float(feature_tune.get(step_feature, 0.0)),
                format="%.4f", key="step_value"
            )
        with col_week:
            step_week = st.number_input(
                "At Week", min_value=1, max_value=horizon, value=horizon // 2, key="step_week"
            )
        with col_add:
            st.write("")  # spacing
            add_step = st.button("Add Step", key="add_step")

        # store steps in session state
        if "steps_list" not in st.session_state:
            st.session_state.steps_list = []

        if add_step:
            st.session_state.steps_list.append({
                "feature": step_feature,
                "value": step_value,
                "at_week": step_week,
            })

        # display active steps
        if st.session_state.steps_list:
            st.markdown("**Active Steps:**")
            for i, s in enumerate(st.session_state.steps_list):
                label = FEATURE_LABELS.get(s["feature"], s["feature"])
                col_text, col_remove = st.columns([5, 1])
                col_text.write(f"{label} → {s['value']:.4f} at week {s['at_week']}")
                if col_remove.button("Remove", key=f"remove_step_{i}"):
                    st.session_state.steps_list.pop(i)
                    st.rerun()

            if st.button("Clear All Steps", key="clear_steps"):
                st.session_state.steps_list = []
                st.rerun()

            # build steps dict for engine
            for s in st.session_state.steps_list:
                steps[s["feature"]] = {"value": s["value"], "at_week": s["at_week"]}

    return steps if steps else None


def render_events_controls() -> list:
    """Render event controls. Returns list of events for the chart."""

    with st.expander("Critical Events", expanded=False):
        st.caption("Display key events on the forecast chart.")

        # initialize with defaults on first load
        if "critical_events" not in st.session_state:
            sys.path.append(str(Path(__file__).resolve().parents[2]))
            from config.events_config import DEFAULT_EVENTS
            st.session_state.critical_events = DEFAULT_EVENTS.copy()

        col_date, col_name, col_add = st.columns([2, 2, 1])
        with col_date:
            event_date = st.date_input("Event Date", key="event_date")
        with col_name:
            event_name = st.text_input("Event Name", key="event_name")
        with col_add:
            st.write("")
            add_event = st.button("Add Event", key="add_event")

        if add_event and event_name:
            st.session_state.critical_events.append({
                "date": str(event_date),
                "label": event_name,
            })

        if st.session_state.critical_events:
            st.markdown("**Active Events:**")
            for i, e in enumerate(st.session_state.critical_events):
                col_text, col_remove = st.columns([5, 1])
                col_text.write(f"{e['date']} — {e['label']}")
                if col_remove.button("Remove", key=f"remove_event_{i}"):
                    st.session_state.critical_events.pop(i)
                    st.rerun()

            if st.button("Clear All Events", key="clear_events"):
                st.session_state.critical_events = []
                st.rerun()

    show_events = st.checkbox("Show Events on Chart", value=True, key="show_events")

    if show_events:
        return st.session_state.get("critical_events", []) or None
    return None


def render_regime_controls(horizon: int) -> list:
    """Render regime block controls. Returns list of regime blocks for the engine."""

    with st.expander("Regime Scalar Blocks", expanded=False):
        st.caption("Define periods with different growth multipliers.")

        col_from, col_to, col_scalar, col_add = st.columns([2, 2, 2, 1])
        with col_from:
            from_week = st.number_input("From Week", min_value=0, max_value=horizon - 1, value=0, key="regime_from")
        with col_to:
            to_week = st.number_input("To Week", min_value=0, max_value=horizon - 1, value=horizon - 1, key="regime_to")
        with col_scalar:
            block_scalar = st.number_input("Scalar", min_value=0.1, max_value=3.0, value=1.0, step=0.1, key="regime_block_scalar")
        with col_add:
            st.write("")
            add_block = st.button("Add Block", key="add_regime")

        if "regime_blocks" not in st.session_state:
            st.session_state.regime_blocks = []

        if add_block:
            st.session_state.regime_blocks.append({
                "from_week": from_week,
                "to_week": to_week,
                "scalar": block_scalar,
            })

        if st.session_state.regime_blocks:
            st.markdown("**Active Regime Blocks:**")
            for i, b in enumerate(st.session_state.regime_blocks):
                col_text, col_remove = st.columns([5, 1])
                col_text.write(f"Weeks {b['from_week']}–{b['to_week']}: ×{b['scalar']:.1f}")
                if col_remove.button("Remove", key=f"remove_regime_{i}"):
                    st.session_state.regime_blocks.pop(i)
                    st.rerun()

            if st.button("Clear All Blocks", key="clear_regime"):
                st.session_state.regime_blocks = []
                st.rerun()

    return st.session_state.get("regime_blocks", []) or None


def detect_changes(feature_tune: dict, baseline_values: pd.Series) -> dict:
    """Compare user slider values to baseline, return differences."""
    changes = {}
    for feature, user_val in feature_tune.items():
        baseline_val = baseline_values.get(feature, None)
        if baseline_val is not None and abs(user_val - baseline_val) > 1e-6:
            changes[feature] = {
                "baseline": baseline_val,
                "user": user_val,
                "diff": user_val - baseline_val,
            }
    return changes


def render_change_legend(changes: dict, steps, regime_blocks):
    """Show what the user changed from baseline."""

    with st.expander("Scenario Changes from Baseline", expanded=True):
        if not changes and not steps and not regime_blocks:
            st.info("No changes from baseline — forecasts are identical.")
            return

        if changes:
            st.markdown("**Slider Adjustments:**")
            for feature, vals in changes.items():
                label = FEATURE_LABELS.get(feature, feature)
                direction = "▲" if vals["diff"] > 0 else "▼"
                st.write(f"{label}: {vals['baseline']:.4f} → {vals['user']:.4f} ({direction}{abs(vals['diff']):.4f})")

        if steps:
            st.markdown("**Step Functions:**")
            for feature, config in steps.items():
                label = FEATURE_LABELS.get(feature, feature)
                st.write(f"{label} → {config['value']:.4f} at week {config['at_week']}")

        if regime_blocks:
            st.markdown("**Regime Blocks:**")
            for b in regime_blocks:
                st.write(f"Weeks {b['from_week']}–{b['to_week']}: ×{b['scalar']:.1f}")


def build_chart(historical_mcap, base_forecast, adjusted_forecast, last_date, horizon, events=None):
    """Build plotly chart with historical, base forecast, and adjusted forecast."""

    forecast_index = pd.date_range(
        start=last_date + pd.Timedelta(weeks=1),
        periods=horizon,
        freq="W"
    )

    fig = go.Figure()

    # Historical
    fig.add_trace(go.Scatter(
        x=historical_mcap.index,
        y=historical_mcap / 1e9,
        name="Historical",
        line=dict(color="#86b140", width=2),
        hovertemplate="$%{y:.1f}B<extra>Historical</extra>"
    ))

    # Base forecast
    fig.add_trace(go.Scatter(
        x=forecast_index,
        y=base_forecast.values / 1e9,
        name="Base Forecast",
        line=dict(color="#3b82f6", width=2),
        hovertemplate="$%{y:.1f}B<extra>Base Forecast</extra>"
    ))

    # Adjusted forecast (only if different)
    if adjusted_forecast is not None:
        fig.add_trace(go.Scatter(
            x=forecast_index,
            y=adjusted_forecast.values / 1e9,
            name="Adjusted Forecast",
            line=dict(color="#f5420b", width=2.5),
            hovertemplate="$%{y:.1f}B<extra>Adjusted</extra>"
        ))

    # creates events
    if events:
        for i, event in enumerate(events):
            event_date = str(event["date"])
            fig.add_shape(
                type="line",
                x0=event_date, x1=event_date,
                y0=0, y1=1,
                yref="paper",
                line=dict(color="#94a3b8", width=1, dash="dot"),
            )
            fig.add_annotation(
                x=event_date,
                y=1.05 + (i % 2) * 0.05,
                yref="paper",
                text=event["label"],
                showarrow=False,
                font=dict(size=10, color="#64748b"),
            )
        
    fig.update_layout(
        yaxis_title="Market Cap ($B)",
        xaxis_title="",
        template="plotly_white",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        margin=dict(l=40, r=20, t=40, b=40),
        height=480,
        font=dict(family="DM Sans, sans-serif", size=13),
        plot_bgcolor="rgba(0,0,0,0)",
    )

    fig.update_yaxes(gridcolor="rgba(140, 140, 140, 0.3)", zeroline=False)
    fig.update_xaxes(gridcolor="rgba(140, 140, 140, 0.3)", zeroline=False)

    return fig


def render_main(inputs: dict, engine, last_observed_mcap: float, historical_mcap: pd.Series):
    """Render main area: controls, metrics, chart, change legend."""

    st.title("Stablecoin Market Cap Forecast")
    st.caption(f"Baseline: {inputs['baseline_name']}")

    horizon = inputs["horizon"]
    feature_tune = inputs["feature_tune"]
    regime_scalar = inputs["regime_scalar"]
    baseline_values = inputs["baseline_values"]

    # ── Step function & regime controls ──
    steps = render_step_controls(feature_tune, horizon)
    regime_blocks = render_regime_controls(horizon)
    critical_events = render_events_controls()

    # ── Run forecasts ──
    # Base forecast: pure baseline, no adjustments
    base_forecast = engine.run_scenario(horizon=horizon)

    # Adjusted forecast: user's slider values + steps + regime
    changes = detect_changes(feature_tune, baseline_values)
    has_adjustments = bool(changes) or steps is not None or regime_blocks is not None or regime_scalar != 1.0

    adjusted_forecast = None
    if has_adjustments:
        adjusted_forecast = engine.run_scenario(
            horizon=horizon,
            feature_tune=feature_tune,
            steps=steps,
            regime_blocks=regime_blocks,
            regime_scalar=regime_scalar,
        )

    # ── Key Metrics ──
    display_forecast = adjusted_forecast if adjusted_forecast is not None else base_forecast
    forecast_end = display_forecast.iloc[-1]
    pct_change = (forecast_end - last_observed_mcap) / last_observed_mcap * 100

    col1, col2, col3 = st.columns(3)
    col1.metric("Current Market Cap", f"${last_observed_mcap / 1e9:.1f}B")
    col2.metric(f"Forecast ({horizon}w)", f"${forecast_end / 1e9:.1f}B")
    col3.metric("Change", f"{pct_change:+.1f}%")

    # ── Chart ──
    last_date = historical_mcap.index[-1]
    fig = build_chart(historical_mcap, base_forecast, adjusted_forecast, last_date, horizon, critical_events)
    st.plotly_chart(fig, use_container_width=True)

    # ── Change legend ──
    render_change_legend(changes, steps, regime_blocks)
