import pytest
import pandas as pd
import numpy as np
from unittest.mock import MagicMock, patch
from src.scenarios.scenario_engine import ScenarioEngine


@pytest.fixture
def engine():
    feature_averages = pd.Series({
        "spx_logret": 0.002,
        "btc_logret": 0.015,
        "fed_funds": 0.043,
        "vix": 18.0,
    })
    arimax_features = ["spx_logret", "btc_logret", "fed_funds", "vix"]
    
    with patch("joblib.load") as mock_load:
        mock_model = MagicMock()
        mock_load.return_value = mock_model
        eng = ScenarioEngine(
            model_path="fake.pkl",
            feature_averages=feature_averages,
            arimax_features=arimax_features,
            last_observed_mcap=180e9,
        )
        # make get_forecast return a known series
        mock_forecast = MagicMock()
        mock_forecast.predicted_mean = pd.Series([0.01, 0.02, 0.03])
        eng.model.get_forecast.return_value = mock_forecast
    return eng


def test_build_exog_no_tuning(engine):
    exog = engine.build_exog_matrix(horizon=5, feature_tune=None, steps=None)
    assert exog.shape == (5, 4)
    assert (exog["spx_logret"] == 0.002).all()
    assert (exog["btc_logret"] == 0.015).all()


def test_build_exog_with_feature_tune(engine):
    exog = engine.build_exog_matrix(
        horizon=5,
        feature_tune={"fed_funds": 0.055},
        steps=None,
    )
    assert (exog["fed_funds"] == 0.055).all()
    assert (exog["spx_logret"] == 0.002).all()  # unchanged


def test_build_exog_with_steps(engine):
    exog = engine.build_exog_matrix(
        horizon=6,
        feature_tune=None,
        steps={"btc_logret": {"at_week": 3, "value": 0.05}},
    )
    # weeks 0-2 at base, weeks 3+ at new value
    assert (exog.loc[:2, "btc_logret"] == 0.015).all()
    assert (exog.loc[3:, "btc_logret"] == 0.05).all()


def test_build_exog_ignores_none_values(engine):
    exog = engine.build_exog_matrix(
        horizon=3,
        feature_tune={"vix": None},
        steps=None,
    )
    assert (exog["vix"] == 18.0).all()  # unchanged


def test_reconstruct_levels_math(engine):
    log_returns = pd.Series([0.01, 0.01, 0.01])
    levels = engine.reconstruct_levels(log_returns)
    # cumsum: [0.01, 0.02, 0.03]; exp * 180e9
    expected = 180e9 * np.exp([0.01, 0.02, 0.03])
    np.testing.assert_allclose(levels.values, expected)


def test_apply_regime_scalars_single_block(engine):
    forecast = pd.Series([0.01, 0.01, 0.01, 0.01, 0.01])
    result = engine.apply_regime_scalars(
        forecast,
        regime_blocks=[{"from_week": 1, "to_week": 3, "scalar": 2.0}],
        horizon=5,
    )
    expected = pd.Series([0.01, 0.02, 0.02, 0.02, 0.01])
    np.testing.assert_allclose(result.values, expected.values)


def test_apply_regime_scalars_none_returns_unchanged(engine):
    forecast = pd.Series([0.01, 0.02, 0.03])
    result = engine.apply_regime_scalars(forecast, None, horizon=3)
    pd.testing.assert_series_equal(result, forecast)


def test_run_scenario_base_case(engine):
    result = engine.run_scenario(horizon=3)
    assert isinstance(result, pd.Series)
    assert len(result) == 3
    assert result.iloc[0] > 180e9  # positive return → higher mcap


def test_run_scenario_with_regime_scalar(engine):
    base = engine.run_scenario(horizon=3, regime_scalar=1.0)
    scaled = engine.run_scenario(horizon=3, regime_scalar=2.0)
    # scaled returns should produce higher levels
    assert (scaled > base).all()