import pytest
import pandas as pd
import numpy as np
import os

from src.models.arimax import ARIMAXForecaster


@pytest.fixture
def mock_config(tmp_path):
    return {
        "order": (1, 0, 1),
        "test_size": 20,
        "max_iter": 50,
        "p_value_threshold": 0.05,
        "artifacts_path": str(tmp_path),
    }


@pytest.fixture
def sample_data():
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2020-01-01", periods=n, freq="W")
    feature_df = pd.DataFrame({
        "spx_logret_lag1": np.random.randn(n) * 0.02,
        "btc_logret_lag1": np.random.randn(n) * 0.05,
        "vix_lag1": np.random.randn(n) * 5 + 20,
        "total_mcap_lag1": np.random.randn(n),  # should be excluded
    }, index=dates)
    target = 0.4 * feature_df["spx_logret_lag1"] + 0.1 * np.random.randn(n)
    target.name = "total_mcap_logret"
    return feature_df, target


def test_prepare_data_excludes_target_lags(mock_config, sample_data):
    feature_df, target = sample_data
    forecaster = ARIMAXForecaster(config=mock_config)
    forecaster.prepare_data(feature_df, target)

    assert "total_mcap_lag1" not in forecaster.exog_features
    assert "spx_logret_lag1" in forecaster.exog_features


def test_prepare_data_splits_correctly(mock_config, sample_data):
    feature_df, target = sample_data
    forecaster = ARIMAXForecaster(config=mock_config)
    forecaster.prepare_data(feature_df, target)

    assert len(forecaster.exog_train) == 80
    assert len(forecaster.exog_test) == 20
    assert len(forecaster.y_train) == 80
    assert len(forecaster.y_test) == 20


def test_prepare_data_adds_enet_features(mock_config, sample_data):
    feature_df, target = sample_data
    feature_df["extra_feature"] = np.random.randn(len(feature_df))
    forecaster = ARIMAXForecaster(config=mock_config)
    forecaster.prepare_data(
        feature_df, target, enet_features=["extra_feature"]
    )

    assert "extra_feature" in forecaster.exog_features


def test_fit_populates_results(mock_config, sample_data):
    feature_df, target = sample_data
    forecaster = ARIMAXForecaster(config=mock_config)
    forecaster.prepare_data(feature_df, target).fit()

    assert forecaster.results is not None
    assert hasattr(forecaster.results, "pvalues")
    assert hasattr(forecaster.results, "aic")


def test_trim_features_splits_sig_insig(mock_config, sample_data):
    feature_df, target = sample_data
    forecaster = ARIMAXForecaster(config=mock_config)
    forecaster.prepare_data(feature_df, target).fit().trim_features()

    assert forecaster.significant_features is not None
    assert forecaster.insignificant_features is not None
    # every exog feature classified one way or the other
    total = len(forecaster.significant_features) + len(forecaster.insignificant_features)
    assert total == len(forecaster.exog_features)


def test_trim_features_fits_trimmed_model(mock_config, sample_data):
    feature_df, target = sample_data
    forecaster = ARIMAXForecaster(config=mock_config)
    forecaster.prepare_data(feature_df, target).fit().trim_features()

    assert forecaster.results_trimmed is not None


def test_fit_full_uses_all_data(mock_config, sample_data):
    feature_df, target = sample_data
    forecaster = ARIMAXForecaster(config=mock_config)
    forecaster.prepare_data(feature_df, target).fit().fit_full()

    assert forecaster.results_full is not None
    # full model uses 100 obs, trained model used 80
    assert forecaster.results_full.nobs == 100


def test_get_results_returns_expected_keys(mock_config, sample_data):
    feature_df, target = sample_data
    forecaster = ARIMAXForecaster(config=mock_config)
    forecaster.prepare_data(feature_df, target).fit()
    results = forecaster.get_results()

    expected = {
        "order", "aic", "bic", "significant_features",
        "insignificant_features", "coefficients", "pvalues",
        "y_train_mean", "y_test_mean"
    }
    assert set(results.keys()) == expected


def test_save_artifacts_creates_files(mock_config, sample_data):
    feature_df, target = sample_data
    forecaster = ARIMAXForecaster(config=mock_config)
    forecaster.prepare_data(feature_df, target).fit().save_artifacts()

    path = mock_config["artifacts_path"]
    assert os.path.exists(f"{path}/arimax_model.pkl")
    assert os.path.exists(f"{path}/arimax_coefs.csv")
    assert os.path.exists(f"{path}/arimax_results.json")