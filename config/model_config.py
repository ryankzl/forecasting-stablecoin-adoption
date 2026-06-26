# config/model_config.py

ELASTIC_NET_CONFIG = {
    "l1_ratios": [0.1, 0.5, 0.7, 0.9, 0.95, 0.99],
    "cv_splits": 5,
    "max_iter": 10000,
    "test_size": 52,
    "random_state": 42,
    "target_col": "total_mcap_logret",
    "exclude_cols": [],
    "artifacts_path": "artifacts"
}

ARIMAX_CONFIG = {
    "order": (1, 0, 0),
    "p_value_threshold": 0.10,
    "max_iter": 100000,
    "test_size": 52,
    "target_col": "total_mcap_logret",
    "target_lags_in_exog": [],
    "artifacts_path": "artifacts"
}