"""
Stablecoin Forecasting Pipeline — Airflow DAG

Full dependency chain:
  fetch_data → load_data → engineer_features → train_models

Schedule: weekly on Saturdays (after Friday market close).
All tasks use PythonOperator and assume the project root is on PYTHONPATH.
"""

from __future__ import annotations

import os
import sys
from datetime import datetime, timedelta

from airflow import DAG
from airflow.providers.standard.operators.python import PythonOperator

# Ensure project root is importable and is the working directory
PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT",
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.chdir(PROJECT_ROOT)

# ── Default args ──────────────────────────────────────────────────────────────
default_args = {
    "owner": "stablecoin-team",
    "depends_on_past": False,
    "email_on_failure": False,
    "retries": 1,
    "retry_delay": timedelta(minutes=5),
}

# ── Task callables ────────────────────────────────────────────────────────────

def task_fetch_defillama(**_):
    from src.ingestion.defillama_fetcher import fetch_stablecoin_mcap, fetch_tvl_apy
    fetch_stablecoin_mcap()
    fetch_tvl_apy()


def task_fetch_yfinance(**_):
    from src.ingestion.yfinance_fetcher import fetch_all as yf_fetch
    yf_fetch()


def task_fetch_fred(**_):
    from src.ingestion.fred_fetcher import fetch_all as fred_fetch
    fred_fetch()


def task_load_data(**_):
    from src.ingestion.loader import Loader
    Loader().orchestrate()


def task_engineer_features(**_):
    from src.features.engineer import build_features
    build_features()


def task_train_models(**_):
    import pandas as pd
    import joblib
    from src.models.elastic_net import ElasticNetSelector
    from src.models.arimax import ARIMAXForecaster
    from src.models.generate_baselines import generate_baselines

    enet_df = pd.read_csv("data/processed/enet_feature_dataset.csv",
                          index_col="date", parse_dates=True)
    target_df = pd.read_csv("data/processed/target_dataset.csv",
                            index_col="date", parse_dates=True)
    target_series = target_df.squeeze()

    # ElasticNet feature selection
    enet = ElasticNetSelector()
    enet.prepare_data(enet_df, target_series).fit()
    enet.save_artifacts()
    selected = list(enet.get_results()["selected_features"].keys())

    # ARIMAX training
    arimax_df = pd.read_csv("data/processed/arimax_feature_dataset.csv",
                            index_col="date", parse_dates=True)
    try:
        arimax_df.index.freq = "W-FRI"
        target_series.index.freq = "W-FRI"
    except ValueError:
        pass

    arimax = ARIMAXForecaster()
    arimax.prepare_data(arimax_df, target_series, selected).fit()
    arimax.fit_full()
    arimax.save_artifacts()

    # Baselines & last observed MCAP
    baselines = generate_baselines(arimax_df)
    joblib.dump(baselines, "artifacts/baselines.joblib")

    master = pd.read_csv("data/clean/master_dataset.csv",
                         index_col="date", parse_dates=True)
    last_mcap = master.loc[target_series.index[-1], "total_mcap"]
    joblib.dump(last_mcap, "artifacts/last_observed_mcap.joblib")


# ── DAG definition ────────────────────────────────────────────────────────────
with DAG(
    dag_id="stablecoin_pipeline",
    description="Weekly stablecoin forecasting pipeline: fetch -> load -> engineer -> train",
    default_args=default_args,
    start_date=datetime(2025, 1, 1),
    schedule="0 6 * * 6",  # Saturdays at 06:00 UTC
    catchup=False,
    tags=["stablecoin", "forecasting"],
) as dag:

    fetch_defillama = PythonOperator(
        task_id="fetch_defillama",
        python_callable=task_fetch_defillama,
    )

    fetch_yfinance = PythonOperator(
        task_id="fetch_yfinance",
        python_callable=task_fetch_yfinance,
    )

    fetch_fred = PythonOperator(
        task_id="fetch_fred",
        python_callable=task_fetch_fred,
    )

    load_data = PythonOperator(
        task_id="load_data",
        python_callable=task_load_data,
    )

    engineer_features = PythonOperator(
        task_id="engineer_features",
        python_callable=task_engineer_features,
    )

    train_models = PythonOperator(
        task_id="train_models",
        python_callable=task_train_models,
    )

    # ── Dependencies ─────────────────────────────────────────────────────
    # All fetchers run in parallel, then load, then engineer, then train
    [fetch_defillama, fetch_yfinance, fetch_fred] >> load_data
    load_data >> engineer_features >> train_models
