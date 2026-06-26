# Stablecoin Forecasting Framework

An end-to-end pipeline that forecasts **weekly growth in total stablecoin market capitalisation** and serves the results through an interactive scenario dashboard.

It ingests live macro and on-chain data, selects predictive features with Elastic Net, fits an ARIMAX time-series model, and lets you explore "what-if" scenarios in a Streamlit app. The whole pipeline is orchestrated with Airflow and runs on a weekly schedule.

**Stack:** Python · pandas · scikit-learn · statsmodels · Streamlit · Plotly · Apache Airflow · Docker

📄 **Read the research:** [Forecasting Stablecoin Adoption (Full Report)](Forecasting%20Stablecoin%20Adoption%20Report.pdf) covers the empirical methodology, model selection, and findings behind this pipeline.

---

## What it does

- **Forecasts** weekly stablecoin market-cap growth (log-returns) using an **ARIMAX(1,0,0)** model.
- **Selects features** from 16 candidate macro/on-chain signals using **Elastic Net** with time-series cross-validation.
- **Identifies the key driver:** a TVL-weighted DeFi vs. T-Bill **yield spread**, engineered across EVM lending pools (USDC/USDT/DAI), is the model's most significant exogenous demand signal.
- **Serves scenarios:** the dashboard lets you override feature values and apply mid-horizon shocks to see how forecasts respond.

## How it fits together

```
                  ┌──────────────────────────────┐
  Live sources    │  DeFiLlama   FRED   yfinance  │   (parallel fetch)
                  └───────────────┬──────────────┘
                                  │
                          load (ETL / merge)
                                  │
                       engineer features
                                  │
              ┌───────────────────┴───────────────────┐
        Elastic Net                                ARIMAX(1,0,0)
     (feature selection)  ───selected features──▶  (forecasting)
                                  │
                          trained artifacts
                                  │
                       Streamlit scenario dashboard
```

---

## Quick start: just view the dashboard

The fastest path. Loads pre-trained artifacts already committed to the repo. **No API keys, internet, or Docker required** (Python 3.10+):

```bash
git clone <repo-url>
cd forecast-stablecoin-adoption
pip install -r requirements.txt
streamlit run src/dashboard/app.py
```

Then open **http://localhost:8501**.

The dashboard reads pre-trained artifacts from `artifacts/` and history from `data/clean/master_dataset.csv`.

---

## Full pipeline: re-fetch live data and retrain

Use this to pull fresh data and retrain the models. Requires **Docker Desktop** and a free **FRED API key** ([get one here](https://fred.stlouisfed.org/docs/api/api_key.html)).

**1. Configure.** Create a `.env` file in the project root:

```
FRED_API_KEY=your_key_here
```

**2. Build and start Airflow:**

```bash
docker build -t stablecoin-airflow .   # ~3 min first run
docker compose up -d                    # wait ~20s, then open http://localhost:8080
```

**3. Log in.** Username `admin`; the password is printed on first start:

```bash
docker compose logs | grep "Password for user"
```

**4. Trigger the pipeline** (terminal avoids a known Airflow 3.x UI bug):

```bash
docker compose exec airflow airflow dags unpause stablecoin_pipeline
docker compose exec airflow airflow dags trigger stablecoin_pipeline
```

All 6 tasks (`fetch_defillama`, `fetch_yfinance`, `fetch_fred`, `load_data`, `engineer_features`, `train_models`) should reach `success` within ~2 minutes.

**5. View the refreshed dashboard.** It reads the updated artifacts:

```bash
streamlit run src/dashboard/app.py
```

**Schedule:** while the container runs, the DAG retrains automatically every **Saturday 06:00 UTC** (after Friday market close). Stop with `docker compose down`.

> **Tip: checking task status from the terminal:**
> ```bash
> docker compose exec airflow bash -c "python3 -c \"
> import sqlite3; conn = sqlite3.connect('/opt/airflow/airflow.db'); cur = conn.cursor()
> cur.execute('''SELECT task_id, state FROM task_instance
>   WHERE run_id = (SELECT run_id FROM dag_run ORDER BY start_date DESC LIMIT 1)
>   ORDER BY start_date'''); [print(r) for r in cur.fetchall()]; conn.close()\""
> ```

---

## Project structure

```
├── artifacts/          # Trained model artifacts (pkl, joblib, json)
├── config/             # Model and dataset configuration
├── dags/               # Airflow DAG definition
├── data/
│   ├── clean/          # Weekly master dataset
│   ├── processed/      # ML-ready feature datasets
│   └── raw/            # Raw API/CSV inputs
├── src/
│   ├── dashboard/      # Streamlit app
│   ├── features/       # Feature engineering
│   ├── ingestion/      # Live data fetchers + ETL loader
│   ├── models/         # ARIMAX and Elastic Net model classes
│   ├── scenarios/      # Scenario engine
│   └── tests/          # Unit tests (pytest)
├── notebooks/          # Exploratory research (pre-dates src/; not used in production)
├── regulation_data/    # Standalone regulatory-event pipeline (see below)
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Running tests

```bash
pip install pytest
pytest src/tests/
```

---

## Regulation data (standalone, not part of the pipeline)

`regulation_data/` is a **self-contained** research pipeline that ingests and scores stablecoin-related regulatory events from ~30 sources across six jurisdictions (US, UK, EU, Asia, Switzerland, and global bodies like BIS/IMF/FSB). It produces a weekly **Composite Regulation Index (CRI)** with sentiment and risk components.

It is **not wired into the Airflow DAG** and does not feed the ARIMAX model or dashboard; it exists as an independent artefact. Run it manually:

```bash
python regulation_data/fetch_regulation_data.py   # fetch from all sources
python regulation_data/clean_regulation.py         # deduplicate and normalise
```

See [regulation_data/REG_PIPELINE_README.md](regulation_data/REG_PIPELINE_README.md) for the full schema and details.
