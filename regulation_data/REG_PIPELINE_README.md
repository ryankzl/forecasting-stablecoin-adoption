## CRI Pipeline Handoff Notes
Generated: 2026-04-01

## File to consume
regulation_data/model_ready/weekly_cri.csv

## Required run order
Run from repo root:
1. `python regulation_data/fetch_regulation_data.py`
2. `python regulation_data/risk_scorer.py`
3. `python regulation_data/sentiment_pipeline.py`

Note: `weekly_cri.csv` depends on `risk_scores.csv`. If step 2 is skipped,
the sentiment run can complete but weekly CRI export is skipped.

## Schema
- iso_week: ISO week label (e.g. 2021-W22)
- cri_score: primary CRI value — use this as your main feature
- cri_raw: unnormalised CRI — use for full history including pre-2023
- weekly_cri: identical to cri_score (backward compatibility)
- dir_t: directional sentiment component
- attention_t: regulatory attention (log article count)
- stress_t: systemic stress component
- article_count: number of articles scored that week
- is_warmup: all False — expanding window, no warmup exclusions
- event_window: NORMAL or event label (UST_LUNA_COLLAPSE etc.)
- major_event_flag: True if any article had impact_multiplier > 1.0
- ust_luna_flag: 1 for weeks 2022-W17 to 2022-W24 (`event_windows.py`: 2022-05-01–2022-06-15)
- ftx_flag: 1 for weeks 2022-W44 to 2022-W50
- china_ban_flag: 1 for weeks 2021-W35 to 2021-W43
- usdc_svb_flag: 1 for weeks 2023-W09 to 2023-W15
- mica_flag: 1 for weeks 2023-W13 to 2023-W20
- btc_etf_flag: 1 for weeks 2024-W01 to 2024-W05 (`event_windows.py`: 2024-01-01–2024-01-31)

## Corpus state
- Scored corpus: 262 articles (2017-2026)
- Weekly rows: 273
- Date range: 2021-W01 to 2026-W13
- Article-weeks (article_count > 0): 122
- Corpus hash: 53bebeaf7eb5264dbc206935a5c69de5
(verify this after any pipeline rerun)

## Recommended usage
For the current ARIMAX/elastic-net workflow
- Use `cri_score` (z-normalized CRI) when the downstream model expects stationary-like inputs.
- Use `cri_raw` when you want interpretable level contributions or when the downstream model can handle unscaled features.
- Use `dir_t`, `attention_t`, and `stress_t` as separate component regressors when you want interpretability.
- Use `event_window` (one-hot, `NORMAL` as reference) and short-window binary flags (`*_flag`) as optional event controls.
- Treat `article_count = 0` weeks as structurally missing coverage (not neutral policy signal).
- Keep time-ordered splits (expanding/rolling validation), never random shuffle.

For lightweight baselines
- ARIMA/ARIMAX baselines can use `cri_score` directly.
- Forward-fill or exclude `article_count = 0` weeks depending on model assumptions.

Known coverage gaps
- FTX collapse (2022-W44 to W48): 0 articles, flag=1, cri_raw=0
- China crypto ban (2021-W38 to W42): 0 articles, flag=1, cri_raw=0
- These weeks appear in weekly_cri.csv with article_count=0 and
event flags set — treat as structurally missing, not zero signal

## Validation
- Pipeline Macro-F1 (GenAI scorer): 0.6046 on N=50 human-labeled articles
- FinBERT Macro-F1: 0.2974 (expected — domain shift from earnings text
to regulatory text, consistent with Gössi et al. 2023)
- Domain benchmark: Gössi et al. (2023) report out-of-box FinBERT
achieves ~59.7% accuracy on FOMC regulatory text without fine-tuning
- Current GenAI performance is at parity with published domain-shift
benchmark for zero-shot regulatory text classification
- Recommended improvement: neutral-class threshold calibration
(expected +2-5 F1 points), then domain fine-tuning on 500-1000
labeled articles (expected +10-15 F1 points, Howard & Ruder 2018)
- Recalibration trigger: if Macro-F1 falls below 0.55 on updated
gold set, GenAI prompt revision required

## Suggested validation protocol
- Baseline: ARIMA/ARIMAX on stablecoin mcap log-returns alone
- Extended: ARIMAX with CRI component regressors (`dir_t`, `attention_t`, `stress_t`, flags)
- Metrics: MAE, RMSE, directional accuracy on held-out windows
- Granger causality: `statsmodels.tsa.stattools.grangercausalitytests(data, maxlag=4)` to test lead-lag evidence before claiming predictive lift

## Recalibration
**When to revisit weights (three layers):**

1. **Primary (quality):** After running `evaluate_sentiment.py` on the gold set, if **Macro-F1 for the GenAI scorer falls below 0.55**, treat that as the main signal to revise prompts or `weights_config.json` (see Validation section above). This is judgment-based, not auto-triggered inside `sentiment_pipeline.py`.

2. **Secondary (automation in `sentiment_pipeline.py`):** The pipeline exports `recalibration_candidates.csv` when **either** (a) **`RECALIBRATION_DOC_BATCH_SIZE` (500)** new documents have been scored since the last export, **or** (b) **`RECALIBRATION_CALENDAR_DAYS` (120)** days have passed since the last export *and* this run processes new documents — roughly a **term-length** reminder after the first export. The number **500** is an **operational batch size**, not a statistically derived optimum; it is documented in code comments.

3. **Planned empirical:** Once stablecoin market cap data is available, run OLS regression of CRI components against weekly log-returns to derive weights. See `weights_config.json` tunable_parameters section.

Contact regulatory pipeline owner before modifying the core CRI formula.

## FastAPI / Streamlit note
- weekly_cri.csv is regenerated on each pipeline run
- Dashboard should read this file directly, not a cached copy
- Verify corpus_hash matches after any pipeline rerun

