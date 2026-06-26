"""
Sentiment Analysis Pipeline for Regulatory Events.
Compiles high-frequency LLM and FinBERT scores into multi-horizon sentiment features.
Outputs to regulation_data/model_ready/sentiment_comparison_incremental.csv (raw)
and regulation_data/model_ready/sentiment_features.csv (aggregated time series)

How to run:
    python regulation_data/sentiment_pipeline.py

Core design choices:
- Idempotent processing via `processed_docs_registry.csv` so reruns do not
  re-score old documents or re-charge API costs.
- Three-class relevance filter (RELEVANT / CONTEXTUAL / NOT_RELEVANT) so
  macro context can influence attention/stress without being treated as direct
  policy action.
- Ensemble directional sentiment (`dir_i`) from FinBERT + GenAI to reduce
  single-model bias under domain shift.
- Weekly CRI is built from direction + weighted attention + weighted stress.
"""
import os
import sys
import time
import json
import hashlib
import argparse
import re
import numpy as np
import pandas as pd
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))

from regulation_data.regulation_config import (
    CLEAN_DATA_DIR,
    REG_MODEL_READY_DIR,
    SENTIMENT_FINBERT_MODEL,
    SENTIMENT_GENAI_MODEL,
    matches_regulation_keywords,
)
from regulation_data.event_windows import (
    EVENT_FLAG_COLUMN,
    KNOWN_IMPORTANT_WINDOWS,
    iso_week_key_from_date,
)

# Try to import OpenAI for GenAI
try:
    from openai import OpenAI
    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key:
        client = OpenAI(api_key=api_key)
    else:
        print("Warning: OPENAI_API_KEY not found. ChatGPT scoring will be skipped.")
        client = None
except Exception as e:
    print(f"Warning: OpenAI client setup failed: {e}")
    client = None

REGISTRY_PATH = REG_MODEL_READY_DIR / "processed_docs_registry.csv"
STATE_FILE = REG_MODEL_READY_DIR / "pipeline_state.json"
WEIGHTS_CONFIG_PATH = Path(__file__).resolve().parent / "weights_config.json"
RECALIBRATION_EXPORT_PATH = REG_MODEL_READY_DIR / "recalibration_candidates.csv"

# Recalibration review exports (recalibration_candidates.csv):
# - Primary human gate: rerun evaluate_sentiment / gold-set Macro-F1; if F1 < 0.55, revise
#   prompts or weights (see HANDOFF_NOTES.md). Not auto-wired here — operator judgment.
# - Secondary A (batch): after this many *new* documents scored since the last export, dump
#   registry rows for manual review. Round number = operational cadence, not a statistical optimum.
# - Secondary B (calendar): after this many days since the last export, dump again on any run
#   that processes new docs — approx. one academic term between reviews. Disabled until the first
#   export has happened (last_calibration_date is no longer the epoch sentinel).
RECALIBRATION_DOC_BATCH_SIZE = 500
RECALIBRATION_CALENDAR_DAYS = 120
_RECALIBRATION_LAST_CALIB_SENTINEL = "1970-01-01T00:00:00.000000Z"

# TUNABLE PARAMETER: weekly CRI component weights (alpha, beta).
DEFAULT_ALPHA_ATTENTION = 0.25  # TUNABLE PARAMETER
DEFAULT_BETA_STRESS = 0.35  # TUNABLE PARAMETER
MAJOR_EVENT_TERMS = [
    "depeg", "insolvency", "collapse", "bank run", "redemption freeze", "custody halt",
    "emergency ban", "enforcement settlement", "systemic risk", "contagion",
    "liquidation crisis", "ust", "terra", "luna", "ftx", "bankruptcy"
]
def get_title_hash(title):
    return hashlib.md5(str(title).encode('utf-8')).hexdigest()


def is_fetch_relevant(title: str, snippet: str = "") -> bool:
    """
    Shared fetch-time relevance gate for archive/RSS backfills.
    Reuses the central keyword matcher from regulation_config.
    """
    return matches_regulation_keywords(f"{title} {snippet}")

def load_clean_data() -> pd.DataFrame:
    path = CLEAN_DATA_DIR / "regulation_events.csv"
    if not path.exists():
        raise FileNotFoundError(f"Clean data not found at {path}")
    
    df = pd.read_csv(path)
    if "doc_id" not in df.columns:
        df["doc_id"] = "doc_" + df["title"].apply(lambda t: hashlib.md5(str(t).encode('utf-8')).hexdigest()[:10])
    return df


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--force-rescore-ids",
        default="",
        help="Comma-separated doc_ids to force through scoring regardless of registry state.",
    )
    return parser.parse_args()

def filter_unprocessed_documents(df: pd.DataFrame) -> pd.DataFrame:
    df['title_hash'] = df['title'].apply(get_title_hash)
    
    if os.path.exists(REGISTRY_PATH):
        registry_df = pd.read_csv(REGISTRY_PATH)
        processed_ids = set(registry_df['doc_id'])
        processed_hashes = set(registry_df['title_hash'])
        processed_urls = set(registry_df['url'].astype(str)) if 'url' in registry_df.columns else set()
        
        # Triple-key dedup gate:
        # - doc_id catches exact repeats
        # - title_hash catches rehosted/ID-changed copies
        # - url catches republications
        # This keeps reruns idempotent across pipeline restarts.
        # Drops if doc_id OR title_hash has been seen before (across all runs)
        url_dupe = df['url'].astype(str).isin(processed_urls) if 'url' in df.columns else False
        new_docs = df[~(df['doc_id'].isin(processed_ids) | df['title_hash'].isin(processed_hashes) | url_dupe)].copy()
    else:
        new_docs = df.copy()
        
    return new_docs

def update_registry(processed_df: pd.DataFrame):
    if processed_df.empty:
        return
    registry_subset = processed_df[['doc_id', 'title_hash', 'date', 'title', 'source']].copy()
    registry_subset['url'] = processed_df['url'].astype(str) if 'url' in processed_df.columns else ""
    cols = ['doc_id', 'title_hash', 'date', 'title', 'source', 'url']
    if os.path.exists(REGISTRY_PATH):
        existing = pd.read_csv(REGISTRY_PATH)
        for c in cols:
            if c not in existing.columns:
                existing[c] = ""
        combined = pd.concat([existing[cols], registry_subset[cols]], ignore_index=True, sort=False)
        combined = combined.drop_duplicates(subset=['doc_id', 'title_hash', 'url'], keep='first')
        combined.to_csv(REGISTRY_PATH, index=False)
    else:
        registry_subset[cols].to_csv(REGISTRY_PATH, index=False)

def load_pipeline_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, 'r') as f:
            return json.load(f)
    return {
        "last_ema_7d": 0.0, "last_ema_30d": 0.0, "last_ema_90d": 0.0,
        "docs_processed_since_recalibration": 0, "last_date_processed": None,
        "last_calibration_date": _RECALIBRATION_LAST_CALIB_SENTINEL,
    }

def save_pipeline_state(state):
    with open(STATE_FILE, 'w') as f:
        json.dump(state, f, indent=4)

def check_recalibration_threshold(state, new_doc_count: int, all_historical_df: pd.DataFrame):
    if new_doc_count == 0:
        return state
    state["docs_processed_since_recalibration"] += new_doc_count

    last_calib_date_str = state.get("last_calibration_date", _RECALIBRATION_LAST_CALIB_SENTINEL)
    last_calib_date = pd.to_datetime(last_calib_date_str, utc=True)
    now = pd.Timestamp.now(tz="UTC")
    days_since_calib = (now - last_calib_date).days
    had_real_calib = last_calib_date_str != _RECALIBRATION_LAST_CALIB_SENTINEL

    doc_trigger = state["docs_processed_since_recalibration"] >= RECALIBRATION_DOC_BATCH_SIZE
    calendar_trigger = had_real_calib and days_since_calib >= RECALIBRATION_CALENDAR_DAYS

    if doc_trigger or calendar_trigger:
        reasons = []
        if doc_trigger:
            reasons.append(
                f"{RECALIBRATION_DOC_BATCH_SIZE}+ new documents since last recalibration export"
            )
        if calendar_trigger:
            reasons.append(
                f"{RECALIBRATION_CALENDAR_DAYS}+ days since last recalibration export"
            )
        print(
            f"\n⚠️ WARNING: Recalibration review trigger — {'; '.join(reasons)}. "
            "Exporting candidates to recalibration_candidates.csv."
        )

        all_historical_df = all_historical_df.copy()
        all_historical_df["export_date"] = pd.to_datetime(all_historical_df["date"], utc=True)
        candidates = all_historical_df[all_historical_df["export_date"] > last_calib_date]

        candidates.drop(columns=["export_date"], errors="ignore").to_csv(
            RECALIBRATION_EXPORT_PATH, index=False
        )

        state["docs_processed_since_recalibration"] = 0
        state["last_calibration_date"] = str(now)

    return state


RELEVANCE_PROMPT = """You are a three-class relevance filter for a stablecoin regulatory intelligence pipeline.

Classify each article into exactly one of: RELEVANT, CONTEXTUAL, NOT_RELEVANT

RELEVANT - regulatory actions with direct stablecoin market impact:
- Legislation, bans, licences, enforcement actions, sanctions affecting stablecoins or crypto assets
- Central bank policy statements on CBDC, stablecoin reserves, crypto regulation
- Court rulings involving stablecoin issuers or crypto exchanges
- International regulatory frameworks (MiCA, GENIUS Act, FSB recommendations)
Examples: "SEC charges stablecoin issuer", "MiCA enforcement begins", "Fed issues stablecoin guidance"

CONTEXTUAL - macroeconomic or institutional signals relevant to stablecoin market conditions:
- Central bank reserve statistics and liquidity indicators (affects stablecoin collateral environment)
- Basel capital ratio monitoring reports (affects bank crypto custody capacity)
- Institutional crypto adoption data or flow statistics
- BIS/IMF research on systemic risk, digital finance, or monetary stability
Examples: "HKMA foreign reserve figures", "Basel III capital ratios stable", "BIS quarterly review on crypto markets"

NOT_RELEVANT - drop entirely:
- Committee meeting notices with no regulatory output
- Procedural exchange listing filings (NYSE Arca rule changes, Nasdaq ETF proposals)
- Military, healthcare, immigration, or non-financial legislation
- Individual employment enforcement actions unrelated to market policy
- General crypto price or trading volume news
Examples: "Technology Advisory Committee meeting", "NYSE Arca proposes ETF listing rule", "Military Reserve Jobs Act"

Article title: {text}

Respond with only one word: RELEVANT, CONTEXTUAL, or NOT_RELEVANT"""


def test_relevance_single(title_text: str) -> str:
    """
    One-off relevance classifier for a single title/text snippet.
    Used for targeted reclassification without running the full pipeline.
    """
    def _fallback_rule_based(text_value: str) -> str:
        t = str(text_value).lower()
        not_relevant_terms = [
            "technology advisory committee", "committee meeting", "nyse arca",
            "nasdaq", "etf listing", "proposed rule change", "self-regulatory organizations",
            "military", "healthcare", "immigration", "jobs act", "trading volume", "price"
        ]
        contextual_terms = [
            "reserve", "liquidity", "basel", "capital ratio", "bis", "imf",
            "systemic risk", "monetary stability", "institutional adoption", "flow"
        ]
        if any(term in t for term in not_relevant_terms):
            return "NOT_RELEVANT"
        if any(term in t for term in contextual_terms):
            return "CONTEXTUAL"
        return "RELEVANT"

    if not client:
        return _fallback_rule_based(title_text)
    text = str(title_text)[:3000]
    try:
        response = client.chat.completions.create(
            model=SENTIMENT_GENAI_MODEL,
            messages=[{"role": "user", "content": RELEVANCE_PROMPT.format(text=text)}],
            temperature=0.0,
            max_tokens=8
        )
        raw_label = response.choices[0].message.content.strip().upper()
        if raw_label not in {"RELEVANT", "CONTEXTUAL", "NOT_RELEVANT"}:
            return "RELEVANT"
        return raw_label
    except Exception:
        return _fallback_rule_based(title_text)

def filter_relevance(df: pd.DataFrame) -> pd.DataFrame:
    print("\n--- Running Relevance Pre-Filter ---")
    if not client or df.empty:
        out = df.copy()
        out["article_type"] = "regulatory_action"
        out["type_weight"] = 1.0
        return out

    kept_rows = []
    counts = {"RELEVANT": 0, "CONTEXTUAL": 0, "NOT_RELEVANT": 0}
    
    try:
        from tqdm import tqdm
        iterator = tqdm(df.iterrows(), total=len(df), desc="Filtering Relevance")
    except ImportError:
        iterator = df.iterrows()

    for _, row in iterator:
        text = str(row.get("full_text", ""))
        if len(text) < 50:
            text = str(row.get("snippet", "")) + " " + str(row.get("title", ""))
            
        text = text[:3000]

        try:
            response = client.chat.completions.create(
                model=SENTIMENT_GENAI_MODEL,
                messages=[
                    {"role": "user", "content": RELEVANCE_PROMPT.format(text=text)}
                ],
                temperature=0.0,
                max_tokens=8
            )
            raw_label = response.choices[0].message.content.strip().upper()
            label = raw_label if raw_label in {"RELEVANT", "CONTEXTUAL", "NOT_RELEVANT"} else "RELEVANT"
            counts[label] += 1

            if label != "NOT_RELEVANT":
                new_row = row.copy()
                new_row["article_type"] = "regulatory_action" if label == "RELEVANT" else "contextual"
                new_row["type_weight"] = 1.0 if label == "RELEVANT" else 0.2
                kept_rows.append(new_row)
            time.sleep(1.0)
        except Exception as e:
            print(f"Error checking relevance for {row['doc_id']}: {e}")
            counts["RELEVANT"] += 1
            new_row = row.copy()
            new_row["article_type"] = "regulatory_action"
            new_row["type_weight"] = 1.0
            kept_rows.append(new_row)

    filtered_df = pd.DataFrame(kept_rows)
    print(
        "Relevance labels — "
        f"RELEVANT={counts['RELEVANT']}, "
        f"CONTEXTUAL={counts['CONTEXTUAL']}, "
        f"NOT_RELEVANT={counts['NOT_RELEVANT']}"
    )
    print(f"Filtered out {counts['NOT_RELEVANT']} NOT_RELEVANT documents.")
    return filtered_df

def run_finbert(df: pd.DataFrame) -> pd.DataFrame:
    print("\n--- Running FinBERT Model ---")
    if df.empty: return pd.DataFrame()
    
    try:
        from transformers import pipeline
        analyzer = pipeline("sentiment-analysis", model=SENTIMENT_FINBERT_MODEL, truncation=True, max_length=512)
    except ImportError:
        print("transformers library not installed. Skipping FinBERT.")
        return pd.DataFrame()

    try:
        from tqdm import tqdm
        iterator = tqdm(df.iterrows(), total=len(df), desc="FinBERT Progress")
    except ImportError:
        iterator = df.iterrows()

    results = []
    for _, row in iterator:
        article_type = str(row.get("article_type", "regulatory_action"))
        if article_type == "contextual":
            results.append({
                "doc_id": row["doc_id"],
                "finbert_score": 0,
                "finbert_confidence": 1.0,
                "finbert_label": "Neutral"
            })
            continue

        text = str(row.get("full_text", ""))
        if len(text) < 50:
            text = str(row.get("snippet", "")) + " " + str(row.get("title", ""))
            
        try:
            out = analyzer(text)[0]
            label = out['label'].lower()
            num_label = 1 if label == 'positive' else (-1 if label == 'negative' else 0)
            
            results.append({
                "doc_id": row["doc_id"],
                "finbert_score": num_label,
                "finbert_confidence": round(out['score'], 4),
                "finbert_label": label.capitalize()
            })
        except Exception as e:
            print(f"Error processing {row['doc_id']}: {e}")
            
    return pd.DataFrame(results)

def run_genai(df: pd.DataFrame) -> pd.DataFrame:
    print("\n--- Running GenAI Sentiment Model ---")
    if not client or df.empty:
        return pd.DataFrame()

    results = []
    system_prompt = """
    You are an expert financial regulatory analyst scoring stablecoin regulatory actions. 
    Classify as POSITIVE (1) if it establishes clear frameworks, grants approvals, or supports innovation. 
    Classify as NEGATIVE (-1) for enforcement actions, lawsuits, bans, or strict restrictions. 
    Classify as NEUTRAL (0) for generic announcements, leadership changes, or speeches lacking actionable policy changes. 
    Reply ONLY with exactly: 1, 0, or -1.
    """

    try:
        from tqdm import tqdm
        iterator = tqdm(df.iterrows(), total=len(df), desc="ChatGPT API Progress")
    except ImportError:
        iterator = df.iterrows()

    for _, row in iterator:
        article_type = str(row.get("article_type", "regulatory_action"))
        if article_type == "contextual":
            results.append({"doc_id": row["doc_id"], "genai_score": 0})
            continue

        text = str(row.get("full_text", ""))
        if len(text) < 50:
            text = str(row.get("snippet", "")) + " " + str(row.get("title", ""))
        text = text[:3000]

        try:
            response = client.chat.completions.create(
                model=SENTIMENT_GENAI_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": f"Text: {text}"}
                ],
                temperature=0.0,
                max_tokens=6
            )
            score_str = response.choices[0].message.content.strip()
            try:
                genai_score = int(score_str)
            except ValueError:
                genai_score = 0
                
            results.append({
                "doc_id": row["doc_id"],
                "genai_score": genai_score
            })
            time.sleep(2.5)
        except Exception as e:
            print(f"Error processing {row['doc_id']}: {e}")
            
    return pd.DataFrame(results)


def load_tunable_parameters(config_path: Path) -> dict:
    params = {
        "alpha_attention": DEFAULT_ALPHA_ATTENTION,  # TUNABLE PARAMETER
        "beta_stress": DEFAULT_BETA_STRESS,  # TUNABLE PARAMETER
        "major_event_multiplier_high": 2.5,  # TUNABLE PARAMETER
        "major_event_multiplier_low": 1.5,  # TUNABLE PARAMETER
        "major_event_confidence_threshold": 0.75,  # TUNABLE PARAMETER
        "major_event_terms_required_high": 2  # TUNABLE PARAMETER
    }
    if not config_path.exists():
        return params
    try:
        with open(config_path, "r") as f:
            cfg = json.load(f)
        params.update(cfg.get("tunable_parameters", {}))
    except Exception as e:
        print(f"Warning: failed to load tunable_parameters from weights config: {e}")
    return params


def _count_major_event_matches(text: str) -> int:
    lowered = str(text).lower()
    # Use substring matching (not word boundaries) so terms like "TerraUSD"
    # still trigger lexicon matches for "terra"/"ust".
    return sum(1 for term in MAJOR_EVENT_TERMS if term.lower() in lowered)


def add_impact_multiplier(df: pd.DataFrame, tunables: dict) -> pd.DataFrame:
    if df.empty:
        return df

    out = df.copy()
    preseed_col = "__seeded_impact_override__"
    if "impact_multiplier" in out.columns:
        out[preseed_col] = pd.to_numeric(out["impact_multiplier"], errors="coerce").fillna(1.0)
    else:
        out[preseed_col] = 1.0
    conf_threshold = float(tunables.get("major_event_confidence_threshold", 0.75))
    high_mult = float(tunables.get("major_event_multiplier_high", 2.5))
    low_mult = float(tunables.get("major_event_multiplier_low", 1.5))
    high_terms = int(tunables.get("major_event_terms_required_high", 2))

    def _impact(row):
        text = f"{row.get('title', '')} {row.get('full_text', '')} {row.get('snippet', '')}"
        matches = _count_major_event_matches(text)
        finbert_conf = row.get("finbert_confidence", 0.0)
        if (not pd.notna(finbert_conf)) or float(finbert_conf) == 0.0:
            # Fallback confidence proxy when finbert_confidence isn't persisted in clean CSV.
            prob_vals = []
            for pcol in ("finbert_pos_prob", "finbert_neu_prob", "finbert_neg_prob"):
                pval = row.get(pcol, np.nan)
                if pd.notna(pval):
                    try:
                        prob_vals.append(float(pval))
                    except Exception:
                        pass
            if prob_vals:
                finbert_conf = max(prob_vals)
        genai_raw = row.get("genai_score", 0)
        try:
            finbert_conf = float(finbert_conf) if pd.notna(finbert_conf) else 0.0
        except Exception:
            finbert_conf = 0.0
        try:
            genai_val = int(genai_raw) if pd.notna(genai_raw) else 0
        except Exception:
            genai_val = 0
        high_conf = (finbert_conf > conf_threshold) or (genai_val != 0)
        if matches >= high_terms and high_conf:
            return high_mult
        if matches == 1 and high_conf:
            return low_mult
        return 1.0

    out["impact_multiplier"] = out.apply(_impact, axis=1).astype(float)
    # Preserve manually seeded overrides (>1.0) instead of re-deriving by lexicon.
    out["impact_multiplier"] = np.where(
        out[preseed_col] > 1.0,
        out[preseed_col],
        out["impact_multiplier"]
    ).astype(float)
    out = out.drop(columns=[preseed_col], errors="ignore")
    return out

def apply_versioned_weights(df: pd.DataFrame, config_path: Path) -> pd.DataFrame:
    if not config_path.exists():
        print("weights_config.json not found, using default weights (1.0).")
        df['weight_multiplier'] = 1.0
        return df
        
    with open(config_path, 'r') as f:
        config_data = json.load(f)["versions"]
        
    weights_df = pd.DataFrame(config_data)
    weights_df['valid_from'] = pd.to_datetime(weights_df['valid_from'])
    weights_df = weights_df.sort_values('valid_from')
    
    df['date'] = pd.to_datetime(df['date'], format='mixed', errors='coerce')
    df = df.sort_values('date')
    
    merged = pd.merge_asof(
        df, weights_df, left_on="date", right_on="valid_from", direction="backward"
    )
    
    earliest_config = weights_df.iloc[0]
    
    def calculate_impact(row):
        if pd.isna(row.get('valid_from')):
            j_dict = earliest_config['jurisdictions']
            e_dict = earliest_config['event_types']
        else:
            j_dict = row.get('jurisdictions', {})
            e_dict = row.get('event_types', {})
            
        j_w = j_dict.get(row.get('jurisdiction', ''), j_dict.get("DEFAULT", 0.2))
        e_w = e_dict.get(row.get('event_type', ''), e_dict.get("DEFAULT", 1.0))
        return float(j_w * e_w)
    
    merged['weight_multiplier'] = merged.apply(calculate_impact, axis=1)
    return merged.drop(columns=[col for col in ['valid_from', 'jurisdictions', 'event_types'] if col in merged.columns])

def apply_rolling_zscore(daily_series: pd.Series, window=365) -> pd.DataFrame:
    # Expanding z-score: uses all data up to current row (no fixed warmup window).
    r_mean = daily_series.expanding(min_periods=1).mean()
    r_std = daily_series.expanding(min_periods=1).std()
    r_std = r_std.replace(0, 1.0).fillna(1.0)

    out_df = pd.DataFrame({'z_score': (daily_series - r_mean) / r_std})
    # Keep column for schema compatibility; expanding mode has no warmup rows.
    out_df['is_warmup'] = False

    return out_df

def calculate_multi_horizon_emas(daily_rsi_values: pd.Series, state: dict):
    if state.get("last_date_processed") is None and len(daily_rsi_values) > 0:
        seed_value = float(daily_rsi_values.mean())
        if pd.isna(seed_value): seed_value = 0.0
        state["last_ema_7d"] = seed_value
        state["last_ema_30d"] = seed_value
        state["last_ema_90d"] = seed_value

    ema_7 = state.get("last_ema_7d", 0.0)
    ema_30 = state.get("last_ema_30d", 0.0)
    ema_90 = state.get("last_ema_90d", 0.0)
    
    alpha_7 = 2 / (7 + 1)
    alpha_30 = 2 / (30 + 1)
    alpha_90 = 2 / (90 + 1)
    
    results = []
    for date, rsi in daily_rsi_values.items():
        if pd.isna(rsi):
            continue 
            
        ema_7 = (rsi * alpha_7) + (ema_7 * (1 - alpha_7))
        ema_30 = (rsi * alpha_30) + (ema_30 * (1 - alpha_30))
        ema_90 = (rsi * alpha_90) + (ema_90 * (1 - alpha_90))
        
        results.append({
            "date": date, "rsi_ema_7d": ema_7, 
            "rsi_ema_30d": ema_30, "rsi_ema_90d": ema_90
        })
        state["last_date_processed"] = str(date)
        
    state["last_ema_7d"] = ema_7
    state["last_ema_30d"] = ema_30
    state["last_ema_90d"] = ema_90
    
    if not results:
        return pd.DataFrame(columns=["date", "rsi_ema_7d", "rsi_ema_30d", "rsi_ema_90d"]), state
        
    return pd.DataFrame(results), state

def build_time_series_features(scored_df: pd.DataFrame, current_state: dict):
    # 1. Temporal Alignment (Strict T+1 for Crypto)
    doc_df = scored_df.copy()
    doc_df['utc_time'] = pd.to_datetime(doc_df['date'], utc=True, errors='coerce', format='mixed')
    doc_df = doc_df.dropna(subset=['utc_time']).copy()
    # T+1 alignment avoids look-ahead bias: information published on day T is
    # treated as tradable from T+1 onward in backtests/feature exports.
    doc_df['utc_time'] += pd.Timedelta(days=1)
    doc_df['trading_date'] = doc_df['utc_time'].dt.strftime('%Y-%m-%d')
    
    # 2. Calculate raw document impact
    if 'genai_score' in doc_df.columns and 'finbert_score' in doc_df.columns:
        doc_df['sentiment'] = (doc_df['finbert_score'] + doc_df['genai_score']) / 2.0
        doc_df['sentiment_disagreement'] = (doc_df['finbert_score'] != doc_df['genai_score']).astype(int)
    elif 'finbert_score' in doc_df.columns:
        doc_df['sentiment'] = doc_df['finbert_score']
        doc_df['sentiment_disagreement'] = 0
    else:
        doc_df['sentiment'] = 0
        doc_df['sentiment_disagreement'] = 0

    doc_df['Document_Impact'] = doc_df['sentiment'] * doc_df.get('weight_multiplier', 1.0)
    
    # 3. Aggregate daily raw impact
    daily_agg = doc_df.groupby('trading_date').agg({
        'Document_Impact': 'sum',
        'sentiment_disagreement': 'mean' 
    }).rename(columns={'sentiment_disagreement': 'sentiment_disagreement_rate'})
    
    # 4. Normalize the raw daily impact BEFORE EMA calculation
    z_out = apply_rolling_zscore(daily_agg['Document_Impact'], window=365)
    daily_agg['Document_Impact_norm'] = z_out['z_score']
    daily_agg['is_warmup'] = z_out['is_warmup']
    
    # 5. Compute multi-horizon EMAs using the normalized series
    ema_df, new_state = calculate_multi_horizon_emas(
        daily_rsi_values=daily_agg['Document_Impact_norm'], 
        state=current_state
    )
    
    # 6. Join the finished EMAs back
    if not ema_df.empty:
        ema_df.set_index('date', inplace=True)
        daily_agg.index.name = 'date'
        daily_agg = daily_agg.join(ema_df)
        
    return daily_agg, new_state

def build_weekly_cri_features(scored_df: pd.DataFrame) -> pd.DataFrame:
    risk_path = REG_MODEL_READY_DIR / "risk_scores.csv"
    if not risk_path.exists():
        print("Warning: risk_scores.csv not found. Weekly CRI calculation skipped.")
        return pd.DataFrame()
        
    risk_df = pd.read_csv(risk_path)
    
    tunables = load_tunable_parameters(WEIGHTS_CONFIG_PATH)
    alpha = float(tunables.get("alpha_attention", DEFAULT_ALPHA_ATTENTION))  # TUNABLE PARAMETER
    beta = float(tunables.get("beta_stress", DEFAULT_BETA_STRESS))  # TUNABLE PARAMETER

    # 1. Temporal Alignment
    doc_df = scored_df.copy()
    doc_df['utc_time'] = pd.to_datetime(doc_df['date'], utc=True, errors='coerce', format='mixed')
    doc_df = doc_df.dropna(subset=['utc_time']).copy()
    # T+1 alignment avoids same-day leakage into weekly aggregates.
    doc_df['utc_time'] += pd.Timedelta(days=1)
    doc_df['week_start_date'] = (doc_df['utc_time'] - pd.to_timedelta(doc_df['utc_time'].dt.dayofweek, unit='d')).dt.normalize()
    iso = doc_df['week_start_date'].dt.isocalendar()
    doc_df['iso_week'] = iso['year'].astype(str) + "-W" + iso['week'].astype(str).str.zfill(2)

    if 'genai_score' in doc_df.columns and 'finbert_score' in doc_df.columns:
        doc_df['dir_i'] = ((doc_df['finbert_score'] + doc_df['genai_score']) / 2.0).clip(-1, 1)
    elif 'finbert_score' in doc_df.columns:
        doc_df['dir_i'] = doc_df['finbert_score'].clip(-1, 1)
    else:
        doc_df['dir_i'] = 0.0

    doc_df['doc_id'] = doc_df['doc_id'].astype(str)
    risk_df['doc_id'] = risk_df['doc_id'].astype(str)
    
    clean_risk = risk_df.drop(columns=["date", "source", "title", "url"], errors="ignore")
    merged_df = pd.merge(doc_df, clean_risk, on=["doc_id"], how="left")
    
    merged_df['regulatory_weakness'] = merged_df.get('regulatory_weakness', 0).fillna(0.0)
    merged_df['bank_fragility'] = merged_df.get('bank_fragility', 0).fillna(0.0)
    merged_df['reserve_quality_risk'] = merged_df.get('reserve_quality_risk', 0).fillna(0.0)
    merged_df['risk_score_i'] = merged_df[['bank_fragility', 'regulatory_weakness', 'reserve_quality_risk']].mean(axis=1)

    merged_df['type_weight'] = merged_df.get('type_weight', np.nan)
    if merged_df['type_weight'].isna().any():
        merged_df['type_weight'] = merged_df['type_weight'].fillna(
            merged_df.get('article_type', 'regulatory_action').map({'regulatory_action': 1.0, 'contextual': 0.2})
        )
    merged_df['type_weight'] = merged_df['type_weight'].fillna(1.0).astype(float)
    if 'finbert_confidence' in merged_df.columns:
        merged_df['confidence_i'] = merged_df['finbert_confidence'].fillna(1.0).astype(float)
    else:
        merged_df['confidence_i'] = 1.0
    if 'impact_multiplier' in merged_df.columns:
        merged_df['impact_multiplier'] = merged_df['impact_multiplier'].fillna(1.0).astype(float)
    else:
        merged_df['impact_multiplier'] = 1.0

    weekly_agg = []
    for (_, iso_week), group in merged_df.groupby(['week_start_date', 'iso_week']):
        # Winsorize extreme per-doc impact so one article does not overwhelm the
        # entire week's directional aggregate.
        week_q99 = group['impact_multiplier'].quantile(0.99)
        impact_wins = group['impact_multiplier'].clip(upper=float(week_q99) if not pd.isna(week_q99) else 1.0)
        dir_t = (group['dir_i'] * group['type_weight'] * group['confidence_i'] * impact_wins).sum()
        article_count = len(group)
        attention_t = np.log1p(article_count)
        stress_t = group['risk_score_i'].mean() if article_count > 0 else 0.0
        weekly_agg.append({
            "week_start_date": pd.to_datetime(group['week_start_date'].iloc[0]).normalize(),
            "iso_week": iso_week,
            "dir_t": dir_t,
            "attention_t": attention_t,
            "stress_t": stress_t,
            "article_count": article_count,
            "major_event_flag": bool((group['impact_multiplier'] > 1.0).any())
        })

    weekly_aggregated = pd.DataFrame(weekly_agg).sort_values('week_start_date').reset_index(drop=True)
    if weekly_aggregated.empty:
        return weekly_aggregated
    weekly_aggregated['week_start_date'] = pd.to_datetime(weekly_aggregated['week_start_date'], errors='coerce')
    if hasattr(weekly_aggregated['week_start_date'].dt, 'tz') and weekly_aggregated['week_start_date'].dt.tz is not None:
        weekly_aggregated['week_start_date'] = weekly_aggregated['week_start_date'].dt.tz_localize(None)

    # Build a complete weekly spine so range-based flags exist
    # even for weeks with no articles.
    # Floor at first Monday of 2021 (2021-W01) so legacy/pre-scope artifacts
    # do not expand the series backward.
    scored_min_date = pd.to_datetime(scored_df['date'], errors='coerce').min()
    spine_start = max(
        pd.to_datetime(scored_min_date) if pd.notna(scored_min_date) else weekly_aggregated['week_start_date'].min(),
        pd.to_datetime('2021-01-04')
    )
    start_week = pd.Timestamp(spine_start).normalize()
    start_week = start_week - pd.to_timedelta(start_week.dayofweek, unit='d')
    end_week = weekly_aggregated['week_start_date'].max()
    start_week = pd.Timestamp(start_week).tz_localize(None) if pd.Timestamp(start_week).tzinfo is not None else pd.Timestamp(start_week)
    end_week = pd.Timestamp(end_week).tz_localize(None) if pd.Timestamp(end_week).tzinfo is not None else pd.Timestamp(end_week)
    spine_dates = pd.date_range(start=start_week, end=end_week, freq='W-MON')
    spine = pd.DataFrame({'week_start_date': spine_dates})
    spine_iso = spine['week_start_date'].dt.isocalendar()
    spine['iso_week'] = spine_iso['year'].astype(str) + "-W" + spine_iso['week'].astype(str).str.zfill(2)

    weekly_aggregated = spine.merge(
        weekly_aggregated,
        on=['week_start_date', 'iso_week'],
        how='left'
    ).sort_values('week_start_date').reset_index(drop=True)

    weekly_aggregated['dir_t'] = weekly_aggregated['dir_t'].fillna(0.0)
    weekly_aggregated['attention_t'] = weekly_aggregated['attention_t'].fillna(0.0)
    weekly_aggregated['stress_t'] = weekly_aggregated['stress_t'].fillna(0.0)
    weekly_aggregated['article_count'] = weekly_aggregated['article_count'].fillna(0).astype(int)
    weekly_aggregated['major_event_flag'] = weekly_aggregated['major_event_flag'].fillna(False).astype(bool)

    # Keep weekly window consistent with previous logic (~1 year).
    z_dir = apply_rolling_zscore(weekly_aggregated['dir_t'], window=52)
    z_attention = apply_rolling_zscore(weekly_aggregated['attention_t'], window=52)
    z_stress = apply_rolling_zscore(weekly_aggregated['stress_t'], window=52)

    weekly_aggregated['cri_score'] = (
        z_dir['z_score'] +
        (alpha * z_attention['z_score']) +
        (beta * z_stress['z_score'])
    )
    # Raw (non-z-normalized) CRI component blend for interpretability.
    weekly_aggregated['cri_raw'] = (
        weekly_aggregated['dir_t'] +
        (alpha * weekly_aggregated['attention_t']) +
        (beta * weekly_aggregated['stress_t'])
    )
    weekly_aggregated['is_warmup'] = (
        z_dir['is_warmup'] | z_attention['is_warmup'] | z_stress['is_warmup']
    )
    # Backward compatibility for legacy readers.
    weekly_aggregated['weekly_cri'] = weekly_aggregated['cri_score']
    # Event dummy flags: same ISO bounds as gap_detector / event_windows (single source of truth).
    iso_series = weekly_aggregated["iso_week"].astype(str)
    for col in EVENT_FLAG_COLUMN.values():
        weekly_aggregated[col] = 0
    for name, start, end in KNOWN_IMPORTANT_WINDOWS:
        if name not in EVENT_FLAG_COLUMN:
            continue
        sk = iso_week_key_from_date(start)
        ek = iso_week_key_from_date(end)
        col = EVENT_FLAG_COLUMN[name]
        weekly_aggregated[col] = ((iso_series >= sk) & (iso_series <= ek)).astype(int)
    weekly_aggregated["event_window"] = "NORMAL"
    for name, start, end in KNOWN_IMPORTANT_WINDOWS:
        start_key = iso_week_key_from_date(start)
        end_key = iso_week_key_from_date(end)
        mask = (weekly_aggregated["iso_week"] >= start_key) & (weekly_aggregated["iso_week"] <= end_key)
        weekly_aggregated.loc[mask, "event_window"] = name
    weekly_aggregated['week_start_date'] = weekly_aggregated['week_start_date'].dt.date.astype(str)
    return weekly_aggregated[['iso_week', 'cri_score', 'cri_raw', 'dir_t', 'attention_t', 'stress_t', 'article_count', 'major_event_flag', 'ust_luna_flag', 'ftx_flag', 'china_ban_flag', 'usdc_svb_flag', 'mica_flag', 'btc_etf_flag', 'event_window', 'week_start_date', 'weekly_cri', 'is_warmup']]

def main():
    args = _parse_args()
    REG_MODEL_READY_DIR.mkdir(parents=True, exist_ok=True)
    
    # Auto-generate default config file if missing
    if not WEIGHTS_CONFIG_PATH.exists():
        default_config = {
            "versions": [
                {
                    "valid_from": "2015-01-01",
                    "jurisdictions": {"US": 1.0, "EU": 0.5, "UK": 0.5, "DEFAULT": 0.2},
                    "event_types": {"Ban": 1.5, "Speech": 0.4, "DEFAULT": 1.0}
                }
            ],
            "tunable_parameters": {
                "alpha_attention": 0.25,
                "beta_stress": 0.35,
                "major_event_multiplier_high": 2.5,
                "major_event_multiplier_low": 1.5,
                "major_event_confidence_threshold": 0.75,
                "major_event_terms_required_high": 2
            }
        }
        with open(WEIGHTS_CONFIG_PATH, 'w') as f:
            json.dump(default_config, f, indent=4)
            
    df = load_clean_data()
    current_state = load_pipeline_state()
    
    # Registry load & Threshold check
    if os.path.exists(REGISTRY_PATH):
        all_historical_df = pd.read_csv(REGISTRY_PATH)
    else:
        all_historical_df = pd.DataFrame(columns=['doc_id', 'title_hash', 'date'])
        
    force_ids = {s.strip() for s in str(args.force_rescore_ids).split(",") if s.strip()}
    new_docs = filter_unprocessed_documents(df)
    fetched_count = len(df)
    new_count_pre_force = len(new_docs)
    duplicate_count = max(fetched_count - new_count_pre_force, 0)
    print(
        "Document intake summary — "
        f"fetched={fetched_count}, "
        f"already_processed={duplicate_count}, "
        f"new_unique={new_count_pre_force}"
    )
    if force_ids:
        forced_subset = df[df["doc_id"].astype(str).isin(force_ids)].copy()
        if not forced_subset.empty:
            new_docs = pd.concat([new_docs, forced_subset], ignore_index=True, sort=False)
            new_docs = new_docs.drop_duplicates(subset=["doc_id"], keep="first")
        print(
            "Force-rescore summary — "
            f"requested_ids={len(force_ids)}, "
            f"matched_in_input={len(forced_subset) if 'forced_subset' in locals() else 0}, "
            f"final_to_process={len(new_docs)}"
        )
    
    current_state = check_recalibration_threshold(
        state=current_state, 
        new_doc_count=len(new_docs), 
        all_historical_df=all_historical_df
    )
    
    if new_docs.empty:
        print("✅ No new regulatory documents to process. Rebuilding weekly outputs from existing scored corpus.")
        clean_out_path = REG_MODEL_READY_DIR / "sentiment_comparison_clean.csv"
        raw_out_path = REG_MODEL_READY_DIR / "sentiment_comparison_incremental.csv"
        # Full running corpus (all scored docs, all years) lives in incremental; clean is a
        # regulatory_action subset and omits newer rows if splits lag—rebuild CRI from incremental.
        source_path = raw_out_path if raw_out_path.exists() else clean_out_path
        if source_path.exists():
            try:
                existing_scored = pd.read_csv(source_path)
                weekly_cri_df = build_weekly_cri_features(existing_scored)
                if not weekly_cri_df.empty:
                    weekly_out_path = REG_MODEL_READY_DIR / "weekly_cri.csv"
                    weekly_cri_df.to_csv(weekly_out_path, index=False)
                    print(f"✅ Refreshed Weekly Composite CRI at {weekly_out_path}")
            except Exception as e:
                print(f"Warning: failed to refresh weekly outputs from existing scored corpus: {e}")
        save_pipeline_state(current_state)
        return

    # SCORING PIPELINE
    relevant_df = filter_relevance(new_docs)
    # Keep explicitly seeded event rows in scoring even if relevance model says NOT_RELEVANT.
    if "event_label" in new_docs.columns:
        seeded_rows = new_docs[new_docs["event_label"].notna()].copy()
        if not seeded_rows.empty:
            seeded_rows["article_type"] = seeded_rows.get("article_type", "regulatory_action")
            seeded_rows["type_weight"] = seeded_rows.get("type_weight", 1.0)
            if relevant_df.empty:
                relevant_df = seeded_rows
            else:
                relevant_df = pd.concat([relevant_df, seeded_rows], ignore_index=True, sort=False).drop_duplicates(subset=["doc_id"], keep="first")
    if force_ids:
        forced_candidates = new_docs[new_docs["doc_id"].astype(str).isin(force_ids)].copy()
        if not forced_candidates.empty:
            existing_ids = set()
            if not relevant_df.empty and "doc_id" in relevant_df.columns:
                existing_ids = set(relevant_df["doc_id"].astype(str))
            forced_missing = forced_candidates[
                ~forced_candidates["doc_id"].astype(str).isin(existing_ids)
            ].copy()
            if not forced_missing.empty:
                # Forced rescoring should not be blocked by relevance gate.
                forced_missing["article_type"] = "regulatory_action"
                forced_missing["type_weight"] = 1.0
                relevant_df = pd.concat([relevant_df, forced_missing], ignore_index=True, sort=False)
                relevant_df = relevant_df.drop_duplicates(subset=["doc_id"], keep="first")
    finbert_df = run_finbert(relevant_df)
    genai_df = run_genai(relevant_df)
    
    if relevant_df.empty:
        print("No relevant rows after filtering; updating registry and exiting.")
        update_registry(new_docs)
        save_pipeline_state(current_state)
        return

    # Merge Document Level Scores
    base_cols = ["doc_id", "date", "jurisdiction", "source", "title", "url", "article_type", "type_weight"]
    if "impact_multiplier" in relevant_df.columns:
        base_cols.append("impact_multiplier")
    if "event_label" in relevant_df.columns:
        base_cols.append("event_label")
    # Include these for major-event lexicon scanning, but we'll drop them before writing outputs
    text_cols = [c for c in ["full_text", "snippet"] if c in relevant_df.columns]
    base_df = relevant_df[base_cols + text_cols].copy()
    if not finbert_df.empty:
        base_df = base_df.merge(finbert_df, on="doc_id", how="left")
    if 'genai_df' in locals() and not genai_df.empty:
        base_df = base_df.merge(genai_df, on="doc_id", how="left")
        
    # Apply Jurisdiction/Event Weights
    weighted_df = apply_versioned_weights(base_df, config_path=WEIGHTS_CONFIG_PATH)
    # Contextual documents should not contribute directional sentiment.
    weighted_df.loc[weighted_df['article_type'] == 'contextual', ['genai_score', 'finbert_score']] = 0
    weighted_df = add_impact_multiplier(weighted_df, load_tunable_parameters(WEIGHTS_CONFIG_PATH))
    # Avoid persisting raw article text into model-ready artifacts.
    if text_cols:
        weighted_df = weighted_df.drop(columns=[c for c in text_cols if c in weighted_df.columns], errors="ignore")
    
    # Save the expanded Document-Level file
    raw_out_path = REG_MODEL_READY_DIR / "sentiment_comparison_incremental.csv"
    if os.path.exists(raw_out_path):
        existing_df = pd.read_csv(raw_out_path)
        full_scored_data = pd.concat([existing_df, weighted_df], ignore_index=True, sort=False)
        # Defensive deduplication: registry should prevent this, but don't let it corrupt output.
        if "doc_id" in full_scored_data.columns:
            full_scored_data = full_scored_data.drop_duplicates(subset=["doc_id"], keep="first")
        full_scored_data.to_csv(raw_out_path, index=False)
    else:
        full_scored_data = weighted_df.copy()
        full_scored_data.to_csv(raw_out_path, index=False)

    # Persist split artifacts for transparency and downstream diagnostics.
    clean_out_path = REG_MODEL_READY_DIR / "sentiment_comparison_clean.csv"
    contextual_out_path = REG_MODEL_READY_DIR / "sentiment_comparison_contextual.csv"

    # Keep both split artifacts aligned to the existing clean-file schema when possible.
    if clean_out_path.exists():
        desired_cols = pd.read_csv(clean_out_path, nrows=0).columns.tolist()
    else:
        desired_cols = full_scored_data.columns.tolist()

    # Ensure we don't drop newer columns; append any extras at the end.
    extra_cols = [c for c in full_scored_data.columns.tolist() if c not in desired_cols]
    final_cols = desired_cols + extra_cols

    if "article_type" not in full_scored_data.columns:
        full_scored_data["article_type"] = "regulatory_action"
    if "type_weight" not in full_scored_data.columns:
        full_scored_data["type_weight"] = full_scored_data["article_type"].map(
            {"regulatory_action": 1.0, "contextual": 0.2}
        ).fillna(1.0)
    if "impact_multiplier" not in full_scored_data.columns:
        full_scored_data["impact_multiplier"] = 1.0
    else:
        full_scored_data["impact_multiplier"] = full_scored_data["impact_multiplier"].fillna(1.0)

    clean_out = full_scored_data[full_scored_data["article_type"] == "regulatory_action"].copy()
    contextual_out = full_scored_data[full_scored_data["article_type"] == "contextual"].copy()

    clean_out = clean_out.reindex(columns=final_cols)
    contextual_out = contextual_out.reindex(columns=final_cols)

    clean_out.to_csv(clean_out_path, index=False)
    contextual_out.to_csv(contextual_out_path, index=False)
    
    # Build Multi-Horizon Daily Time Series Features (RSI EMAs)
    # Re-build time series from the full historical data to ensure correct rolling calculations
    daily_features, current_state = build_time_series_features(full_scored_data, current_state)
    
    ts_out_path = REG_MODEL_READY_DIR / "sentiment_features.csv"
    daily_features.to_csv(ts_out_path, index=True)
    
    print(f"\n✅ Created Document-Level Predictions at {raw_out_path}")
    print(f"✅ Generated Time-Series Features at {ts_out_path}")
    
    # Build Weekly Cumulative Regulatory Index (CRI)
    weekly_cri_df = build_weekly_cri_features(full_scored_data)
    if not weekly_cri_df.empty:
        weekly_out_path = REG_MODEL_READY_DIR / "weekly_cri.csv"
        weekly_cri_df.to_csv(weekly_out_path, index=False)
        print(f"✅ Generated Weekly Composite CRI at {weekly_out_path}")
    
    # Finally, Mark as Processed in Registry
    update_registry(new_docs)
    save_pipeline_state(current_state)

if __name__ == "__main__":
    main()