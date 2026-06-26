"""
Clean regulation data: normalize dates and column names, dynamically merge all raw CSVs
into regulation_data/clean_data/regulation_events.csv.

How to run:
    python regulation_data/clean_regulation.py

Pipeline role:
- Takes heterogeneous raw fetch outputs and maps them to one canonical schema.
- Applies quality gates before scoring to reduce false signal from scrape artifacts.

Why these quality filters exist:
- Minimum length (150 chars): removes paywall/login stubs and tiny fragments.
- Paywall regex: blocks boilerplate pages that are not article content.
- Fuzzy title dedup (0.85): removes syndicated near-duplicates while preserving
  distinct enforcement actions with similar syntax.
"""
import os
import sys
import math
import glob
import pandas as pd
from typing import List, Dict, Any

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)
from regulation_data.regulation_config import RAW_DATA_DIR, CLEAN_DATA_DIR, REG_SOURCES

def _safe_str(val, fallback: str = "") -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return fallback
    s = str(val).strip()
    return s if s else fallback

def _normalize_date(series: pd.Series) -> pd.Series:
    out = pd.to_datetime(series, errors="coerce")
    return out.dt.strftime("%Y-%m-%d").fillna("")

# NEW: Helper to dynamically infer region/jurisdiction from filename using REG_SOURCES
def _infer_geo_metadata(filename: str) -> Dict[str, str]:
    base_name = filename.lower().replace(".csv", "").replace("_press", "").replace("_news", "")
    for region, name, _, _ in REG_SOURCES:
        if name.lower() in base_name:
            # Map specific jurisdictions to broader regions if needed, or use region directly
            return {"jurisdiction": name, "region": region}
    return {"jurisdiction": "Global", "region": "Unknown"}

def _process_generic_csv(path: str) -> List[Dict[str, Any]]:
    # NEW: Generic processor that maps whatever columns exist to the standard schema
    df = pd.DataFrame()
    try:
        df = pd.read_csv(path, encoding="utf-8")
    except Exception as e:
        print(f"Error reading {path}: {e}")
        return []

    if df.empty:
        return []

    filename = os.path.basename(path)
    geo_data = _infer_geo_metadata(filename)
    
    # Handle specific date columns if generic 'date' is missing
    if "date" not in df.columns:
        if "last_action_date" in df.columns:
            last_action = _normalize_date(df.get("last_action_date", pd.Series()))
            introduced = _normalize_date(df.get("introduced_date", pd.Series()))
            df["date"] = last_action.where(last_action != "", introduced)
        else:
            df["date"] = ""
            
    df["date"] = _normalize_date(df["date"])

    rows = []
    for _, r in df.iterrows():
        # Dynamically map titles and full text based on common column names
        title = _safe_str(r.get("title", r.get("case_name", "")))
        snippet = _safe_str(r.get("summary_snippet", r.get("snippet", "")))
        full_text = _safe_str(r.get("full_text"), snippet)
        
        rows.append({
            "date": r.get("date", ""),
            "type": r.get("type", "regulatory_event"), # Default fallback
            "source": r.get("source", r.get("chamber", geo_data["jurisdiction"])),
            "title": title,
            "url": r.get("url", ""),
            "snippet": snippet,
            "full_text": full_text,
            "status_bucket": r.get("status_bucket", ""),
            "bill_id": r.get("bill_id", ""),
            "jurisdiction": r.get("jurisdiction", geo_data["jurisdiction"]),
            "region": r.get("region", geo_data["region"]),
        })
    return rows

def clean_regulation() -> None:
    base = os.path.join(_root, RAW_DATA_DIR)
    out_dir = os.path.join(_root, CLEAN_DATA_DIR)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "regulation_events.csv")

    all_rows: List[Dict[str, Any]] = []
    
    csv_files = glob.glob(os.path.join(base, "*.csv"))
    for file_path in csv_files:
        print(f"Processing {os.path.basename(file_path)}...")
        all_rows.extend(_process_generic_csv(file_path))

    cols = ["date", "type", "source", "title", "url", "snippet", "full_text", "status_bucket", "bill_id", "jurisdiction", "region"]
    df = pd.DataFrame(all_rows, columns=cols)
    df = df.sort_values(["date", "type", "source"], na_position="last").reset_index(drop=True)
    
    # Drop complete duplicates based on URL and title
    df = df.drop_duplicates(subset=["url", "title"], keep="first")
    
    # ---------------------------------------------------------
    # NEW: Content Quality Filters
    # ---------------------------------------------------------
    # 1. Minimum Length Filter.
    #    Threshold is set to keep substantive regulatory sentences while dropping
    #    common scrape artifacts (cookie walls, paywall bounce pages, empty stubs).
    # Fill NA to prevent .str.len() from turning into NaN and dropping silently
    df['text_len'] = df["full_text"].fillna("").str.len()
    df = df[df['text_len'] >= 150]
    df = df.drop(columns=['text_len'])
    
    # 2. Paywall & Login RegEx Blocking
    # Avoid scoring paywall bounce pages that lack actual article content
    paywall_pattern = r"(please log in|subscribe to read|to continue reading|premium content|access this article|log in to continue|create an account to read)"
    df = df[~df["full_text"].str.contains(paywall_pattern, case=False, na=False)]
    
    # 3. Fuzzy Deduplication (Same-Story Matching within Batch)
    # Because journalists cover the exact same event with slightly tweaked titles
    import difflib
    print("Running difflib fuzzy deduplication on article titles...")
    
    seen_titles = []
    keep_indices = []
    for idx, row in df.iterrows():
        title = str(row['title']).strip()
        if not title:
            continue
            
        # Check against already seen titles with an 85% similarity threshold.
        # Lower thresholds collapse distinct stories; higher thresholds miss
        # syndicated rewrites with trivial editorial changes.
        matches = difflib.get_close_matches(title, seen_titles, n=1, cutoff=0.85)
        if matches:
            # It's a duplicate of something we already kept earlier in the timeline
            continue
        else:
            seen_titles.append(title)
            keep_indices.append(idx)
            
    df = df.loc[keep_indices]
    df = df.reset_index(drop=True)
    
    # CRITICAL FIX: Drop rows where the date is empty or invalid
    df = df[df["date"].astype(str).str.strip() != ""]
    df = df.dropna(subset=["date"])
    
    df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Saved {len(df)} unique events to {out_path}")
if __name__ == "__main__":
    clean_regulation()