"""
Fetch CFTC press releases and enforcement releases via RSS.
Filter by crypto/stablecoin keywords; save to regulation_data/raw_data/cftc_press.csv.
URLs are managed in regulation_config.REG_SOURCES — edit there, not here.
"""
import os
import sys
import csv
from typing import List, Dict

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)
from regulation_data.regulation_config import (
    RAW_DATA_DIR,
    matches_regulation_keywords,
    parse_date,
    get_source_url,
)

try:
    import feedparser
except ImportError:
    feedparser = None


def _fetch_feed(url: str, source_label: str) -> List[Dict[str, str]]:
    if not feedparser:
        return []
        
    rows = []
    try:
        feed = feedparser.parse(url)
    except Exception as e:
        print(f"Error fetching {url}: {e}")
        return []
        
    for e in feed.get("entries", []):
        title = (e.get("title") or "").strip()
        desc = (e.get("summary") or e.get("description") or "").strip()
        
        if not matches_regulation_keywords(title) and not matches_regulation_keywords(desc):
            continue
            
        rows.append({
            "date": parse_date(e),
            "title": title[:500],
            "url": e.get("link") or "",
            "source": source_label,
            "snippet": (desc or title)[:400],
            # CRITICAL CHANGE: Leave full_text empty to trigger the scraper later
            "full_text": "",
        })
    return rows


def fetch_cftc() -> List[Dict[str, str]]:
    rows = []
    
    press_url = get_source_url("US", "CFTC_Press")
    print(f"Fetching CFTC Press from {press_url}...")
    press_rows = _fetch_feed(press_url, "CFTC")
    print(f"  Found {len(press_rows)} relevant items.")
    rows.extend(press_rows)
    
    enf_url = get_source_url("US", "CFTC_Enforcement")
    print(f"Fetching CFTC Enforcement from {enf_url}...")
    enf_rows = _fetch_feed(enf_url, "CFTC Enforcement")
    print(f"  Found {len(enf_rows)} relevant items.")
    rows.extend(enf_rows)
    
    return rows


def main():
    if not feedparser:
        print("Install feedparser for RSS: pip install feedparser")
        return
        
    base = os.path.join(_root, RAW_DATA_DIR)
    os.makedirs(base, exist_ok=True)
    
    rows = fetch_cftc()
    out_path = os.path.join(base, "cftc_press.csv")
    cols = ["date", "title", "url", "source", "snippet", "full_text"]
    
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()