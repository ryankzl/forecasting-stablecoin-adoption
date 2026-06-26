"""
Fetch Bank of England news, publications, and speeches via RSS.
Filter by crypto/stablecoin keywords; save to regulation_data/raw_data/boe_press.csv.
"""
import os
import sys
import csv
from typing import List, Dict

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)

# UPDATED: Changed get_source_url to get_source_urls (plural) and fixed import path
from regulation_data.regulation_config import (
    RAW_DATA_DIR,
    matches_regulation_keywords,
    parse_date,
    get_source_urls, 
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
            # CRITICAL CHANGE: Leave full_text empty to trigger the scraper.
            "full_text": "",
        })
    return rows


def fetch_boe() -> List[Dict[str, str]]:
    rows = []
    # CRITICAL FIX: Use get_source_urls (plural) to grab News, Publications, and Speeches.
    for url in get_source_urls("UK", "BoE"):
        print(f"Fetching Bank of England from {url}...")
        new_rows = _fetch_feed(url, "Bank of England")
        print(f"  Found {len(new_rows)} relevant items.")
        rows.extend(new_rows)
    return rows


def main():
    if not feedparser:
        print("Install feedparser for RSS: pip install feedparser")
        return
        
    base = os.path.join(_root, str(RAW_DATA_DIR))
    os.makedirs(base, exist_ok=True)
    
    rows = fetch_boe()
    out_path = os.path.join(base, "boe_press.csv")
    cols = ["date", "title", "url", "source", "snippet", "full_text"]
    
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()