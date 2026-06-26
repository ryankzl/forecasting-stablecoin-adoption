"""
Fetch SFC Hong Kong (Securities and Futures Commission) press releases and
circulars via RSS.
Filter by crypto/stablecoin keywords; save to regulation_data/raw_data/sfc_press.csv.
URLs are managed in regulation_config.REG_SOURCES — edit there, not here.
"""
import os
import sys
import csv
from typing import List, Dict

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)

# UPDATED: Import using full module path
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
        
    print(f"Fetching {source_label} from {url}...")
    rows = []
    try:
        feed = feedparser.parse(url)
    except Exception as e:
        print(f"  Error fetching {source_label}: {e}")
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
            # CRITICAL CHANGE: Force empty to allow downstream scraper to fetch full text
            "full_text": "",
        })
        
    print(f"  Found {len(rows)} relevant items.")
    return rows


def fetch_sfc() -> List[Dict[str, str]]:
    rows = []
    # get_source_urls pulls both SFC_Press and SFC_Circulars automatically
    for url in get_source_urls("HK", "SFC"):
        label = "SFC Hong Kong Circulars" if "Circular" in url else "SFC Hong Kong"
        rows.extend(_fetch_feed(url, label))
    return rows


def main():
    if not feedparser:
        print("Install feedparser for RSS: pip install feedparser")
        return
        
    base = os.path.join(_root, str(RAW_DATA_DIR))
    os.makedirs(base, exist_ok=True)
    
    rows = fetch_sfc()
    out_path = os.path.join(base, "sfc_press.csv")
    cols = ["date", "title", "url", "source", "snippet", "full_text"]
    
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()