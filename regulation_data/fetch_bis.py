"""
Fetch BIS (Bank for International Settlements) press releases and research
publications via RSS.
Filter by crypto/stablecoin keywords; save to regulation_data/raw_data/bis_press.csv.
"""
import os
import sys
import csv
from typing import List, Dict

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)

# UPDATED: Use full path import to prevent ModuleNotFoundError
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
        # feedparser.parse performs the network request
        feed = feedparser.parse(url)
    except Exception as e:
        print(f"Error fetching {url}: {e}")
        return []

    for e in feed.get("entries", []):
        title = (e.get("title") or "").strip()
        desc = (e.get("summary") or e.get("description") or "").strip()
        
        # Keyword filter
        if not matches_regulation_keywords(title) and not matches_regulation_keywords(desc):
            continue

        rows.append({
            "date": parse_date(e),
            "title": title[:500],
            "url": e.get("link") or "",
            "source": source_label,
            "snippet": (desc or title)[:400],
            # CRITICAL CHANGE: Leave full_text empty to trigger the scraper.
            # If we put the snippet here, scrape_full_text.py will skip this URL!
            "full_text": "" 
        })
    return rows


def fetch_bis() -> List[Dict[str, str]]:
    rows = []
    # get_source_urls("Global", "BIS") handles both "BIS_Press" and "BIS_Research"
    # because they both start with "BIS"
    for url in get_source_urls("Global", "BIS"):
        label = "BIS Research" if "fsi_publs" in url else "BIS"
        print(f"Fetching {label} from {url}...")
        new_rows = _fetch_feed(url, label)
        print(f"  Found {len(new_rows)} relevant items.")
        rows.extend(new_rows)
    return rows


def main():
    if not feedparser:
        print("Install feedparser for RSS: pip install feedparser")
        return
        
    base = os.path.join(_root, str(RAW_DATA_DIR))
    os.makedirs(base, exist_ok=True)
    
    rows = fetch_bis()
    out_path = os.path.join(base, "bis_press.csv")
    cols = ["date", "title", "url", "source", "snippet", "full_text"]
    
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()