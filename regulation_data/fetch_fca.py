"""
Fetch FCA UK (Financial Conduct Authority) news via RSS.
Filter by crypto/stablecoin keywords; save to regulation_data/raw_data/fca_press.csv.
"""
import os
import sys
import csv
from typing import List, Dict

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)

# UPDATED: Import using full module path, and swap to get_source_urls (plural)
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


def fetch_fca() -> List[Dict[str, str]]:
    if not feedparser:
        print("Install feedparser for RSS: pip install feedparser")
        return []
        
    seen_urls = set()
    rows = []
    
    # CRITICAL FIX: Use get_source_urls with the prefix "FCA"
    urls_to_try = get_source_urls("UK", "FCA")
    print(f"Found {len(urls_to_try)} FCA feed URLs to try...")
    
    # Try each FCA URL in order; stop at the first one that returns entries
    for url in urls_to_try:
        print(f"Trying feed: {url}")
        try:
            feed = feedparser.parse(url)
        except Exception as e:
            print(f"  Error fetching {url}: {e}")
            continue
            
        if not feed.get("entries"):
            print("  No entries found, trying next feed...")
            continue
            
        for e in feed.get("entries", []):
            link = e.get("link") or ""
            if link and link in seen_urls:
                continue
                
            title = (e.get("title") or "").strip()
            desc = (e.get("summary") or e.get("description") or "").strip()
            
            if not matches_regulation_keywords(title) and not matches_regulation_keywords(desc):
                continue
                
            if link:
                seen_urls.add(link)
                
            rows.append({
                "date": parse_date(e),
                "title": title[:500],
                "url": link,
                "source": "FCA UK",
                "snippet": (desc or title)[:400],
                # CRITICAL CHANGE: Force empty to allow downstream scraper to fetch full text
                "full_text": "",
            })
            
        print(f"  Success! Found {len(rows)} relevant items. Skipping fallback feeds.")
        break  # Stop after first URL that works and has entries
        
    return rows


def main():
    if not feedparser:
        print("Install feedparser for RSS: pip install feedparser")
        return
        
    base = os.path.join(_root, str(RAW_DATA_DIR))
    os.makedirs(base, exist_ok=True)
    
    rows = fetch_fca()
    out_path = os.path.join(base, "fca_press.csv")
    cols = ["date", "title", "url", "source", "snippet", "full_text"]
    
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()