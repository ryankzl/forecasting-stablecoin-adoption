"""
Fetch HKMA (Hong Kong Monetary Authority) press releases via API.
Filter by crypto/stablecoin keywords; save to regulation_data/raw_data/hkma_press.csv.
API: https://api.hkma.gov.hk/public/press-releases (no key required).
URLs are managed in regulation_config.REG_SOURCES — edit there, not here.
"""
import os
import sys
import csv
import requests
from typing import List, Dict

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)

# UPDATED: Import using full module path
from regulation_data.regulation_config import (
    RAW_DATA_DIR,
    matches_regulation_keywords,
    get_source_url,
)

LANG = "en"
PAGE_SIZE = 100
REQUEST_TIMEOUT = 30


def fetch_hkma() -> List[Dict[str, str]]:
    base_url = get_source_url("HK", "HKMA")
    print(f"Fetching HKMA press releases from {base_url}...")
    
    rows = []
    offset = 0
    page_num = 1
    
    while True:
        print(f"  Fetching page {page_num} (offset {offset})...")
        params = {"lang": LANG, "offset": offset, "pagesize": PAGE_SIZE}
        
        try:
            r = requests.get(base_url, params=params, timeout=REQUEST_TIMEOUT)
            r.raise_for_status()
            data = r.json()
        except requests.RequestException as e:
            print(f"    HKMA API error: {e}")
            break
            
        result = data.get("result") or {}
        records = result.get("records") or result.get("data") or []
        
        if isinstance(records, dict):
            records = list(records.values()) if records else []
            
        for rec in records:
            if not isinstance(rec, dict):
                continue
                
            title = (rec.get("title") or rec.get("subject") or "").strip()
            desc = rec.get("summary") or rec.get("content") or ""
            
            if not matches_regulation_keywords(title) and not matches_regulation_keywords(desc):
                continue
                
            link = rec.get("link") or rec.get("url") or ""
            if not link.startswith("http") and link:
                link = "https://www.hkma.gov.hk" + (link if link.startswith("/") else "/" + link)
                
            date = (rec.get("date") or rec.get("release_date") or "")[:10]
            full_summary = (desc or title or "").strip()
            
            rows.append({
                "date": date,
                "title": title[:500] if title else "Untitled",
                "url": link,
                "source": "HKMA",
                "snippet": full_summary[:400],
                # CRITICAL CHANGE: Force empty to allow downstream scraper to fetch full text
                "full_text": "",
            })
            
        total = result.get("datasize") or result.get("total_count") or len(records)
        
        if not records or offset + len(records) >= total:
            break
            
        offset += PAGE_SIZE
        page_num += 1
        
    print(f"  Found {len(rows)} total relevant items.")
    return rows


def main():
    base = os.path.join(_root, str(RAW_DATA_DIR))
    os.makedirs(base, exist_ok=True)
    
    rows = fetch_hkma()
    out_path = os.path.join(base, "hkma_press.csv")
    cols = ["date", "title", "url", "source", "snippet", "full_text"]
    
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()