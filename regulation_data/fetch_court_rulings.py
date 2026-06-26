"""
Fetch court rulings: SEC litigation releases (RSS) and CourtListener opinions (API).
Filter by crypto/stablecoin keywords; save to regulation_data/raw_data/.
Requires COURTLISTENER_TOKEN in environment for CourtListener.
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
    REGULATION_KEYWORDS,
    RAW_DATA_DIR,
    COURTLISTENER_TOKEN,
    matches_regulation_keywords,
    parse_date,
    get_source_url,
)

try:
    import feedparser
except ImportError:
    feedparser = None


def fetch_sec_litigation() -> List[Dict[str, str]]:
    if not feedparser:
        print("Install feedparser for RSS: pip install feedparser")
        return []
        
    url = get_source_url("US", "SEC_Litigation")
    print(f"Fetching SEC Litigation from {url}...")
    try:
        feed = feedparser.parse(url)
    except Exception as e:
        print(f"Error fetching SEC Litigation: {e}")
        return []
        
    rows = []
    for e in feed.get("entries", []):
        title = (e.get("title") or "").strip()
        desc = (e.get("summary") or e.get("description") or "").strip()
        
        if not matches_regulation_keywords(title) and not matches_regulation_keywords(desc):
            continue
            
        rows.append({
            "date": parse_date(e),
            "title": title[:500],
            "url": e.get("link") or "",
            "source": "SEC litigation",
            "snippet": (desc or title)[:400],
            # CRITICAL CHANGE: Force empty to allow downstream scraper to fetch full text
            "full_text": "",
        })
    print(f"  Found {len(rows)} relevant items.")
    return rows


def fetch_courtlistener() -> List[Dict[str, str]]:
    if not COURTLISTENER_TOKEN:
        print("COURTLISTENER_TOKEN not set; skipping CourtListener.")
        return []
        
    base_url = get_source_url("US", "CourtListener")
    print(f"Fetching CourtListener opinions from {base_url}...")
    
    # Take a subset of keywords for API query limit safety, wrapping in quotes for exact match
    query = " OR ".join(f'"{kw}"' for kw in REGULATION_KEYWORDS[:6])
    params = {"q": query, "type": "o", "court": ""}
    headers = {"Authorization": f"Token {COURTLISTENER_TOKEN}"}
    rows = []
    
    try:
        r = requests.get(base_url, params=params, headers=headers, timeout=30)
        if r.status_code == 401:
            print("CourtListener returned 401; check COURTLISTENER_TOKEN.")
            return []
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        print(f"CourtListener fetch failed: {e}")
        return []
        
    results = data.get("results") or data.get("hits") or []
    if isinstance(results, dict):
        results = results.get("hits") or []
        
    for hit in results[:100]:
        case_name = hit.get("caseName") or hit.get("case_name") or hit.get("title") or ""
        court = hit.get("court") or hit.get("court_id") or ""
        if isinstance(court, dict):
            court = court.get("name") or court.get("short_name") or ""
            
        date = hit.get("dateFiled") or hit.get("date_filed") or hit.get("date") or ""
        if date and len(str(date)) > 10:
            date = str(date)[:10]
            
        url = hit.get("absolute_url") or hit.get("url") or ""
        if url and not url.startswith("http"):
            url = "https://www.courtlistener.com" + (url if url.startswith("/") else "/" + url)
            
        full_snippet = hit.get("snippet") or hit.get("plain_text") or case_name
        rows.append({
            "date": str(date)[:10] if date else "",
            "case_name": case_name[:500],
            "court": str(court)[:200],
            "snippet": full_snippet[:400],
            # CRITICAL CHANGE: Force empty to allow downstream scraper to fetch full text
            "full_text": "",
            "url": url,
            "source": "CourtListener",
        })
        
    print(f"  Found {len(rows)} relevant items.")
    return rows


def main():
    base = os.path.join(_root, str(RAW_DATA_DIR))
    os.makedirs(base, exist_ok=True)
    
    sec_rows = fetch_sec_litigation()
    sec_path = os.path.join(base, "sec_litigation.csv")
    sec_cols = ["date", "title", "url", "source", "snippet", "full_text"]
    with open(sec_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sec_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(sec_rows)
    print(f"Saved {len(sec_rows)} rows to {sec_path}")

    cl_rows = fetch_courtlistener()
    cl_path = os.path.join(base, "courtlistener_opinions.csv")
    cl_cols = ["date", "case_name", "court", "snippet", "full_text", "url", "source"]
    with open(cl_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cl_cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(cl_rows)
    print(f"Saved {len(cl_rows)} rows to {cl_path}")


if __name__ == "__main__":
    main()