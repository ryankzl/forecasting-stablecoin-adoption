"""
Fetch US Federal Register documents (proposed/final rules, notices) via API.
Searches for crypto/stablecoin keywords from 2015; saves to regulation_data/raw_data/federal_register.csv.
API: https://www.federalregister.gov/api/v1/documents (no key required).
"""
import os
import sys
import csv
import time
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

BASE_URL = get_source_url("US", "FederalRegister")
PER_PAGE = 100
START_DATE = "2015-01-01"
REQUEST_TIMEOUT = 30
MAX_PAGES_PER_TERM = 5

SEARCH_TERMS = [
    "stablecoin", "cryptocurrency", "digital asset", "virtual currency", "blockchain"
]


def _fetch_page(term: str, page: int) -> dict:
    params = {
        "conditions[term]": term,
        "conditions[publication_date][gte]": START_DATE,
        "per_page": PER_PAGE,
        "page": page,
        "order": "newest",
    }
    r = requests.get(BASE_URL, params=params, timeout=REQUEST_TIMEOUT)
    r.raise_for_status()
    return r.json()


def fetch_federal_register() -> List[Dict[str, str]]:
    seen_urls = set()
    rows = []
    
    print(f"Fetching Federal Register API for {len(SEARCH_TERMS)} search terms...")
    
    for term in SEARCH_TERMS:
        print(f"  Searching term: '{term}'")
        term_count = 0
        
        for page in range(1, MAX_PAGES_PER_TERM + 1):
            try:
                data = _fetch_page(term, page)
            except requests.RequestException as e:
                print(f"    Federal Register API error ({term} p{page}): {e}")
                break
                
            results = data.get("results") or []
            
            for doc in results:
                url = doc.get("html_url") or doc.get("document_number", "")
                if url and url in seen_urls:
                    continue
                    
                title = (doc.get("title") or "")[:500]
                abstract = (doc.get("abstract") or "").strip()
                
                # Secondary filter to ensure our specific regulation keywords exist
                if not matches_regulation_keywords(title) and not matches_regulation_keywords(abstract):
                    continue
                    
                if url:
                    seen_urls.add(url)
                    
                pub = (doc.get("publication_date") or "")[:10]
                agencies = doc.get("agencies") or []
                agency_names = [a.get("name", "") for a in agencies if isinstance(a, dict)]
                agency_str = "; ".join(agency_names)[:200] if agency_names else "Federal Register"
                
                rows.append({
                    "date": pub,
                    "title": title or "Untitled",
                    "url": url or "",
                    "source": "Federal Register",
                    "snippet": abstract[:400] if abstract else title[:400],
                    # CRITICAL CHANGE: Force empty to allow downstream scraper to fetch full text
                    "full_text": "",
                    "document_type": doc.get("document_type") or "",
                    "agency": agency_str,
                })
                term_count += 1
                
            if len(results) < PER_PAGE:
                break
            time.sleep(0.2)
            
        print(f"    Found {term_count} unique matching documents for '{term}'.")
        
    return rows


def main():
    base = os.path.join(_root, str(RAW_DATA_DIR))
    os.makedirs(base, exist_ok=True)
    
    rows = fetch_federal_register()
    out_path = os.path.join(base, "federal_register.csv")
    cols = ["date", "title", "url", "source", "snippet", "full_text", "document_type", "agency"]
    
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()