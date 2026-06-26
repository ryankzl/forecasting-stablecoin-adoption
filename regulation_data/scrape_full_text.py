"""
Scrape full text from URLs in the cleaned regulation_events.csv.
Fills in the 'full_text' column where it is missing or too short.
"""
import os
import sys
import re
import time
import csv
import requests
from typing import Optional

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)
from regulation_data.regulation_config import CLEAN_DATA_DIR # NEW: Pointing to clean dir

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None

REQUEST_TIMEOUT = 20
MAX_TEXT_LEN = 3000 
DELAY = 1.0 
SKIP_DOMAINS = {"reuters.com", "bloomberg.com", "ft.com"} # NEW: Added common paywalls

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

def _extract_text_from_html(html: str) -> str:
    if BeautifulSoup:
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        main = soup.find("main") or soup.find("article") or soup.find(class_=re.compile(r"content|body|main", re.I))
        target = main if main else soup.body if soup.body else soup
        text = target.get_text(separator=" ", strip=True)
    else:
        text = re.sub(r"<script[^>]*>.*?</script>", "", html, flags=re.DOTALL | re.I)
        text = re.sub(r"<style[^>]*>.*?</style>", "", text, flags=re.DOTALL | re.I)
        text = re.sub(r"<[^>]+>", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+", " ", text).strip()
    return text[:MAX_TEXT_LEN]

def _should_skip(url: str) -> bool:
    if not url or len(url) < 10:
        return True
    for d in SKIP_DOMAINS:
        if d in url:
            return True
    return False

def scrape_url(url: str) -> Optional[str]:
    if _should_skip(url):
        return None
    try:
        r = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT, allow_redirects=True)
        r.raise_for_status()
        ct = r.headers.get("content-type", "")
        if "html" not in ct and "text" not in ct:
            return None
        return _extract_text_from_html(r.text)
    except Exception:
        return None

def enrich_clean_events():
    # NEW: Operating on the master cleaned dataset
    base = os.path.join(_root, CLEAN_DATA_DIR)
    path = os.path.join(base, "regulation_events.csv")
    if not os.path.exists(path):
        print("regulation_events.csv not found. Run clean_regulation.py first.")
        return

    with open(path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if "full_text" not in fieldnames:
        fieldnames.append("full_text")

    scraped = 0
    skipped = 0
    for i, row in enumerate(rows):
        existing = (row.get("full_text") or "").strip()
        # Ensure we don't rescrape if we already have a healthy amount of text
        if existing and len(existing) > 100:
            skipped += 1
            continue
            
        url = row.get("url", "")
        text = scrape_url(url)
        
        if text and len(text) > 30:
            row["full_text"] = text
            scraped += 1
            print(f"  [{i+1}/{len(rows)}] Scraped {len(text)} chars from {url[:60]}...")
            time.sleep(DELAY)
        else:
            row["full_text"] = row.get("snippet", "")
            print(f"  [{i+1}/{len(rows)}] No text from {url[:60]}, using snippet")

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"Enriched regulation_events.csv: {scraped} newly scraped, {skipped} already had text.")

def main():
    print("Scraping missing full text for master regulation events...")
    enrich_clean_events()

if __name__ == "__main__":
    main()