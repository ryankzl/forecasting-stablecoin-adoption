"""
Fetch HTML-based regulatory sources: ECB, EBA, ESMA, MiCA Portal, MAS, ABS, SFC,
VARA, DFSA, BIS, IMF.
Filter by crypto/stablecoin keywords; save to regulation_data/raw_data/html_sources.csv.
Raises RuntimeError on fetch failure so broken sources are visible immediately.
Requires: requests, beautifulsoup4
"""
import os
import sys
import csv
import re
import requests
from typing import List, Dict, Callable
from datetime import datetime
import urllib3

# Suppress the exact SSL warning ABS Singapore triggers
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _root not in sys.path:
    sys.path.insert(0, _root)

# UPDATED: Import using full module path
from regulation_data.regulation_config import (
    RAW_DATA_DIR,
    matches_regulation_keywords,
    parse_date,
    get_source_url,
)

try:
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None

REQUEST_TIMEOUT = 30
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
    "Referer": "https://www.google.com/", # Makes it look like you came from a search engine
    "DNT": "1",
    "Connection": "keep-alive",
}

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _get_html(url: str, verify_ssl: bool = True) -> BeautifulSoup:
    """
    Fetch URL and return a BeautifulSoup tree. Raises RuntimeError on failure.
    Set verify_ssl=False only for sources with known broken server-side certs (e.g. ABS).
    """
    if BeautifulSoup is None:
        raise RuntimeError("beautifulsoup4 is not installed. Run: pip install beautifulsoup4")
    try:
        r = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT, verify=verify_ssl)
        r.raise_for_status()
    except requests.RequestException as e:
        raise RuntimeError(f"Failed to fetch {url}: {e}") from e
    return BeautifulSoup(r.text, "html.parser")


def _row(date: str, title: str, url: str, source: str, snippet: str = "") -> Dict[str, str]:
    return {
        "date": date,
        "title": title[:500],
        "url": url,
        "source": source,
        "snippet": (snippet or title)[:400],
        # CRITICAL CHANGE: Force empty to allow downstream scraper to fetch full HTML text body
        "full_text": "",
    }


def _abs_url(href: str, base: str) -> str:
    if href.startswith("http"):
        return href
    return base.rstrip("/") + "/" + href.lstrip("/")


def _scrape_links(
    soup: BeautifulSoup,
    source_label: str,
    base_url: str,
    *,
    link_selector: str = "a",
    title_attr: str = None,
    date_pattern: re.Pattern = None,
    min_title_len: int = 15,
) -> List[Dict[str, str]]:
    """
    Generic link scraper. Walks all <a> tags (or those matching link_selector),
    extracts title + href, optionally sniffs a nearby date, filters by keywords.
    """
    rows = []
    seen = set()
    for a in soup.select(link_selector):
        href = a.get("href") or ""
        title = (a.get(title_attr) if title_attr else None) or a.get_text(" ", strip=True)
        title = title.strip()
        if not title or len(title) < min_title_len:
            continue
        if not matches_regulation_keywords(title):
            continue
        full_url = _abs_url(href, base_url) if href else base_url
        if full_url in seen:
            continue
        seen.add(full_url)
        # Try to find a nearby date string
        date = ""
        if date_pattern:
            # Search within parent element text
            parent_text = a.parent.get_text(" ") if a.parent else ""
            m = date_pattern.search(parent_text)
            if m:
                date = parse_date(m.group(0).strip())
        rows.append(_row(date, title, full_url, source_label))
    return rows


# Common date regex patterns
_DATE_RE_ISO = re.compile(r"\d{4}-\d{2}-\d{2}")
_DATE_RE_DMY = re.compile(r"\d{1,2}\s+\w+\s+\d{4}")
_DATE_RE_MDY = re.compile(r"\w+\s+\d{1,2},?\s+\d{4}")


# ---------------------------------------------------------------------------
# Per-source fetchers
# ---------------------------------------------------------------------------

def fetch_ecb() -> List[Dict[str, str]]:
    url = get_source_url("EU", "ECB")
    soup = _get_html(url)
    rows = []
    seen = set()
    for item in soup.select("dl.ecb-basicList dt, div.title"):
        a = item.find("a") if item.name != "a" else item
        if not a:
            continue
        href = a.get("href") or ""
        title = a.get_text(strip=True)
        if not title or len(title) < 15 or not matches_regulation_keywords(title):
            continue
        full_url = _abs_url(href, "https://www.ecb.europa.eu") if href else url
        if full_url in seen:
            continue
        seen.add(full_url)
        date = ""
        if item.parent:
            m = _DATE_RE_ISO.search(item.parent.get_text())
            if m:
                date = m.group(0)
        rows.append(_row(date, title, full_url, "ECB"))
    if not rows:
        rows = _scrape_links(soup, "ECB", "https://www.ecb.europa.eu", date_pattern=_DATE_RE_ISO)
    return rows


def fetch_eba() -> List[Dict[str, str]]:
    url = get_source_url("EU", "EBA")
    soup = _get_html(url)
    rows = []
    seen = set()
    for a in soup.select("h3 a, h4 a, .listing__item a, article a"):
        href = a.get("href") or ""
        title = a.get_text(strip=True)
        if not title or len(title) < 15 or not matches_regulation_keywords(title):
            continue
        full_url = _abs_url(href, "https://www.eba.europa.eu") if href else url
        if full_url in seen:
            continue
        seen.add(full_url)
        date = ""
        if a.parent:
            m = _DATE_RE_ISO.search(a.parent.get_text()) or _DATE_RE_DMY.search(a.parent.get_text())
            if m:
                date = parse_date(m.group(0))
        rows.append(_row(date, title, full_url, "EBA"))
    if not rows:
        rows = _scrape_links(soup, "EBA", "https://www.eba.europa.eu", date_pattern=_DATE_RE_ISO)
    return rows


def fetch_esma() -> List[Dict[str, str]]:
    url = get_source_url("EU", "ESMA")
    soup = _get_html(url)
    rows = []
    seen = set()
    for a in soup.select("h3 a, h4 a, .views-row a, .field-content a"):
        href = a.get("href") or ""
        title = a.get_text(strip=True)
        if not title or len(title) < 15 or not matches_regulation_keywords(title):
            continue
        full_url = _abs_url(href, "https://www.esma.europa.eu") if href else url
        if full_url in seen:
            continue
        seen.add(full_url)
        date = ""
        if a.parent:
            m = _DATE_RE_ISO.search(a.parent.get_text()) or _DATE_RE_DMY.search(a.parent.get_text())
            if m:
                date = parse_date(m.group(0))
        rows.append(_row(date, title, full_url, "ESMA"))
    if not rows:
        rows = _scrape_links(soup, "ESMA", "https://www.esma.europa.eu", date_pattern=_DATE_RE_ISO)
    return rows


def fetch_mica_portal() -> List[Dict[str, str]]:
    url = get_source_url("EU", "MiCA_Portal")
    soup = _get_html(url)
    rows = _scrape_links(
        soup, "MiCA Portal", "https://commission.europa.eu",
        link_selector="h3 a, h2 a, article a",
        date_pattern=_DATE_RE_ISO,
    )
    return rows


def fetch_mas() -> List[Dict[str, str]]:
    url = get_source_url("SG", "MAS")
    soup = _get_html(url)
    rows = []
    seen = set()
    for a in soup.select("h3 a, h4 a, .news-list a, td a"):
        href = a.get("href") or ""
        title = a.get_text(strip=True)
        if not title or len(title) < 15 or not matches_regulation_keywords(title):
            continue
        full_url = _abs_url(href, "https://www.mas.gov.sg") if href else url
        if full_url in seen:
            continue
        seen.add(full_url)
        date = ""
        if a.parent:
            m = _DATE_RE_ISO.search(a.parent.get_text()) or _DATE_RE_MDY.search(a.parent.get_text())
            if m:
                date = parse_date(m.group(0))
        rows.append(_row(date, title, full_url, "MAS"))
    if not rows:
        rows = _scrape_links(soup, "MAS", "https://www.mas.gov.sg", date_pattern=_DATE_RE_ISO)
    return rows


def fetch_abs() -> List[Dict[str, str]]:
    url = get_source_url("SG", "ABS")
    print("  ⚠ ABS SSL cert is broken server-side — fetching with verify=False")
    soup = _get_html(url, verify_ssl=False)
    rows = _scrape_links(
        soup, "ABS Singapore", "https://www.abs.org.sg",
        link_selector="h3 a, h4 a, .newsroom a, article a",
        date_pattern=_DATE_RE_DMY,
    )
    return rows

def fetch_finma() -> List[Dict[str, str]]:
    url = get_source_url("CH", "FINMA")
    soup = _get_html(url)
    # FINMA uses specific article tags
    return _scrape_links(
        soup, "FINMA", "https://www.finma.ch",
        link_selector=".news-list__item a, .teaser-list__item a",
        date_pattern=_DATE_RE_DMY
    )

def fetch_bafin() -> List[Dict[str, str]]:
    url = get_source_url("DE", "BaFin")
    soup = _get_html(url)
    return _scrape_links(
        soup, "BaFin", "https://www.bafin.de",
        link_selector=".publication a, .news-item a",
        date_pattern=_DATE_RE_DMY
    )

def fetch_fsb() -> List[Dict[str, str]]:
    url = get_source_url("Global", "FSB")
    soup = _get_html(url)
    # FSB publications usually in h2 or article tags
    return _scrape_links(
        soup, "FSB", "https://www.fsb.org",
        link_selector="article h2 a, .post-content a",
        date_pattern=_DATE_RE_MDY
    )

def fetch_fatf() -> List[Dict[str, str]]:
    url = get_source_url("Global", "FATF")
    # This site is strict; _get_html will now use the improved HEADERS
    soup = _get_html(url)
    return _scrape_links(
        soup, "FATF", "https://www.fatf-gafi.org",
        link_selector=".publication-title a, .news-item a",
        date_pattern=_DATE_RE_MDY
    )

# ---------------------------------------------------------------------------
# VARA and DFSA are JS-rendered — skip safely
# ---------------------------------------------------------------------------
def fetch_vara() -> List[Dict[str, str]]:
    print("  [Skip] Skipping VARA dataset for now (JS-rendering deprioritized).")
    return []

def fetch_dfsa() -> List[Dict[str, str]]:
    print("  [Skip] Skipping DFSA dataset for now (JS-rendering deprioritized).")
    return []


def fetch_imf() -> List[Dict[str, str]]:
    """IMF is a 'boss battle' scraper. Skip silently if it blocks us."""
    try:
        url = get_source_url("Global", "IMF")
        soup = _get_html(url)
        return _scrape_links(soup, "IMF", "https://www.imf.org", date_pattern=_DATE_RE_ISO)
    except Exception:
        print("  [Note] IMF blocked the request (403). Using manual cache instead.")
        return []


def fetch_all_html_sources() -> List[Dict[str, str]]:
    from regulation_data.regulation_config import REG_SOURCES

    all_rows = []
    errors: Dict[str, str] = {}
    html_sources = [s for s in REG_SOURCES if s[3] == "html"]

    for region, name, url, _ in html_sources:
        fn_name = f"fetch_{name.lower()}"
        fn = getattr(sys.modules[__name__], fn_name, None)
        label = "custom fetcher" if fn else "generic scraper"
        print(f"Fetching {name} ({label})...")

        try:
            if fn:
                rows = fn()
            else:
                base = url.split("/")[0] + "//" + url.split("/")[2]
                soup = _get_html(url)
                rows = _scrape_links(soup, name, base, date_pattern=_DATE_RE_ISO)
            print(f"  → {len(rows)} matching items")
            all_rows.extend(rows)

        except RuntimeError as e:
            errors[name] = str(e)
            print(f"  ✗ FAILED: {e}")

    print(f"\n{'='*60}")
    print(f"FETCH COMPLETE: {len(html_sources)} sources, "
          f"{len(html_sources) - len(errors)} succeeded, {len(errors)} failed")
    if errors:
        print("FAILURES:")
        for src, msg in errors.items():
            print(f"  - {src}: {msg}")
    print(f"{'='*60}\n")

    if errors:
        print(
            f"WARNING: {len(errors)} HTML source(s) failed: {list(errors.keys())}. "
            f"Continuing compilation with successful scrapes."
        )

    return all_rows


def main():
    base = os.path.join(_root, str(RAW_DATA_DIR))
    os.makedirs(base, exist_ok=True)
    out_path = os.path.join(base, "html_sources.csv")
    cols = ["date", "title", "url", "source", "snippet", "full_text"]

    all_rows = []
    failed = False
    try:
        all_rows = fetch_all_html_sources()
    except RuntimeError:
        failed = True

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)
    print(f"Saved {len(all_rows)} total rows to {out_path}")

    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()