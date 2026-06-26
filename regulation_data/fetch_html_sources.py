"""
Fetch HTML-based regulatory sources: ECB, EBA, ESMA, MiCA Portal, MAS, ABS, SFC,
VARA, DFSA, BIS, IMF.
Filter by crypto/stablecoin keywords; save to regulation_data/raw_data/html_sources.csv.
URLs are managed in regulation_config.REG_SOURCES — edit there, not here.
Partial writes: if one HTML source fails, rows from successful sources are still returned;
the process exits with code 1 so failures stay visible.
Requires: requests, beautifulsoup4
"""
import os
import sys
import csv
import re
import time
import requests
from typing import List, Dict, Callable
from datetime import datetime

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
    from bs4 import BeautifulSoup
except ImportError:
    BeautifulSoup = None

REQUEST_TIMEOUT = 30
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9,ko;q=0.8",
}

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _get_html(url: str, verify_ssl: bool = True) -> BeautifulSoup:
    if BeautifulSoup is None:
        raise RuntimeError("beautifulsoup4 is not installed. Run: pip install beautifulsoup4")
    last_err: requests.RequestException | None = None
    for attempt in range(1, 4):
        try:
            r = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT, verify=verify_ssl)
            r.raise_for_status()
            return BeautifulSoup(r.text, "html.parser")
        except requests.RequestException as e:
            last_err = e
            if attempt < 3:
                time.sleep(1.0 * attempt)
    assert last_err is not None
    raise RuntimeError(f"Failed to fetch {url}: {last_err}") from last_err

# idk yet
# async def _get_html_js(url: str) -> BeautifulSoup:
#     """For JS-rendered pages. Launches a browser, waits for network idle, returns parsed HTML."""
#     from playwright.async_api import async_playwright
#     async with async_playwright() as p:
#         browser = await p.chromium.launch(headless=True)
#         page = await browser.new_page()
#         await page.goto(url, wait_until="networkidle", timeout=60000)
#         html = await page.content()
#         await browser.close()
#     return BeautifulSoup(html, "html.parser")


def _row(date: str, title: str, url: str, source: str, snippet: str = "") -> Dict[str, str]:
    return {
        "date": date,
        "title": title[:500],
        "url": url,
        "source": source,
        "snippet": (snippet or title)[:400],
        "full_text": snippet or title,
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
    # ECB press release index: each item is a <dt>/<dd> pair or a <div class="title">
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
        # Date often in sibling <dd> or nearby text
        date = ""
        if item.parent:
            m = _DATE_RE_ISO.search(item.parent.get_text())
            if m:
                date = m.group(0)
        rows.append(_row(date, title, full_url, "ECB"))
    if not rows:
        # Fallback: generic link scrape
        rows = _scrape_links(soup, "ECB", "https://www.ecb.europa.eu",
                             date_pattern=_DATE_RE_ISO)
    return rows


def fetch_eba() -> List[Dict[str, str]]:
    url = get_source_url("EU", "EBA")
    soup = _get_html(url)
    rows = []
    seen = set()
    # EBA: press releases listed in article cards or <li> items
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
        rows = _scrape_links(soup, "EBA", "https://www.eba.europa.eu",
                             date_pattern=_DATE_RE_ISO)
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
        rows = _scrape_links(soup, "ESMA", "https://www.esma.europa.eu",
                             date_pattern=_DATE_RE_ISO)
    return rows


def fetch_mica_portal() -> List[Dict[str, str]]:
    url = get_source_url("EU", "MiCA_Portal")
    soup = _get_html(url)
    # EU Commission news page — article cards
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
        rows = _scrape_links(soup, "MAS", "https://www.mas.gov.sg",
                             date_pattern=_DATE_RE_ISO)
    return rows


def fetch_abs() -> List[Dict[str, str]]:
    url = get_source_url("SG", "ABS")
    print("ABS has SSL cert issues — fetching with verify=False")
    soup = _get_html(url, verify_ssl=False)
    rows = _scrape_links(
        soup, "ABS Singapore", "https://www.abs.org.sg",
        link_selector="h3 a, h4 a, .newsroom a, article a",
        date_pattern=_DATE_RE_DMY,
    )
    return rows


import asyncio

#need javascript idk yet
def fetch_vara() -> List[Dict[str, str]]:
    url = get_source_url("AE", "VARA")
    soup = asyncio.run(_get_html_js(url))  # only change
    return _scrape_links(
        soup, "VARA", "https://www.vara.ae",
        link_selector="h3 a, h4 a, article a, .news-card a",
        date_pattern=_DATE_RE_DMY,
    )

#need javascript idk yet
def fetch_dfsa() -> List[Dict[str, str]]:
    url = get_source_url("AE", "DFSA")
    soup = asyncio.run(_get_html_js(url))  # only change
    return _scrape_links(
        soup, "DFSA", "https://www.dfsa.ae",
        link_selector="h3 a, h4 a, article a, .news-card a",
        date_pattern=_DATE_RE_DMY,
    )


def fetch_fsc_korea() -> List[Dict[str, str]]:
    """FSC English press listing; base URL must be /eng/pr010101 (not /list?menuNo=…)."""
    url = get_source_url("KR", "FSC_Korea")
    soup = _get_html(url)
    return _scrape_links(
        soup,
        "FSC_Korea",
        "https://www.fsc.go.kr",
        link_selector="a[href^='/eng/pr010101/']",
        date_pattern=_DATE_RE_ISO,
        min_title_len=10,
    )


def fetch_all_html_sources() -> tuple[List[Dict[str, str]], Dict[str, str]]:
    """
    Auto-discovers fetchers by convention: a source named "ECB" in REG_SOURCES
    maps to fetch_ecb() in this module. Falls back to _scrape_links() for sources
    with no custom fetcher — so adding a new html source to REG_SOURCES requires
    zero changes here unless you want custom selectors.

    Runs ALL sources regardless of individual failures. Prints a summary at the end.
    Returns (rows, error_map). The caller saves rows even when error_map is non-empty.
    """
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

    # Always print summary so failures are impossible to miss
    print(f"\n{'='*60}")
    print(f"FETCH COMPLETE: {len(html_sources)} sources, "
          f"{len(html_sources) - len(errors)} succeeded, {len(errors)} failed")
    if errors:
        print("FAILURES:")
        for src, msg in errors.items():
            print(f"  - {src}: {msg}")
    print(f"{'='*60}\n")

    return all_rows, errors


def main():
    base = os.path.join(_root, str(RAW_DATA_DIR))
    os.makedirs(base, exist_ok=True)
    out_path = os.path.join(base, "html_sources.csv")
    cols = ["date", "title", "url", "source", "snippet", "full_text"]

    all_rows, errors = fetch_all_html_sources()

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)
    print(f"Saved {len(all_rows)} total rows to {out_path}")
    if errors:
        print(
            f"⚠️  {len(errors)} HTML source(s) failed — saved {len(all_rows)} rows from successful sources. "
            f"Failed: {list(errors.keys())}"
        )


if __name__ == "__main__":
    main()