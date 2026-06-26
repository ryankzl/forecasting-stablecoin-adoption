from __future__ import annotations

"""
Manual backfill utility for known event-window coverage gaps.

How to run:
    python regulation_data/seed_urls.py

Why this exists:
- RSS/API fetchers can miss older or low-retention documents.
- Known crisis windows (e.g., FTX, China ban) should not be represented by
  near-zero coverage due to scraper history limits.

What this script does:
- Tries curated URLs, validates resolvability/content quality/relevance,
  appends accepted rows to `clean_data/regulation_events.csv`,
  updates risk scores, and records successes/failures in the registry.
"""

import hashlib
import re
import sys
from pathlib import Path
from urllib.parse import urljoin, urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from regulation_data.regulation_config import CLEAN_DATA_DIR, REG_MODEL_READY_DIR
from regulation_data.risk_scorer import calculate_scores
from regulation_data.sentiment_pipeline import is_fetch_relevant

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; research-bot/1.0)"}
TIMEOUT = 20

EVENT_CONFIG = {
    "FTX_COLLAPSE": {
        "jurisdiction": "GLOBAL",
        "docs": [
            {"url": "https://www.fsb.org/2022/10/international-regulation-of-crypto-asset-activities-a-proposed-framework-questions-for-consultation/", "date": "2022-11-11", "impact_multiplier": 2.5, "source": "FSB", "article_type": "regulatory_action"},
            {"url": "https://www.fsb.org/2022/10/regulation-supervision-and-oversight-of-crypto-asset-activities-and-markets-consultative-report/", "date": "2022-11-14", "impact_multiplier": 2.5, "source": "FSB", "article_type": "regulatory_action"},
            {"url": "https://www.fsb.org/2022/10/review-of-the-fsb-high-level-recommendations-of-the-regulation-supervision-and-oversight-of-global-stablecoin-arrangements-consultative-report/", "date": "2022-11-18", "impact_multiplier": 2.0, "source": "FSB", "article_type": "regulatory_action"},
        ],
    },
    "CHINA_CRYPTO_BAN": {
        "jurisdiction": "CN",
        "docs": [
            {"url": "https://www.fsb.org/2021/10/regulation-supervision-and-oversight-of-global-stablecoin-arrangements-progress-report-on-the-implementation-of-the-fsb-high-level-recommendations/", "date": "2021-09-24", "impact_multiplier": 2.5, "source": "FSB", "article_type": "regulatory_action"},
            {"url": "https://www.bis.org/publ/work1013.htm", "date": "2021-09-24", "impact_multiplier": 2.0, "source": "BIS", "article_type": "regulatory_action"},
        ],
    },
    "MICA_FINAL_VOTE": {
        "jurisdiction": "EU",
        "docs": [
            {"url": "https://www.bis.org/fsi/publ/insights44.htm", "date": "2023-04-20", "impact_multiplier": 1.5, "source": "BIS", "article_type": "regulatory_action"},
            {"url": "https://www.fsb.org/2023/02/the-financial-stability-risks-of-decentralised-finance/", "date": "2023-04-20", "impact_multiplier": 1.5, "source": "FSB", "article_type": "regulatory_action"},
            {"url": "https://www.fsb.org/2023/07/high-level-recommendations-for-the-regulation-supervision-and-oversight-of-crypto-asset-activities-and-markets-final-report/", "date": "2023-04-20", "impact_multiplier": 1.5, "source": "FSB", "article_type": "regulatory_action"},
        ],
    },
    "BTC_ETF_APPROVAL": {
        "jurisdiction": "US",
        "docs": [
            {"url": "https://www.bis.org/publ/qtrpdf/r_qt2403b.htm", "date": "2024-01-10", "impact_multiplier": 1.5, "source": "BIS", "article_type": "regulatory_action"},
            {"url": "https://www.fsb.org/2023/11/the-financial-stability-implications-of-multifunction-crypto-asset-intermediaries/", "date": "2024-01-10", "impact_multiplier": 1.5, "source": "FSB", "article_type": "contextual"},
            {"url": "https://www.fsb.org/2023/09/imf-fsb-synthesis-paper-policies-for-crypto-assets/", "date": "2024-01-10", "impact_multiplier": 1.0, "source": "FSB", "article_type": "contextual"},
        ],
    },
}

KEYWORDS = ("crypto", "stablecoin", "digital asset", "etf", "mica", "ftx", "china")

# Curated primary URLs for gap backfill (processed after EVENT_CONFIG; deduped by url/doc_id).
# Removed (broken / wrong content / HEAD failure in registry): FSB FTX collapse 2023-02 URL
# (UNRESOLVABLE_HEAD_404), bis.org/publ/work1068.htm (wrong WP vs FTX), Fed Brainard 20221118 (404).
SEED_URLS: list[dict] = [
    {
        "url": "https://www.bis.org/publ/work1013.htm",
        "date": "2021-09-24",
        "event": "CHINA_CRYPTO_BAN",
        "title": "China's Crypto Crackdown — BIS Working Paper 1013",
    },
    {
        "url": "https://www.fsb.org/2021/10/regulation-supervision-and-oversight-of-global-stablecoin-arrangements/",
        "date": "2021-10-07",
        "event": "CHINA_CRYPTO_BAN",
        "title": "FSB Global Stablecoin Arrangements Progress Report — Oct 2021",
    },
]


def _spec_from_seed_item(item: dict) -> dict:
    url = item["url"]
    source = (
        "FSB"
        if "fsb.org" in url
        else "BIS"
        if "bis.org" in url
        else "Fed"
        if "federalreserve.gov" in url
        else item.get("source", "Other")
    )
    return {
        "url": url,
        "date": item["date"],
        "impact_multiplier": float(item.get("impact_multiplier", 2.5)),
        "source": source,
        "article_type": item.get("article_type", "regulatory_action"),
    }


def _doc_id(title: str) -> str:
    return "doc_" + hashlib.md5(str(title).encode("utf-8")).hexdigest()[:10]


def _title_hash(title: str) -> str:
    return hashlib.md5(str(title).encode("utf-8")).hexdigest()


def _load_registry() -> pd.DataFrame:
    p = REG_MODEL_READY_DIR / "processed_docs_registry.csv"
    if p.exists():
        reg = pd.read_csv(p)
    else:
        reg = pd.DataFrame(columns=["doc_id", "title_hash", "date", "title", "source", "url", "seed_status"])
    for c in ("url", "seed_status"):
        if c not in reg.columns:
            reg[c] = ""
    return reg


def _registry_sets(reg: pd.DataFrame) -> tuple[set[str], set[str], set[str]]:
    return set(reg["doc_id"].astype(str)), set(reg["title_hash"].astype(str)), set(reg["url"].astype(str))


def _fetch(url: str) -> tuple[int, str]:
    try:
        r = requests.get(url, headers=HEADERS, timeout=TIMEOUT, allow_redirects=True)
        return int(r.status_code), r.text if r.status_code == 200 else ""
    except Exception:
        return -1, ""


def _head_status(url: str) -> int:
    try:
        r = requests.head(url, headers=HEADERS, timeout=TIMEOUT, allow_redirects=True)
        return int(r.status_code)
    except Exception:
        return -1


def _extract_title_text(url: str, body: str) -> tuple[str, str]:
    if url.lower().endswith(".pdf"):
        name = Path(urlparse(url).path).name
        return name, ""
    soup = BeautifulSoup(body, "html.parser")
    title = (soup.title.get_text(" ", strip=True) if soup.title else "").strip()
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    node = soup.find("main") or soup.find("article") or soup.body or soup
    text = " ".join(node.get_text(" ", strip=True).split()) if node else ""
    return title[:500], text[:8000]


def _to_row(event: str, jurisdiction: str, impact: float, date: str, source: str, article_type: str, url: str, title: str, text: str) -> dict:
    snippet = (text[:400] if text else title[:400])
    return {
        "date": date,
        "title": title[:500],
        "url": url,
        "source": source,
        "snippet": snippet,
        "full_text": text[:5000],
        "jurisdiction": jurisdiction,
        "article_type": article_type,
        "impact_multiplier": float(impact),
        "event_label": event,
    }


def _is_usable(title: str, text: str, source: str) -> bool:
    if len((text or "").strip()) <= 150:
        return False
    if source in ("FSB", "BIS"):
        return True
    return is_fetch_relevant(title, text[:600])


def _try_url(event: str, cfg: dict, spec: dict) -> tuple[str, dict | None]:
    url = spec["url"]
    head_status = _head_status(url)
    if head_status != 200:
        return f"UNRESOLVABLE_HEAD_{head_status}", None
    status, body = _fetch(url)
    if status != 200:
        return f"FAILED_HTTP_{status}", None
    title, text = _extract_title_text(url, body)
    source = spec.get("source") or ("FSB" if "fsb.org" in url else "BIS" if "bis.org" in url else "Fed" if "federalreserve.gov" in url else "Other")
    if not _is_usable(title, text, source):
        return "FAILED_QUALITY_OR_RELEVANCE", None
    return "SUCCESS", _to_row(event, cfg["jurisdiction"], spec["impact_multiplier"], spec["date"], source, spec["article_type"], url, title, text)


def _scrape_index_candidates(index_url: str) -> list[str]:
    status, body = _fetch(index_url)
    if status != 200:
        return []
    soup = BeautifulSoup(body, "html.parser")
    out = []
    for a in soup.select("a"):
        href = a.get("href") or ""
        txt = a.get_text(" ", strip=True).lower()
        if not href:
            continue
        if any(k in txt for k in KEYWORDS):
            out.append(urljoin(index_url, href))
    return list(dict.fromkeys(out))


def _append_clean(rows: list[dict]) -> int:
    if not rows:
        return 0
    p = CLEAN_DATA_DIR / "regulation_events.csv"
    clean = pd.read_csv(p) if p.exists() else pd.DataFrame()
    add = pd.DataFrame(rows)
    add["type"] = "regulatory_event"
    add["status_bucket"] = ""
    add["bill_id"] = ""
    add["region"] = add["jurisdiction"]
    merged = pd.concat([clean, add], ignore_index=True, sort=False).drop_duplicates(subset=["url", "title"], keep="first")
    merged.to_csv(p, index=False)
    return len(add)


def _append_risk(rows: list[dict]) -> int:
    if not rows:
        return 0
    inp = pd.DataFrame(rows).copy()
    inp["doc_id"] = inp["title"].apply(_doc_id)
    scored = calculate_scores(inp)
    p = REG_MODEL_READY_DIR / "risk_scores.csv"
    ex = pd.read_csv(p) if p.exists() else pd.DataFrame()
    out = pd.concat([ex, scored], ignore_index=True, sort=False).drop_duplicates(subset=["doc_id"], keep="first")
    out.to_csv(p, index=False)
    return len(scored)


def main() -> None:
    reg = _load_registry()
    pid, ph, pu = _registry_sets(reg)
    added, failed = [], []

    def _process_spec(event: str, cfg: dict, spec: dict) -> None:
        nonlocal added, failed, pid, ph, pu
        st, row = _try_url(event, cfg, spec)
        if row is None:
            failed.append(
                {
                    "url": spec["url"],
                    "seed_status": st,
                    "title": spec["url"],
                    "source": spec.get("source", event),
                    "date": spec["date"],
                }
            )
            return
        did = _doc_id(row["title"])
        th = _title_hash(row["title"])
        if did in pid or th in ph or row["url"] in pu:
            return
        added.append(row)
        pid.add(did)
        ph.add(th)
        pu.add(row["url"])

    for event, cfg in EVENT_CONFIG.items():
        for spec in cfg["docs"]:
            _process_spec(event, cfg, spec)

    for item in SEED_URLS:
        ev = item.get("event")
        if not ev or ev not in EVENT_CONFIG:
            failed.append(
                {
                    "url": item.get("url", ""),
                    "seed_status": "UNKNOWN_EVENT",
                    "title": item.get("url", ""),
                    "source": str(ev),
                    "date": item.get("date", ""),
                }
            )
            continue
        _process_spec(ev, EVENT_CONFIG[ev], _spec_from_seed_item(item))

    added_n = _append_clean(added)
    risk_n = _append_risk(added)

    # Do not pre-register successful seeds here; sentiment_pipeline must see them as new docs.
    # sentiment_pipeline.py will write SUCCESS rows to registry after scoring.
    add_reg = pd.DataFrame(columns=["doc_id","title_hash","date","title","source","url","seed_status"])
    fail_reg = pd.DataFrame(failed) if failed else pd.DataFrame(columns=["url","seed_status","title","source","date"])
    if not fail_reg.empty:
        fail_reg["doc_id"] = fail_reg["title"].apply(_doc_id)
        fail_reg["title_hash"] = fail_reg["title"].apply(_title_hash)
        fail_reg = fail_reg[["doc_id","title_hash","date","title","source","url","seed_status"]]
    cols = ["doc_id","title_hash","date","title","source","url","seed_status"]
    for c in cols:
        if c not in reg.columns:
            reg[c] = ""
    merged = pd.concat([reg[cols], add_reg[cols], fail_reg[cols]], ignore_index=True, sort=False).drop_duplicates(subset=["doc_id","title_hash","url"], keep="first")
    merged.to_csv(REG_MODEL_READY_DIR / "processed_docs_registry.csv", index=False)

    print(f"Seeded rows added: {added_n}")
    print(f"Risk rows added: {risk_n}")
    print(f"Unresolvable logged: {len([x for x in failed if x.get('seed_status')=='UNRESOLVABLE'])}")


if __name__ == "__main__":
    main()
