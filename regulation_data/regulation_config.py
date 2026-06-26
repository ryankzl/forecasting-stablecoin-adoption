"""
Central configuration for the regulation NLP pipeline.

What this file controls:
- Source registry (`REG_SOURCES`) used by all fetchers.
- Shared keyword matcher (`matches_regulation_keywords`) used as a single
  relevance gate across ingestion modules.
- Date parsing helpers and archive recipes.
- Model/prompt paths and compatibility exports for legacy scripts.

Why this matters:
- Keeping one canonical keyword function prevents fetchers from drifting and
  producing source-specific selection bias.
- Regulatory language is jurisdiction-dependent (US/EU/UK/Asia), so the
  keyword bank intentionally includes stablecoin terms, ticker aliases, MiCA
  legal terminology, CBDC framing, and systemic risk vocabulary.

How to use:
- Import constants/functions from this module in other regulation scripts.
- Do not duplicate keyword lists in individual fetchers.
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent))  # Adds the root folder to sys.path
import pipeline_config as root
import re
from datetime import datetime, timezone
from typing import List, Tuple

REG_RAW_DATA_DIR = root.REG_RAW_DATA_DIR
REG_CLEAN_DATA_DIR = root.REG_CLEAN_DATA_DIR
REG_PROMPTS_DIR = root.REG_PROMPTS_DIR
REG_LOGS_DIR = root.REG_LOGS_DIR
REG_MODEL_READY_DIR = root.REG_MODEL_READY_DIR  

# =====================
# REGULATORY SETTINGS
# =====================
REG_INGEST_MODE = "url_list"


REG_SOURCES = [
    # US
    ("US", "SEC", "https://www.sec.gov/news/pressreleases.rss", "rss"),
    ("US", "SEC_Litigation", "https://www.sec.gov/enforcement-litigation/litigation-releases/rss", "rss"),
    ("US", "Fed", "https://www.federalreserve.gov/feeds/press_all.xml", "rss"),
    ("US", "Treasury", "https://home.treasury.gov/news/press-releases", "html"),
    ("US", "CourtListener", "https://www.courtlistener.com/api/rest/v4/search/", "api"),
    ("US", "CFTC_Press", "https://www.cftc.gov/rss/pressreleasesfeed.xml", "rss"),
    ("US", "CFTC_Enforcement", "https://www.cftc.gov/rss/enforcementpressreleasesfeed.xml", "rss"),
    ("US", "OCC_News", "https://www.occ.gov/static/news-issuances/news-releases/occ_news.xml", "rss"),
    ("US", "OCC_Bulletins", "https://www.occ.gov/static/news-issuances/bulletins/occ_bulletins.xml", "rss"),
    ("US", "FederalRegister", "https://www.federalregister.gov/api/v1/documents.json", "api"),

    # UK
    ("UK", "BoE_News", "https://www.bankofengland.co.uk/rss/news", "rss"),
    ("UK", "BoE_Publications", "https://www.bankofengland.co.uk/rss/publications", "rss"),
    ("UK", "BoE_Speeches", "https://www.bankofengland.co.uk/rss/speeches", "rss"),
    ("UK", "FCA", "https://www.fca.org.uk/rss/news", "rss"),
    ("UK", "FCA_Alt1", "https://www.fca.org.uk/news/rss", "rss"),
    ("UK", "FCA_Alt2", "https://www.fca.org.uk/feed", "rss"),

    # EU
    ("EU", "ECB", "https://www.ecb.europa.eu/press/pr/date/html/index.en.html", "html"),
    ("EU", "EBA", "https://www.eba.europa.eu/publications-and-media/press-releases", "html"),
    ("EU", "ESMA", "https://www.esma.europa.eu/press-news/esma-news", "html"),
    ("EU", "MiCA_Portal", "https://commission.europa.eu/news-and-media/news_en", "html"),
    ("CH", "FINMA", "https://www.finma.ch/en/news/", "html"), 

    # Asia
    ("SG", "MAS", "https://www.mas.gov.sg/news/media-releases", "html"),
    ("SG", "ABS", "https://www.abs.org.sg/newsroom", "html"),
    ("HK", "HKMA", "https://api.hkma.gov.hk/public/press-releases", "api"),
    ("HK", "SFC_Press", "https://www.sfc.hk/en/RSS-Feeds/Press-releases", "rss"),
    ("HK", "SFC_Circulars", "https://www.sfc.hk/en/RSS-Feeds/Circulars", "rss"),
    ("JP", "FSA", "https://www.fsa.go.jp/fsaEnNewsList_rss2.xml", "rss"),

    # Global
    ("Global", "BIS_Press", "https://www.bis.org/doclist/all_pressrels.rss", "rss"),
    ("Global", "BIS_Research", "https://www.bis.org/doclist/bis_fsi_publs.rss", "rss"),
    ("Global", "IMF", "https://www.imf.org/en/news/search?topic=Cryptocurrencies,Digital+currencies,Technology", "html"),
    ("Global", "IMF_RSS", "https://www.imf.org/en/News/rss?language=eng", "rss"),
    ("Global", "IOSCO", "https://www.iosco.org/news/rss/", "rss"),
    ("Global", "FSB", "https://www.fsb.org/publications/", "html"),
    ("Global", "FSB", "https://www.fsb.org/work-of-the-fsb/financial-innovation-and-structural-change/crypto-assets-and-global-stablecoins/", "html"),
    ("AU", "ASIC", "https://asic.gov.au/about-asic/news-centre/news-releases/rss-feed/", "rss"),
    # English press index (the /list?menuNo=… URL returns HTTP 400 for many clients)
    ("KR", "FSC_Korea", "https://www.fsc.go.kr/eng/pr010101", "html"),
    # Optional source candidate: GDELT (Global Database of Events, Language and Tone)
    # Free service indexing global news back to 2013. Validated in academic research
    # for cryptocurrency regulatory event studies (Farzulla, 2025; CryptoGDELT2022).
    # API: https://api.gdeltproject.org/api/v2/doc/doc?query=stablecoin+regulation
    #      &mode=artlist&startdatetime=20220501000000&enddatetime=20220615000000&format=json
    # Uncomment when GDELT integration is implemented:
    # ("Global", "GDELT", "https://api.gdeltproject.org/api/v2/doc/doc", "api"),
    # ("Global", "FATF", "https://www.fatf-gafi.org/en/news.html", "html"),
]

# =====================
# SOURCE LOOKUP HELPERS
# =====================

def get_sources(region: str = None, name: str = None) -> List[Tuple]:
    """Filter REG_SOURCES by region and/or name."""
    return [
        s for s in REG_SOURCES
        if (region is None or s[0] == region)
        and (name is None or s[1] == name)
    ]


def get_source_url(region: str, name: str) -> str:
    """Return the URL for a single named source. Raises if not found."""
    matches = get_sources(region=region, name=name)
    if not matches:
        raise ValueError(f"No source found for region={region!r}, name={name!r}")
    return matches[0][2]


def get_source_urls(region: str, prefix: str) -> List[str]:
    """Return all URLs whose name starts with prefix (e.g. 'BoE', 'FCA', 'OCC')."""
    return [s[2] for s in REG_SOURCES if s[0] == region and s[1].startswith(prefix)]


# =====================
# KEYWORDS / MATCHING
# =====================
# Rationale for broad keyword coverage:
# - Stablecoin docs are not always labeled "stablecoin" (e.g., MiCA EMT/ART).
# - Enforcement notices often mention issuers/tickers (USDT/USDC/Circle) only.
# - Cross-jurisdiction regulation uses different official labels:
#   "virtual asset", "digital asset", "cryptoasset", "e-money token", etc.
# - Risk transmission language ("depeg", "contagion", "reserve quality") is
#   included so policy-risk narratives are retained even when branding terms are absent.
REGULATION_KEYWORDS = [
    # Stablecoin & variants
    "stablecoin", "stable coin", "fiat-backed stablecoin", "fiat backed stablecoin",
    "algorithmic stablecoin", "collateralized stablecoin", "reserve-backed", "fully backed",
    "redeemable", "redemption", "par redemption",

    # Common tokens / tickers (word-boundary)
    "usdt", "usdc", "tether", "circle", "dai", "frax", "pyusd",

    # Broader crypto regulatory language
    "cryptoasset", "crypto asset", "virtual asset", "digital asset", "digital token",
    "tokenised", "tokenized", "tokenisation", "tokenization",
    "distributed ledger", "dlt", "blockchain",

    # Payments / money framing used by regulators
    "e-money", "electronic money", "e money",
    "payment stablecoin", "payment token", "payment instrument",
    "stored value", "stored-value", "prepaid", "wallet provider",

    # Reserve / safeguarding / custody wording
    "reserve", "reserves", "reserve assets", "backing assets",
    "segregation", "safeguarding", "custody", "asset segregation",

    # CBDC & related
    "cbdc", "central bank digital currency", "digital pound", "digital dollar",

    # EU MiCA terms
    # NOTE: "art" is intentionally included as shorthand for
    # "asset-referenced token" in regulator-first corpora. If this project
    # expands to broad news feeds, replace standalone "art" with the explicit
    # bigram to avoid false positives.
    "mica", "e-money token", "electronic money token", "emt",
    "asset-referenced token", "asset referenced token", "art",

    # Risk 
    "financial stability", "systemic risk", "bank fragility", "contagion",
    "reserve quality", "safeguarding", "asset-backed", "liquidity mismatch",
    "de-peg", "depeg", "capital requirements", "monetary sovereignty"
]

REGULATION_TERMS = REGULATION_KEYWORDS

REGULATION_REGEX = re.compile(
    r"(" +
    r"|".join(
        [re.escape(t) for t in REGULATION_TERMS if " " in t or "-" in t] +
        [rf"\b{re.escape(t)}\b" for t in REGULATION_TERMS if " " not in t and "-" not in t]
    ) +
    r")",
    flags=re.IGNORECASE
)


def matches_regulation_keywords(text: str) -> bool:
    """
    Canonical relevance gate used by all fetchers.

    Keeping one matcher ensures every source is filtered using the same policy
    definition of "regulatory relevance".
    """
    if not text:
        return False
    return bool(REGULATION_REGEX.search(text))


# =====================
# DATE PARSING
# =====================
_DATE_FORMATS = (
    "%a, %d %b %Y %H:%M:%S %Z",
    "%a, %d %b %Y %H:%M:%S %z",
    "%Y-%m-%dT%H:%M:%S%z",
    "%Y-%m-%d",
    "%d/%m/%Y",
)


def parse_date(entry_or_string) -> str:
    """
    Parse a date from either a feedparser entry (dict) or a raw date string.
    Returns 'YYYY-MM-DD' or '' on failure.
    """
    # If passed a feedparser entry dict, prefer parsed struct_time
    if isinstance(entry_or_string, dict):
        st = entry_or_string.get("published_parsed") or entry_or_string.get("updated_parsed")
        if st:
            return datetime(*st[:6], tzinfo=timezone.utc).strftime("%Y-%m-%d")
        s = (entry_or_string.get("published") or entry_or_string.get("updated") or "").strip()
    else:
        s = (entry_or_string or "").strip()

    if not s:
        return ""
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s[:25], fmt).strftime("%Y-%m-%d")
        except (ValueError, TypeError):
            continue
    return s[:10] if s else ""

# =====================
# HISTORICAL ARCHIVE RECIPES
# =====================
# These define how to "go back in time" for sources where RSS is too limited.
ARCHIVE_RECIPES = {
    "SEC": {
        "url_template": "https://www.sec.gov/newsroom/press-releases?aId=&page=0&year={year}",
        "container": "table.list tr",
        "date_idx": 0,
        "link_selector": "td:nth-child(2) a",
        "base_url": "https://www.sec.gov",
        "mode": "year_loop"
    },
    "Fed": {
        "url_template": "https://www.federalreserve.gov/newsevents/pressreleases/{year}-press.htm",
        "container": ".eventlist__event",
        "date_selector": ".eventlist__date",
        "link_selector": "a",
        "base_url": "https://www.federalreserve.gov",
        "mode": "year_loop"
    },
    "BIS_Press": {
        "url_template": "https://www.bis.org/doclist/all_pressrels.htm?from=01/01/{start_year}&till=&objid=all_pressrels&page={page}",
        "container": ".item_list .item",
        "date_selector": ".item_date",
        "link_selector": ".item_title a",
        "base_url": "https://www.bis.org",
        "mode": "page_loop",
        "max_pages": 50
    },
    "BoE_News": {
        "url_template": "https://www.bankofengland.co.uk/news?NewsTypes=6f687483758b4f1780447d2518e95963&Taxonomies=892694939b5b48529341f2746764585c&Page={page}",
        "container": ".content-block",
        "date_selector": ".release-date",
        "link_selector": "a",
        "base_url": "https://www.bankofengland.co.uk",
        "mode": "page_loop",
        "max_pages": 20
    }, 
    "FSB": {
        "url_template": "https://www.fsb.org/publications/page/{page}/?fsb_keyword=stablecoin&fsb_date_from=01%2F01%2F{start_year}",
        "container": "article.post",
        "date_selector": ".post-date",
        "link_selector": "h2 a",
        "base_url": "https://www.fsb.org",
        "mode": "page_loop",
        "max_pages": 10
    },
}

# =====================
# FETCHERS (orchestrator config)
# =====================
EXISTING_FETCHERS = [
    # Disabled: duplicates fetch_html_sources.py (both write raw_data/html_sources.csv).
    # {"name": "Press releases", "module": "regulation_data.fetch_press_releases"},
    {"name": "Court rulings", "module": "regulation_data.fetch_court_rulings"},
    {"name": "Federal Register", "module": "regulation_data.fetch_federal_register"},
    {"name": "CFTC", "module": "regulation_data.fetch_cftc"},
    {"name": "OCC", "module": "regulation_data.fetch_occ"},
    {"name": "HKMA", "module": "regulation_data.fetch_hkma"},
    {"name": "SFC Hong Kong", "module": "regulation_data.fetch_sfc"},
    {"name": "FSA Japan", "module": "regulation_data.fetch_fsa_japan"},
    {"name": "Bank of England", "module": "regulation_data.fetch_boe"},
    {"name": "FCA UK", "module": "regulation_data.fetch_fca"},
    {"name": "BIS", "module": "regulation_data.fetch_bis"},
    # HTML scrapers: ECB, EBA, ESMA, MiCA Portal, MAS, ABS, VARA, DFSA, IMF
    {"name": "HTML sources", "module": "regulation_data.fetch_html_sources"},
]

FETCHERS = EXISTING_FETCHERS.copy()

# =====================
# LABELS / SENTIMENT
# =====================
HUMAN_LABELS_FILE = root.REG_CLEAN_DATA_DIR / "regulatory_labels_human.csv"
SENTIMENT_GENAI_PROMPT_FILE = root.REG_PROMPTS_DIR / "sentiment_v1.txt"
SENTIMENT_FINBERT_MODEL = "ProsusAI/finbert"

# NEW: Added variables to easily hot-swap your models later
SENTIMENT_GENAI_MODEL = "gpt-4o-mini"
SENTIMENT_MAIN_MODEL = "finbert" 
SENTIMENT_BACKUP_MODEL = "genai"

# =====================
# LEGACY EXPORTS
# =====================
RAW_DATA_DIR = REG_RAW_DATA_DIR
COURTLISTENER_TOKEN = root.COURTLISTENER_TOKEN
CLEAN_DATA_DIR = root.REG_CLEAN_DATA_DIR
MODEL_READY_DIR = REG_MODEL_READY_DIR # <--- NEW: Add this line so older scripts can find it
