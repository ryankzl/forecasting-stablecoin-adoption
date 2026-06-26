"""
Single source of truth for named regulatory event date ranges.

Used by:
- gap_detector.py (coverage QA vs weekly_cri.csv)
- sentiment_pipeline.py (event_window column + binary *_flag columns)
- add_eval_suite.py (event sanity windows)

Edit only this file to change windows; keep gap detection and modeling labels aligned.

Design rule for binary flags:
- Use binary `*_flag` columns only for short, well-defined shocks.
- Long legislative processes (e.g., GENIUS Act multi-month timeline) are kept
  in `event_window` labels and continuous CRI components (dir/attention/stress),
  not as a long-running binary flag that would dominate half the sample.
"""
from __future__ import annotations

from datetime import datetime
from typing import Dict, List, Tuple

# (event_name, start_date, end_date) inclusive calendar bounds, YYYY-MM-DD.
KNOWN_IMPORTANT_WINDOWS: List[Tuple[str, str, str]] = [
    ("UST_LUNA_COLLAPSE", "2022-05-01", "2022-06-15"),
    ("FTX_COLLAPSE", "2022-11-01", "2022-12-15"),
    ("USDC_SVB_DEPEG", "2023-03-01", "2023-04-15"),
    ("CHINA_CRYPTO_BAN", "2021-09-01", "2021-10-31"),
    ("MICA_FINAL_VOTE", "2023-04-01", "2023-05-17"),
    ("BTC_ETF_APPROVAL", "2024-01-01", "2024-01-31"),
    ("GENIUS_ACT_PASSAGE", "2025-01-01", "2025-12-31"),
]

# Events that get a dedicated 0/1 column in weekly_cri.csv.
# GENIUS_ACT_PASSAGE is intentionally excluded to avoid a near-constant 2025 dummy
# that adds noise and weak identifiability in downstream models.
EVENT_FLAG_COLUMN: Dict[str, str] = {
    "UST_LUNA_COLLAPSE": "ust_luna_flag",
    "FTX_COLLAPSE": "ftx_flag",
    "CHINA_CRYPTO_BAN": "china_ban_flag",
    "USDC_SVB_DEPEG": "usdc_svb_flag",
    "MICA_FINAL_VOTE": "mica_flag",
    "BTC_ETF_APPROVAL": "btc_etf_flag",
}


def iso_week_key_from_date(date_str: str) -> str:
    """ISO week label YYYY-Www for the calendar week containing date_str."""
    dt = datetime.strptime(date_str, "%Y-%m-%d")
    iso = dt.isocalendar()
    return f"{iso.year}-W{iso.week:02d}"
