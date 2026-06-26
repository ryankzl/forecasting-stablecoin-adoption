"""
Detect sparse weekly coverage and trigger targeted historical backfills.

Run manually:
    python regulation_data/gap_detector.py

Why this script is separate from scoring:
- Diagnostics should not block production scoring runs.
- Coverage QA can be run independently after any pipeline refresh.

Threshold rationale:
- `min_articles_per_week=2` is a minimum redundancy check.
- Event windows use a stricter `<3 total articles` gate because known crisis
  periods are high-stakes weeks for index calibration.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from regulation_data.event_windows import KNOWN_IMPORTANT_WINDOWS, iso_week_key_from_date


def detect_gaps(
    weekly_cri_path: str,
    min_articles_per_week: int = 2,
) -> pd.DataFrame:
    weekly = pd.read_csv(weekly_cri_path)
    weekly["week_start"] = pd.to_datetime(weekly["week_start_date"], errors="coerce")

    sparse = weekly[weekly["article_count"] < min_articles_per_week].copy()
    print(f"Weeks with fewer than {min_articles_per_week} articles: {len(sparse)}")

    print("\n=== KNOWN EVENT WINDOW COVERAGE ===")
    for name, start, end in KNOWN_IMPORTANT_WINDOWS:
        start_iso = iso_week_key_from_date(start)
        end_iso = iso_week_key_from_date(end)
        mask = (weekly["iso_week"] >= start_iso) & (weekly["iso_week"] <= end_iso)
        window = weekly[mask]
        total_articles = int(window["article_count"].sum()) if not window.empty else 0
        weeks_present = int(len(window))
        needs_backfill = total_articles < 3
        status = "OK" if not needs_backfill else "GAP — NEEDS BACKFILL"
        print(f"  {name}: {weeks_present} weeks, {total_articles} articles — {status}")

    print("\nTo backfill a gap manually, run: python regulation_data/seed_urls.py")
    return sparse


if __name__ == "__main__":
    detect_gaps("regulation_data/model_ready/weekly_cri.csv")
