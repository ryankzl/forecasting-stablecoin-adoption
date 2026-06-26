import os
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

# FRED series IDs
SERIES = {
    "DFF":   ("fed_funds_rate.csv", "fed_funds_rate"),  # Federal Funds Effective Rate
    "DTB3":  ("tbill_3m.csv",       "tbill_3m"),         # 3-Month Treasury Bill
}


def fetch_all(start_date: str = "2018-01-01",
              output_dir: str = "data/raw/") -> dict:
    """
    Fetch Fed Funds Rate (DFF) and 3-Month T-Bill (DTB3) from FRED.
    Requires FRED_API_KEY in the environment (or a .env file at the project root).
    Saves each series as a CSV with columns [date, <series_name>].

    Returns a dict of {filename: DataFrame}.
    """
    try:
        from fredapi import Fred
    except ImportError as exc:
        raise ImportError(
            "fredapi is required: pip install fredapi"
        ) from exc

    api_key = os.getenv("FRED_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "FRED_API_KEY not found. "
            "Set it as an environment variable or add it to a .env file."
        )

    fred = Fred(api_key=api_key)
    os.makedirs(output_dir, exist_ok=True)
    results = {}

    for series_id, (filename, col_name) in SERIES.items():
        print(f"[FRED] Fetching {series_id} …", end=" ")
        series = fred.get_series(series_id, observation_start=start_date)
        df = series.to_frame(name=col_name)
        df.index.name = "date"
        df = df.reset_index()
        df["date"] = pd.to_datetime(df["date"])
        df = df.sort_values("date", ascending=True).reset_index(drop=True)

        out_path = os.path.join(output_dir, filename)
        df.to_csv(out_path, index=False)
        results[filename] = df
        print(f"{len(df)} records -> {out_path}")

    return results


if __name__ == "__main__":
    fetch_all()
