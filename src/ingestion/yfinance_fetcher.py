import os
import yfinance as yf
import pandas as pd


# Maps yfinance ticker -> (output filename, column rename)
TICKER_MAP = {
    "BTC-USD":    ("btc_price.csv",  "btc_price"),
    "^GSPC":      ("spx_index.csv",  "spx"),
    "DX-Y.NYB":   ("dxy_index.csv",  "dxy"),
    "^VIX":       ("vix_index.csv",  "vix"),
}


def fetch_all(start_date: str = "2018-01-01",
              output_dir: str = "data/raw/") -> dict:
    """
    Download daily OHLCV from yfinance for BTC, SPX, DXY, and VIX.
    Saves each as a CSV with columns [Date, Last Price] matching the
    existing manual-download format so loader.py can ingest them unchanged.

    Returns a dict of {filename: DataFrame}.
    """
    os.makedirs(output_dir, exist_ok=True)
    results = {}

    for ticker, (filename, col_name) in TICKER_MAP.items():
        print(f"[yfinance] Fetching {ticker} …", end=" ")
        raw = yf.download(ticker, start=start_date, progress=False, auto_adjust=True)

        if raw.empty:
            print(f"WARNING: no data returned for {ticker}")
            continue

        df = raw[["Close"]].copy().reset_index()

        # Flatten MultiIndex columns that yfinance v0.2+ sometimes returns
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = ["_".join(filter(None, c)) for c in df.columns]
            close_col = [c for c in df.columns if "Close" in c][0]
            df = df.rename(columns={close_col: "Last Price"})
        else:
            df = df.rename(columns={"Close": "Last Price"})

        df = df.rename(columns={"Date": "Date", "Datetime": "Date"})
        if "Date" not in df.columns:
            df = df.rename(columns={df.columns[0]: "Date"})

        df["Date"] = pd.to_datetime(df["Date"]).dt.normalize()
        df = df[["Date", "Last Price"]].dropna(subset=["Last Price"])
        df = df.sort_values("Date", ascending=False).reset_index(drop=True)

        out_path = os.path.join(output_dir, filename)
        df.to_csv(out_path, index=False)
        results[filename] = df
        print(f"{len(df)} records -> {out_path}")

    return results


if __name__ == "__main__":
    fetch_all()
