import os
import requests
import pandas as pd
from datetime import datetime, timezone


_MCAP_URL = "https://stablecoins.llama.fi/stablecoincharts/all"
_POOLS_URL = "https://yields.llama.fi/pools"
_POOL_CHART_URL = "https://yields.llama.fi/chart/{pool_id}"

# Top stablecoin pool IDs on DeFiLlama (USDC/USDT/DAI Aave/Compound/Curve)
# Provides stable coverage for TVL-weighted APY history
_TOP_STABLECOIN_POOLS = [
    "aa56cf34-49b0-4a5e-8b02-8a56c15a5f18",  # USDC Aave v3 Ethereum
    "cefa9bb8-c230-459a-a855-3083bc0cf3ab",  # USDT Aave v3 Ethereum
    "747c1d2a-c668-4682-b9f9-296708a3dd90",  # DAI Aave v3 Ethereum
]


def fetch_stablecoin_mcap(start_date: str = "2018-01-01",
                          output_path: str = "data/raw/total_stablecoin_mcap.csv") -> pd.DataFrame:
    """
    Fetch total stablecoin market cap history from DeFiLlama.
    Writes date (unix seconds) + total_mcap (USD) to output_path.
    """
    resp = requests.get(_MCAP_URL, timeout=60)
    resp.raise_for_status()
    data = resp.json()

    records = []
    for item in data:
        ts = item.get("date")
        circulating = item.get("totalCirculatingUSD", {})
        mcap = sum(v for v in circulating.values() if isinstance(v, (int, float)))
        records.append({"date": ts, "total_mcap": mcap})

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"].astype(int), unit="s", utc=True).dt.tz_localize(None)
    df = df[df["date"] >= pd.Timestamp(start_date)]
    df["date"] = (df["date"] - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"[DeFiLlama] Saved {len(df)} MCAP records -> {output_path}")
    return df


def fetch_tvl_apy(output_path: str = "data/raw/TVL_APY.csv") -> pd.DataFrame:
    """
    Fetch TVL-weighted average APY for stablecoin pools from DeFiLlama yields API.
    Appends today's snapshot to the existing CSV (or creates it).
    For a full historical backfill, call fetch_tvl_apy_history().
    """
    resp = requests.get(_POOLS_URL, timeout=60)
    resp.raise_for_status()
    pools = resp.json().get("data", [])

    stable_pools = [p for p in pools if p.get("stablecoin", False) and p.get("tvlUsd", 0) > 0]
    if not stable_pools:
        raise RuntimeError("No stablecoin pools returned from DeFiLlama yields API")

    df_pools = pd.DataFrame(stable_pools)[["tvlUsd", "apy"]].dropna()
    total_tvl = df_pools["tvlUsd"].sum()
    weighted_apy = (df_pools["apy"] * df_pools["tvlUsd"]).sum() / total_tvl if total_tvl else 0.0

    today_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT00:00:00Z")
    new_row = pd.DataFrame([{
        "data__date": today_iso,
        "data__tvl_weighted_average_apy": weighted_apy,
        "data__stablecoin_supplied_usd": total_tvl,
    }])

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    if os.path.exists(output_path):
        existing = pd.read_csv(output_path)
        combined = pd.concat([existing, new_row], ignore_index=True)
        combined = combined.drop_duplicates(subset=["data__date"], keep="last")
    else:
        combined = new_row

    combined.to_csv(output_path, index=False)
    print(f"[DeFiLlama] Saved APY snapshot -> {output_path}  (weighted_apy={weighted_apy:.4f}%)")
    return combined


def fetch_tvl_apy_history(pool_ids: list = None,
                          output_path: str = "data/raw/TVL_APY.csv") -> pd.DataFrame:
    """
    Full historical backfill of TVL-weighted APY by querying per-pool chart endpoints.
    Aggregates daily records across the provided pool_ids (defaults to _TOP_STABLECOIN_POOLS).
    """
    if pool_ids is None:
        pool_ids = _TOP_STABLECOIN_POOLS

    all_charts = {}
    for pid in pool_ids:
        try:
            r = requests.get(_POOL_CHART_URL.format(pool_id=pid), timeout=60)
            r.raise_for_status()
            chart = r.json().get("data", [])
            df_chart = pd.DataFrame(chart)[["timestamp", "tvlUsd", "apy"]].dropna()
            df_chart["date"] = pd.to_datetime(df_chart["timestamp"]).dt.normalize()
            all_charts[pid] = df_chart[["date", "tvlUsd", "apy"]]
            print(f"  Pool {pid}: {len(df_chart)} records")
        except Exception as exc:
            print(f"  Pool {pid}: failed ({exc})")

    if not all_charts:
        raise RuntimeError("No pool history fetched — check pool IDs")

    combined = pd.concat(all_charts.values(), ignore_index=True)
    grouped = combined.groupby("date").apply(
        lambda g: pd.Series({
            "data__tvl_weighted_average_apy": (g["apy"] * g["tvlUsd"]).sum() / g["tvlUsd"].sum()
            if g["tvlUsd"].sum() > 0 else 0.0,
            "data__stablecoin_supplied_usd": g["tvlUsd"].sum(),
        })
    ).reset_index()

    grouped["data__date"] = grouped["date"].dt.strftime("%Y-%m-%dT00:00:00Z")
    out = grouped[["data__date", "data__tvl_weighted_average_apy", "data__stablecoin_supplied_usd"]]
    out = out.sort_values("data__date").reset_index(drop=True)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    out.to_csv(output_path, index=False)
    print(f"[DeFiLlama] Historical APY backfill -> {output_path}  ({len(out)} records)")
    return out


if __name__ == "__main__":
    fetch_stablecoin_mcap()
    fetch_tvl_apy()
