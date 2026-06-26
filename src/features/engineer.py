import os
import numpy as np
import pandas as pd

from config.settings import STATIONARY_CONFIG


def build_features(
    master_path: str = "data/clean/master_dataset.csv",
    processed_path: str = "data/processed/",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Transform master_dataset.csv → three ML-ready datasets in data/processed/.

    Outputs
    -------
    enet_feature_dataset.csv   — lag-1 and lag-4 features for ElasticNet (all columns)
    arimax_feature_dataset.csv — lag-1 features only, target lags excluded
    target_dataset.csv         — weekly log return of total stablecoin MCAP
    """
    df = pd.read_csv(master_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")

    # ── Derived feature: yield spread (APY over T-bill) ──────────────────
    df["yield_spread"] = df["apy"] - df["tbill_yield"]
    df = df.drop(columns=["tbill_yield"])

    # ── Stationarity transforms ───────────────────────────────────────────
    missing_keys = set(df.columns) - set(STATIONARY_CONFIG.keys())
    if missing_keys:
        raise KeyError(f"Columns not in STATIONARY_CONFIG: {sorted(missing_keys)}")

    for col, mode in STATIONARY_CONFIG.items():
        if col not in df.columns:
            continue

        if mode == "logret":
            df[col + "_logret"] = np.log(df[col] / df[col].shift(1))
            df = df.drop(columns=[col])

        elif mode == "diff":
            df[col + "_diff"] = df[col].diff()
            df = df.drop(columns=[col])

        elif mode == "level":
            pass  # keep as-is

        elif mode == "both":
            df[col + "_diff"] = df[col].diff()
            # level column retained

        else:
            raise ValueError(f"Unknown mode '{mode}' for column '{col}'")

    # Drop first row — NaN from log-return / diff
    df = df.dropna()

    # ── Separate target before generating lags ────────────────────────────
    target_series = df[["total_mcap_logret"]].copy()

    # ── Lag features (lag-1 and lag-4) ───────────────────────────────────
    enet_df = pd.DataFrame(index=df.index)
    arimax_df = pd.DataFrame(index=df.index)

    for col in df.columns:
        enet_df[col + "_lag1"] = df[col].shift(1)
        enet_df[col + "_lag4"] = df[col].shift(4)
        arimax_df[col + "_lag1"] = df[col].shift(1)

    enet_df = enet_df.dropna()
    arimax_df = arimax_df.dropna()

    # Remove target-variable lags from ARIMAX exogenous matrix
    # (AR term in SARIMAX handles own-lags)
    arimax_df = arimax_df.loc[
        :, ~arimax_df.columns.str.startswith("total_mcap_")
    ]

    # Align target index to enet (shorter after lag-4 drop)
    target_df = target_series.loc[enet_df.index].rename(
        columns={"total_mcap_logret": "target"}
    )

    # ── Write outputs ─────────────────────────────────────────────────────
    os.makedirs(processed_path, exist_ok=True)

    enet_df.to_csv(os.path.join(processed_path, "enet_feature_dataset.csv"), index_label="date")
    arimax_df.to_csv(os.path.join(processed_path, "arimax_feature_dataset.csv"), index_label="date")
    target_df.to_csv(os.path.join(processed_path, "target_dataset.csv"), index_label="date")

    print(f"[engineer] enet_feature_dataset.csv     -> {processed_path}  ({len(enet_df)} rows, {len(enet_df.columns)} features)")
    print(f"[engineer] arimax_feature_dataset.csv   -> {processed_path}  ({len(arimax_df)} rows, {len(arimax_df.columns)} features)")
    print(f"[engineer] target_dataset.csv           -> {processed_path}  ({len(target_df)} rows)")

    return enet_df, arimax_df, target_df


if __name__ == "__main__":
    build_features()
