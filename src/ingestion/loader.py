import os
import numpy as np
import pandas as pd

from config.settings import DATASET_CONFIG, SAMPLE_START, SAMPLE_END


class Loader:
    """
    ETL pipeline: data/raw/ → data/clean/master_dataset.csv

    Steps
    -----
    1. load_csvs       — read each source file, apply column renames
    2. date_validation — parse & normalise date column, truncate to sample window
    3. forward_fill    — reindex to daily and ffill market/rate series
    4. merge           — outer-join all sources on date
    5. resample_weekly — downsample to W-FRI using last available value
    6. orchestrate     — run all steps and write master_dataset.csv
    """

    def __init__(self, raw_path: str = "data/raw/", clean_path: str = "data/clean/"):
        self.raw_path = raw_path
        self.clean_path = clean_path
        self.dataframes: dict[str, pd.DataFrame] = {}

    # ------------------------------------------------------------------
    # Step 1 — Load and rename
    # ------------------------------------------------------------------

    def load_csvs(self) -> "Loader":
        for name, cfg in DATASET_CONFIG.items():
            filepath = os.path.join(self.raw_path, cfg["file"])
            if not os.path.exists(filepath):
                print(f"[loader] WARNING: {filepath} not found — skipping {name}")
                continue

            df = pd.read_csv(filepath)

            # Keep only columns that appear in the rename map
            keep = list(cfg["rename_cols"].keys())
            df = df[[c for c in keep if c in df.columns]]
            df = df.rename(columns=cfg["rename_cols"])

            self.dataframes[name] = df
            print(f"[loader] Loaded {name}: {len(df)} rows")

        return self

    # ------------------------------------------------------------------
    # Step 2 — Date parsing & range truncation
    # ------------------------------------------------------------------

    def date_validation(self) -> "Loader":
        for name, df in self.dataframes.items():
            cfg = DATASET_CONFIG[name]
            fmt = cfg.get("date_format", "string")

            if fmt == "unix":
                df["date"] = pd.to_datetime(df["date"], unit="s", utc=True).dt.tz_localize(None)
            elif fmt == "iso":
                df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_localize(None)
            else:
                df["date"] = pd.to_datetime(df["date"])

            df["date"] = df["date"].dt.normalize()

            # Truncate to sample window
            df = df[(df["date"] >= pd.Timestamp(SAMPLE_START)) &
                    (df["date"] < pd.Timestamp(SAMPLE_END))]

            df = df.sort_values("date").drop_duplicates(subset=["date"]).reset_index(drop=True)
            self.dataframes[name] = df

        # APY outlier suppression: replace daily changes > 5% with NaN then ffill
        if "tvl_apy" in self.dataframes:
            df_apy = self.dataframes["tvl_apy"]
            apy_change = df_apy["apy"].diff().abs()
            df_apy.loc[apy_change > 5, "apy"] = np.nan
            df_apy["apy"] = df_apy["apy"].ffill()
            self.dataframes["tvl_apy"] = df_apy

        return self

    # ------------------------------------------------------------------
    # Step 3 — Reindex to daily and forward-fill
    # ------------------------------------------------------------------

    def forward_fill(self) -> "Loader":
        full_range = pd.date_range(
            start=SAMPLE_START,
            end=pd.Timestamp(SAMPLE_END) - pd.Timedelta(days=1),
            freq="D",
        )

        for name, df in self.dataframes.items():
            cfg = DATASET_CONFIG[name]
            df_idx = df.set_index("date")
            df_idx.index = pd.to_datetime(df_idx.index)
            df_idx = df_idx.reindex(full_range)

            if cfg.get("ffill", False):
                df_idx = df_idx.ffill()

            self.dataframes[name] = df_idx

        return self

    # ------------------------------------------------------------------
    # Step 4 — Merge all sources on the date index
    # ------------------------------------------------------------------

    def merge(self) -> "Loader":
        frames = list(self.dataframes.values())
        if not frames:
            raise RuntimeError("No DataFrames to merge — check raw_path and DATASET_CONFIG")

        combined = pd.concat(frames, axis=1)
        combined.index.name = "date"
        self.merged_df = combined
        return self

    # ------------------------------------------------------------------
    # Step 5 — Resample to weekly (end-of-week Friday)
    # ------------------------------------------------------------------

    def resample_weekly(self) -> "Loader":
        weekly = self.merged_df.resample("W-FRI").last()

        # Trim the extra Friday that may fall beyond SAMPLE_END
        weekly = weekly[weekly.index < pd.Timestamp(SAMPLE_END)]

        # Drop rows where all data is NaN (dates before APY coverage begins)
        weekly = weekly.dropna()

        self.weekly_df = weekly
        return self

    # ------------------------------------------------------------------
    # Orchestration
    # ------------------------------------------------------------------

    def orchestrate(self) -> pd.DataFrame:
        """Run all ETL steps and write master_dataset.csv to clean_path."""
        (self
         .load_csvs()
         .date_validation()
         .forward_fill()
         .merge()
         .resample_weekly())

        os.makedirs(self.clean_path, exist_ok=True)
        out_path = os.path.join(self.clean_path, "master_dataset.csv")
        self.weekly_df.reset_index().to_csv(out_path, index=False)
        print(f"[loader] master_dataset.csv written -> {out_path}  ({len(self.weekly_df)} weeks)")
        return self.weekly_df


if __name__ == "__main__":
    Loader().orchestrate()
