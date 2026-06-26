"""
Manual evaluation suite for CRI architecture validation.
This script is intentionally NOT called by run_pipeline.py.

How to run:
    python regulation_data/add_eval_suite.py

Why separate from production:
- These are behavioral diagnostics for the index design, not ingestion/scoring.
- Keeping them manual avoids coupling research tests to routine data refreshes.

Main checks:
1) Event sanity (known crises should show elevated CRI)
2) Ablation (dir/attention/stress/impact each contribute)
3) Coverage audit (source/year sparsity risks)
4) Sensitivity analysis (weight robustness under parameter perturbations)
"""
from pathlib import Path
import json
import sys
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL_READY = ROOT / "model_ready"

_pkg_root = ROOT.parent
if str(_pkg_root) not in sys.path:
    sys.path.insert(0, str(_pkg_root))

from regulation_data.event_windows import KNOWN_IMPORTANT_WINDOWS, iso_week_key_from_date

_EVENT_SANITY_LABELS = {
    "UST_LUNA_COLLAPSE": "UST/Luna collapse",
    "FTX_COLLAPSE": "FTX collapse",
    "USDC_SVB_DEPEG": "USDC depeg / SVB",
    "CHINA_CRYPTO_BAN": "China crypto ban",
}

WINDOW_Z_WEEKLY = 52


def _load_weekly_cri() -> pd.DataFrame:
    path = MODEL_READY / "weekly_cri.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing weekly CRI file: {path}")
    df = pd.read_csv(path)
    required = {"iso_week", "cri_score", "dir_t", "attention_t", "stress_t", "article_count"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"weekly_cri.csv missing columns: {sorted(missing)}")
    return df


def _load_tunable_parameters() -> dict:
    # weights_config.json stores parameters under tunable_parameters.
    config_path = ROOT / "weights_config.json"
    if not config_path.exists():
        return {
            "alpha_attention": 0.25,
            "beta_stress": 0.35,
        }
    cfg = json.loads(config_path.read_text())
    return cfg.get("tunable_parameters", {}) or {}


def _rolling_zscore(series: pd.Series, window: int) -> tuple[pd.Series, pd.Series]:
    s = series.astype(float)
    r_mean = s.rolling(window=window, min_periods=1).mean()
    r_std = s.rolling(window=window, min_periods=2).std()
    r_std = r_std.replace(0, 1.0).fillna(1.0)
    z = (s - r_mean) / r_std
    valid_counts = s.notna().cumsum()
    is_warmup = valid_counts < window
    return z, is_warmup


def _compute_weekly_components(doc_df: pd.DataFrame, risk_df: pd.DataFrame, *, impact_mode: str) -> pd.DataFrame:
    """
    impact_mode:
      - "full": use impact_multiplier column, winsorized per week at 99th pct
      - "no_impact": force impact multiplier to 1.0 for all docs (still uses winsorization logic)
    """
    df = doc_df.copy()
    df["utc_time"] = pd.to_datetime(df["date"], utc=True, format="mixed", errors="coerce") + pd.Timedelta(days=1)
    iso = df["utc_time"].dt.isocalendar()
    df["week_start_date"] = (df["utc_time"] - pd.to_timedelta(df["utc_time"].dt.dayofweek, unit="d")).dt.normalize()
    df["iso_week"] = iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)

    if "finbert_score" in df.columns and "genai_score" in df.columns:
        df["dir_i"] = ((df["finbert_score"] + df["genai_score"]) / 2.0).clip(-1, 1)
    elif "finbert_score" in df.columns:
        df["dir_i"] = df["finbert_score"].clip(-1, 1)
    else:
        df["dir_i"] = 0.0

    if "finbert_confidence" in df.columns:
        df["confidence_i"] = df["finbert_confidence"].fillna(1.0).astype(float)
    else:
        # Proxy from FinBERT probability columns, if present.
        prob_cols = [c for c in ["finbert_pos_prob", "finbert_neu_prob", "finbert_neg_prob"] if c in df.columns]
        if prob_cols:
            df["confidence_i"] = df[prob_cols].max(axis=1).fillna(1.0).astype(float)
        else:
            df["confidence_i"] = 1.0

    if "type_weight" in df.columns:
        df["type_weight"] = df["type_weight"].fillna(np.nan).astype(float)
    else:
        df["type_weight"] = np.nan

    if df["type_weight"].isna().any():
        if "article_type" in df.columns:
            df["type_weight"] = df["article_type"].map({"regulatory_action": 1.0, "contextual": 0.2}).fillna(1.0)
        else:
            df["type_weight"] = 1.0

    if impact_mode == "no_impact":
        df["impact_multiplier"] = 1.0
    else:
        if "impact_multiplier" in df.columns:
            df["impact_multiplier"] = df["impact_multiplier"].fillna(1.0).astype(float)
        else:
            df["impact_multiplier"] = 1.0

    df["doc_id"] = df["doc_id"].astype(str)
    risk_df = risk_df.copy()
    risk_df["doc_id"] = risk_df["doc_id"].astype(str)
    merged = pd.merge(df, risk_df, on="doc_id", how="left")

    for col in ["regulatory_weakness", "bank_fragility", "reserve_quality_risk"]:
        if col not in merged.columns:
            merged[col] = 0.0
        merged[col] = merged[col].fillna(0.0).astype(float)

    merged["risk_score_i"] = merged[["bank_fragility", "regulatory_weakness", "reserve_quality_risk"]].mean(axis=1)

    weekly_rows = []
    for (week_start_date, iso_week), group in merged.groupby(["week_start_date", "iso_week"]):
        q99 = group["impact_multiplier"].quantile(0.99)
        impact_wins = group["impact_multiplier"].clip(upper=float(q99) if not pd.isna(q99) else 1.0)
        dir_t = (group["dir_i"] * group["type_weight"] * group["confidence_i"] * impact_wins).sum()
        article_count = len(group)
        attention_t = float(np.log1p(article_count))
        stress_t = float(group["risk_score_i"].mean()) if article_count > 0 else 0.0
        weekly_rows.append(
            {
                "week_start_date": pd.to_datetime(group["week_start_date"].iloc[0]).date(),
                "iso_week": iso_week,
                "dir_t": dir_t,
                "attention_t": attention_t,
                "stress_t": stress_t,
                "article_count": article_count,
            }
        )

    out = pd.DataFrame(weekly_rows).sort_values("week_start_date").reset_index(drop=True)
    return out


def test_event_sanity_check() -> None:
    print("\n=== Test 1: Event Sanity Check ===")
    df = _load_weekly_cri()
    threshold = df["cri_score"].quantile(0.75)
    windows = {
        _EVENT_SANITY_LABELS[n]: (iso_week_key_from_date(s), iso_week_key_from_date(e))
        for n, s, e in KNOWN_IMPORTANT_WINDOWS
        if n in _EVENT_SANITY_LABELS
    }
    for event_name, (start_w, end_w) in windows.items():
        win = df[(df["iso_week"] >= start_w) & (df["iso_week"] <= end_w)]
        if win.empty:
            print(f"[SKIPPED] {event_name}: no data for {start_w} to {end_w}")
            continue
        observed = win["cri_score"].max()
        status = "PASS" if observed > threshold else "FAIL"
        print(f"[{status}] {event_name}: max_cri={observed:.4f} vs p75_threshold={threshold:.4f}")


def test_ablation() -> None:
    print("\n=== Test 2: Ablation Test ===")
    # Recompute weekly components to do true ablations.
    docs_path = MODEL_READY / "sentiment_comparison_incremental.csv"
    risk_path = MODEL_READY / "risk_scores.csv"
    docs = pd.read_csv(docs_path)
    risk = pd.read_csv(risk_path)

    need_merge = ("article_type" not in docs.columns) or ("impact_multiplier" not in docs.columns)
    if need_merge:
        clean_path = MODEL_READY / "sentiment_comparison_clean.csv"
        if clean_path.exists():
            clean = pd.read_csv(clean_path)
            merge_cols = ["doc_id"]
            if "article_type" in clean.columns:
                merge_cols.append("article_type")
            if "impact_multiplier" in clean.columns:
                merge_cols.append("impact_multiplier")
            if len(merge_cols) > 1:
                docs = docs.merge(clean[merge_cols], on="doc_id", how="left")

    tunables = _load_tunable_parameters()
    alpha = float(tunables.get("alpha_attention", 0.25))
    beta = float(tunables.get("beta_stress", 0.35))

    # Full weekly components
    full_components = _compute_weekly_components(docs, risk, impact_mode="full").copy()
    full_components = full_components.sort_values("week_start_date").reset_index(drop=True)

    z_dir, _ = _rolling_zscore(full_components["dir_t"], WINDOW_Z_WEEKLY)
    z_attention, _ = _rolling_zscore(full_components["attention_t"], WINDOW_Z_WEEKLY)
    z_stress, _ = _rolling_zscore(full_components["stress_t"], WINDOW_Z_WEEKLY)
    cri_full = z_dir + alpha * z_attention + beta * z_stress

    ablated_series = {
        # Remove Dir_t component from CRI_t (set its z-score term to 0)
        "Dir_t": 0.0 + alpha * z_attention + beta * z_stress,
        # Remove Attention_t component
        "Attention_t": z_dir + 0.0 + beta * z_stress,
        # Remove Stress_t component
        "Stress_t": z_dir + alpha * z_attention + 0.0,
    }

    # impact_multiplier ablation: force impact multiplier = 1.0 per doc before weekly aggregation
    no_impact_components = _compute_weekly_components(docs, risk, impact_mode="no_impact").copy()
    no_impact_components = no_impact_components.sort_values("week_start_date").reset_index(drop=True)

    z_dir_ni, _ = _rolling_zscore(no_impact_components["dir_t"], WINDOW_Z_WEEKLY)
    z_attention_ni, _ = _rolling_zscore(no_impact_components["attention_t"], WINDOW_Z_WEEKLY)
    z_stress_ni, _ = _rolling_zscore(no_impact_components["stress_t"], WINDOW_Z_WEEKLY)
    cri_no_impact = z_dir_ni + alpha * z_attention_ni + beta * z_stress_ni

    # Align by iso_week for robust correlation
    aligned = pd.merge(
        full_components[["iso_week"]].assign(cri_full=cri_full),
        no_impact_components[["iso_week"]].assign(cri_no_impact=cri_no_impact),
        on="iso_week",
        how="inner",
    )
    ablated_series["impact_multiplier"] = aligned["cri_no_impact"]
    full_ref_aligned = aligned["cri_full"]

    for name, ablated in ablated_series.items():
        if name == "impact_multiplier":
            corr = float(full_ref_aligned.corr(ablated))
        else:
            corr = float(cri_full.corr(ablated))
        drop = 1.0 - (corr if pd.notna(corr) else 0.0)
        print(f"{name:18s} corr={corr:.4f} correlation_drop={drop:.4f}")


def test_coverage_audit() -> None:
    print("\n=== Test 3: Coverage Audit ===")
    registry_path = MODEL_READY / "processed_docs_registry.csv"
    reg = pd.read_csv(registry_path)
    print("\nArticles per source:")
    print(reg["source"].value_counts().to_string())

    years = reg["date"].astype(str).str[:4]
    years = pd.to_numeric(years, errors="coerce").dropna().astype(int)
    yearly = years[(years >= 2018) & (years <= 2025)].value_counts().sort_index()
    print("\nArticles per year (2018-2025):")
    print(yearly.to_string())

    clean_path = MODEL_READY / "sentiment_comparison_clean.csv"
    contextual_path = MODEL_READY / "sentiment_comparison_contextual.csv"
    typedf_list = []
    if clean_path.exists():
        typedf_list.append(pd.read_csv(clean_path)[["doc_id", "article_type"]])
    if contextual_path.exists():
        typedf_list.append(pd.read_csv(contextual_path)[["doc_id", "article_type"]])

    if typedf_list:
        typedf = pd.concat(typedf_list, ignore_index=True).drop_duplicates("doc_id")
        if "article_type" in typedf.columns:
            print("\nArticles per article_type (from clean + contextual splits):")
            print(typedf["article_type"].value_counts().to_string())
        else:
            print("\nArticles per article_type: article_type column not found in splits.")
    else:
        print("\nArticles per article_type: clean/contextual split files not found.")

    low_sources = reg["source"].value_counts()
    low_sources = low_sources[low_sources < 5]
    if not low_sources.empty:
        print("\n[FLAG] Sources with <5 articles total:")
        print(low_sources.to_string())

    low_years = yearly[yearly < 10]
    if not low_years.empty:
        print("\n[FLAG] Years with <10 articles:")
        print(low_years.to_string())


def test_sensitivity_analysis() -> None:
    """
    Test 5: Parameter sensitivity analysis (standalone module; no API).
    Verifies CRI weekly series stability under one-at-a-time parameter shifts.
    Follows Nardo et al. (2008) robustness validation ideas.
    """
    from regulation_data.sensitivity_analysis import run_oat_sensitivity

    print("\n=== Test 5: Parameter sensitivity (OAT) ===")
    _, summary = run_oat_sensitivity()
    overall = summary.get("_overall", {})
    min_s = overall.get("min_spearman_across_all", float("nan"))
    print(f"Minimum Spearman vs baseline (across all tests): {min_s:.4f}")

    failed_params = [k for k, v in summary.items() if not k.startswith("_") and v["verdict"] == "FRAGILE"]
    moderate_params = [k for k, v in summary.items() if not k.startswith("_") and v["verdict"] == "MODERATE"]

    for k, v in summary.items():
        if k.startswith("_"):
            continue
        print(f"  {k}: {v['verdict']} (Spearman min={v['spearman_min']:.4f})")

    if failed_params:
        print(f"[FAIL] FRAGILE parameters (Spearman < 0.70 at some grid point): {failed_params}")
    elif overall.get("strong_pass_eval_threshold"):
        print("[PASS] All parameters: Spearman > 0.85 vs baseline at every tested value.")
    elif overall.get("pass_eval_threshold"):
        print("[PASS] All parameters: Spearman >= 0.70 vs baseline at every tested value.")
    else:
        print("[FAIL] At least one parameter fell below Spearman 0.70 vs baseline.")

    if moderate_params and not failed_params:
        print(f"[NOTE] MODERATE (0.70–0.85): {moderate_params}")


def run_all_tests() -> None:
    test_event_sanity_check()
    test_ablation()
    test_coverage_audit()
    test_sensitivity_analysis()


if __name__ == "__main__":
    run_all_tests()
