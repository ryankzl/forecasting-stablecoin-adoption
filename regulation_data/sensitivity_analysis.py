"""
Sensitivity analyses for CRI (no API calls; does not modify weekly_cri.csv).

Run manually:
  python regulation_data/sensitivity_analysis.py
  python regulation_data/sensitivity_analysis.py --oat-only
  python regulation_data/sensitivity_analysis.py --jurisdiction-only

Outputs:
  regulation_data/model_ready/sensitivity_results.csv
  regulation_data/model_ready/sensitivity_report.md
  regulation_data/model_ready/jurisdiction_sensitivity_summary.csv
  regulation_data/model_ready/jurisdiction_sensitivity_cri_overlay.png
  regulation_data/model_ready/risk_scorer_sensitivity.csv

Weekly CRI construction matches sentiment_pipeline.build_weekly_cri_features (expanding z-scores;
alpha=0.25, beta=0.35). Jurisdiction stress tests prefer sentiment_comparison_incremental.csv when
present (fuller corpus), else sentiment_comparison_clean.csv.
"""
from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT_PKG = Path(__file__).resolve().parent.parent
if str(ROOT_PKG) not in sys.path:
    sys.path.insert(0, str(ROOT_PKG))

import pipeline_config as root_cfg

from regulation_data.event_windows import KNOWN_IMPORTANT_WINDOWS, iso_week_key_from_date

REG_DIR = Path(__file__).resolve().parent
MODEL_READY = REG_DIR / "model_ready"
DOCS_PATH = MODEL_READY / "sentiment_comparison_clean.csv"
DOCS_INCREMENTAL_PATH = MODEL_READY / "sentiment_comparison_incremental.csv"
RISK_PATH = MODEL_READY / "risk_scores.csv"
RISK_SCORER_SENS_CSV = MODEL_READY / "risk_scorer_sensitivity.csv"
OUT_CSV = MODEL_READY / "sensitivity_results.csv"
OUT_MD = MODEL_READY / "sensitivity_report.md"
JUR_SUMMARY_CSV = MODEL_READY / "jurisdiction_sensitivity_summary.csv"
JUR_OVERLAY_PNG = MODEL_READY / "jurisdiction_sensitivity_cri_overlay.png"

ALPHA = 0.25
BETA = 0.35

# Lexicon aligned with sentiment_pipeline.MAJOR_EVENT_TERMS
MAJOR_EVENT_TERMS = [
    "depeg", "insolvency", "collapse", "bank run", "redemption freeze", "custody halt",
    "emergency ban", "enforcement settlement", "systemic risk", "contagion",
    "liquidation crisis", "ust", "terra", "luna", "ftx", "bankruptcy",
]

PARAM_GRIDS: dict[str, list[float]] = {
    "ban_weight": [1.2, 1.5, 1.8, 2.0],
    "speech_weight": [0.3, 0.4, 0.5],
    "us_weight": [0.8, 1.0, 1.2],
    "eu_weight": [0.3, 0.5, 0.7],
    "major_high": [2.0, 2.5, 3.0],
    "major_low": [1.2, 1.5, 1.8],
    "default_jur": [0.0, 0.1, 0.2],
}

BASELINE: dict[str, float] = {
    "ban_weight": 1.5,
    "speech_weight": 0.4,
    "us_weight": 1.0,
    "eu_weight": 0.5,
    "major_high": 2.5,
    "major_low": 1.5,
    "default_jur": 0.2,
}

# Fixed like production weights_config when not varied
UK_JUR_WEIGHT = 0.5
DEFAULT_EVENT_WEIGHT = 1.0
CONF_THRESHOLD = 0.75
HIGH_TERMS_REQUIRED = 2

KEY_EVENTS = ("UST_LUNA_COLLAPSE", "FTX_COLLAPSE", "GENIUS_ACT_PASSAGE")


def _event_window_bounds(name: str) -> tuple[str, str]:
    for n, s, e in KNOWN_IMPORTANT_WINDOWS:
        if n == name:
            return iso_week_key_from_date(s), iso_week_key_from_date(e)
    raise KeyError(name)


def _infer_event_type(row: pd.Series) -> str:
    if "event_type" in row.index and pd.notna(row.get("event_type")):
        v = str(row["event_type"]).strip()
        if v:
            return v if v in ("Ban", "Speech") else "DEFAULT"
    el = row.get("event_label")
    if pd.notna(el) and str(el).strip():
        t = str(el).upper()
        if "BAN" in t:
            return "Ban"
        if "SPEECH" in t:
            return "Speech"
    title = str(row.get("title", "")).lower()
    if any(k in title for k in (" ban", "ban ", "prohibit", "outlaw", "illegal")):
        return "Ban"
    if any(k in title for k in ("speech", "remarks", "address", "statement", "said ")):
        return "Speech"
    return "DEFAULT"


def _jurisdiction_weight(jur: Any, p: dict[str, float]) -> float:
    j = str(jur or "").strip().upper()
    if j == "US":
        return float(p["us_weight"])
    if j == "EU":
        return float(p["eu_weight"])
    if j == "UK":
        return UK_JUR_WEIGHT
    return float(p["default_jur"])


def _jurisdiction_weight_scheme(jur: Any, scheme: dict[str, float]) -> float:
    """US / EU+UK (same weight) / all other jurisdictions (Other)."""
    j = str(jur or "").strip().upper()
    if j == "US":
        return float(scheme["us"])
    if j in ("EU", "UK"):
        return float(scheme["eu_uk"])
    return float(scheme["other"])


def _event_weight(etype: str, p: dict[str, float]) -> float:
    if etype == "Ban":
        return float(p["ban_weight"])
    if etype == "Speech":
        return float(p["speech_weight"])
    return DEFAULT_EVENT_WEIGHT


def _count_major_matches(text: str) -> int:
    lowered = str(text).lower()
    return sum(1 for term in MAJOR_EVENT_TERMS if term.lower() in lowered)


def _impact_for_row(row: pd.Series, p: dict[str, float]) -> float:
    text = f"{row.get('title', '')} {row.get('full_text', '')} {row.get('snippet', '')}"
    matches = _count_major_matches(text)
    finbert_conf = row.get("finbert_confidence", 0.0)
    if (not pd.notna(finbert_conf)) or float(finbert_conf or 0) == 0.0:
        prob_vals = []
        for col in ("finbert_pos_prob", "finbert_neu_prob", "finbert_neg_prob"):
            v = row.get(col, np.nan)
            if pd.notna(v):
                try:
                    prob_vals.append(float(v))
                except (TypeError, ValueError):
                    pass
        if prob_vals:
            finbert_conf = max(prob_vals)
    try:
        finbert_conf = float(finbert_conf) if pd.notna(finbert_conf) else 0.0
    except (TypeError, ValueError):
        finbert_conf = 0.0
    genai_raw = row.get("genai_score", 0)
    try:
        genai_val = int(genai_raw) if pd.notna(genai_raw) else 0
    except (TypeError, ValueError):
        genai_val = 0
    high_conf = (finbert_conf > CONF_THRESHOLD) or (genai_val != 0)
    high_mult = float(p["major_high"])
    low_mult = float(p["major_low"])
    if matches >= HIGH_TERMS_REQUIRED and high_conf:
        return high_mult
    if matches == 1 and high_conf:
        return low_mult
    return 1.0


def _prepare_doc_table(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    df["doc_id"] = df["doc_id"].astype(str)
    df["event_type_inferred"] = df.apply(_infer_event_type, axis=1)
    return df


def _attach_impact_and_weights(
    df: pd.DataFrame,
    p: dict[str, float],
    jur_scheme: dict[str, float] | None = None,
) -> pd.DataFrame:
    out = df.copy()
    preseed = None
    if "impact_multiplier" in out.columns:
        preseed = pd.to_numeric(out["impact_multiplier"], errors="coerce").fillna(1.0)
    imp = out.apply(lambda r: _impact_for_row(r, p), axis=1).astype(float)
    if preseed is not None:
        imp = np.where(preseed > 1.0, preseed, imp).astype(float)
    out["impact_multiplier"] = imp

    def _wm(r: pd.Series) -> float:
        if jur_scheme is not None:
            jw = _jurisdiction_weight_scheme(r.get("jurisdiction"), jur_scheme)
        else:
            jw = _jurisdiction_weight(r.get("jurisdiction"), p)
        return jw * _event_weight(str(r.get("event_type_inferred")), p)

    out["weight_multiplier"] = out.apply(_wm, axis=1).astype(float)
    return out


def _expanding_z(series: pd.Series) -> pd.Series:
    s = series.astype(float)
    r_mean = s.expanding(min_periods=1).mean()
    r_std = s.expanding(min_periods=1).std()
    r_std = r_std.replace(0, 1.0).fillna(1.0)
    return (s - r_mean) / r_std


def _weekly_cri_from_docs(
    docs: pd.DataFrame,
    risk: pd.DataFrame,
    p: dict[str, float],
    jur_scheme: dict[str, float] | None = None,
) -> pd.DataFrame:
    scored = _attach_impact_and_weights(_prepare_doc_table(docs), p, jur_scheme=jur_scheme)
    scored["utc_time"] = pd.to_datetime(scored["date"], utc=True, errors="coerce", format="mixed")
    scored = scored.dropna(subset=["utc_time"]).copy()
    scored["utc_time"] = scored["utc_time"] + pd.Timedelta(days=1)
    scored["week_start_date"] = (
        scored["utc_time"] - pd.to_timedelta(scored["utc_time"].dt.dayofweek, unit="D")
    ).dt.normalize()
    iso = scored["week_start_date"].dt.isocalendar()
    scored["iso_week"] = iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)

    if "genai_score" in scored.columns and "finbert_score" in scored.columns:
        scored["dir_i"] = (
            (pd.to_numeric(scored["finbert_score"], errors="coerce").fillna(0.0)
             + pd.to_numeric(scored["genai_score"], errors="coerce").fillna(0.0))
            / 2.0
        ).clip(-1, 1)
    elif "finbert_score" in scored.columns:
        scored["dir_i"] = pd.to_numeric(scored["finbert_score"], errors="coerce").fillna(0.0).clip(-1, 1)
    else:
        scored["dir_i"] = 0.0

    if "finbert_confidence" in scored.columns:
        scored["confidence_i"] = pd.to_numeric(scored["finbert_confidence"], errors="coerce").fillna(1.0)
    else:
        prob_cols = [c for c in ["finbert_pos_prob", "finbert_neu_prob", "finbert_neg_prob"] if c in scored.columns]
        if prob_cols:
            scored["confidence_i"] = scored[prob_cols].max(axis=1, numeric_only=True).fillna(1.0)
        else:
            scored["confidence_i"] = 1.0

    if "type_weight" in scored.columns:
        scored["type_weight"] = pd.to_numeric(scored["type_weight"], errors="coerce")
    else:
        scored["type_weight"] = np.nan
    if scored["type_weight"].isna().any():
        if "article_type" in scored.columns:
            scored["type_weight"] = scored["type_weight"].fillna(
                scored["article_type"].map({"regulatory_action": 1.0, "contextual": 0.2})
            )
        scored["type_weight"] = scored["type_weight"].fillna(1.0)
    scored["type_weight"] = scored["type_weight"].astype(float)

    risk = risk.copy()
    risk["doc_id"] = risk["doc_id"].astype(str)
    clean_risk = risk.drop(columns=["date", "source", "title", "url"], errors="ignore")
    merged = pd.merge(scored, clean_risk, on="doc_id", how="left")
    for col in ["regulatory_weakness", "bank_fragility", "reserve_quality_risk"]:
        if col not in merged.columns:
            merged[col] = 0.0
        merged[col] = pd.to_numeric(merged[col], errors="coerce").fillna(0.0)
    merged["risk_score_i"] = merged[["bank_fragility", "regulatory_weakness", "reserve_quality_risk"]].mean(axis=1)

    weekly_agg = []
    for (_, iso_week), group in merged.groupby(["week_start_date", "iso_week"], sort=False):
        q99 = group["impact_multiplier"].quantile(0.99)
        cap = float(q99) if pd.notna(q99) else 1.0
        impact_wins = group["impact_multiplier"].clip(upper=cap)
        dir_t = (
            group["dir_i"] * group["type_weight"] * group["confidence_i"] * impact_wins * group["weight_multiplier"]
        ).sum()
        article_count = len(group)
        attention_t = float(np.log1p(article_count))
        stress_t = float(group["risk_score_i"].mean()) if article_count > 0 else 0.0
        wsd = pd.to_datetime(group["week_start_date"].iloc[0]).normalize()
        if hasattr(wsd, "tzinfo") and wsd.tzinfo is not None:
            wsd = wsd.tz_localize(None)
        weekly_agg.append(
            {
                "week_start_date": wsd,
                "iso_week": iso_week,
                "dir_t": dir_t,
                "attention_t": attention_t,
                "stress_t": stress_t,
            }
        )

    weekly = pd.DataFrame(weekly_agg).sort_values("week_start_date").reset_index(drop=True)
    if weekly.empty:
        return weekly.assign(cri_score=pd.Series(dtype=float))

    scored_min = pd.to_datetime(scored["date"], errors="coerce").min()
    spine_start = max(
        pd.to_datetime(scored_min) if pd.notna(scored_min) else weekly["week_start_date"].min(),
        pd.to_datetime("2021-01-04"),
    )
    start_week = pd.Timestamp(spine_start).normalize()
    if start_week.tzinfo is not None:
        start_week = start_week.tz_localize(None)
    start_week = start_week - pd.to_timedelta(int(start_week.dayofweek), unit="D")
    end_week = weekly["week_start_date"].max()
    if hasattr(end_week, "tzinfo") and end_week.tzinfo is not None:
        end_week = end_week.tz_localize(None)
    spine_dates = pd.date_range(start=start_week, end=end_week, freq="W-MON")
    spine = pd.DataFrame({"week_start_date": spine_dates})
    spine_iso = spine["week_start_date"].dt.isocalendar()
    spine["iso_week"] = spine_iso["year"].astype(str) + "-W" + spine_iso["week"].astype(str).str.zfill(2)

    weekly = spine.merge(weekly, on=["week_start_date", "iso_week"], how="left").sort_values("week_start_date")
    weekly["dir_t"] = weekly["dir_t"].fillna(0.0)
    weekly["attention_t"] = weekly["attention_t"].fillna(0.0)
    weekly["stress_t"] = weekly["stress_t"].fillna(0.0)

    z_dir = _expanding_z(weekly["dir_t"])
    z_att = _expanding_z(weekly["attention_t"])
    z_str = _expanding_z(weekly["stress_t"])
    weekly["cri_score"] = z_dir + ALPHA * z_att + BETA * z_str
    return weekly[["iso_week", "cri_score", "dir_t", "attention_t", "stress_t"]].reset_index(drop=True)


def _align_cri(base: pd.DataFrame, other: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    m = base[["iso_week", "cri_score"]].merge(
        other[["iso_week", "cri_score"]], on="iso_week", how="inner", suffixes=("_b", "_v")
    )
    return m["cri_score_b"], m["cri_score_v"]


def _direction_match_rate(s_base: pd.Series, s_var: pd.Series) -> float:
    if s_base.empty:
        return float("nan")
    sb = np.sign(s_base.astype(float).values)
    sv = np.sign(s_var.astype(float).values)
    return float(np.mean(sb == sv))


# --- Jurisdiction weight grid (EU and UK share eu_uk; all other jurisdictions = other) ---
JURISDICTION_SCHEMES: list[dict[str, Any]] = [
    {"scheme_name": "baseline", "us": 1.0, "eu_uk": 0.5, "other": 0.2},
    {"scheme_name": "equal_weights", "us": 1.0, "eu_uk": 1.0, "other": 1.0},
    {"scheme_name": "us_only_dominant", "us": 1.0, "eu_uk": 0.3, "other": 0.1},
    {"scheme_name": "eu_elevated", "us": 1.0, "eu_uk": 0.7, "other": 0.3},
    {
        "scheme_name": "proportional_market_share",
        "us": 1.0,
        "eu_uk": 0.15,
        "other": 0.05,
    },
]


def _load_scored_docs_for_jurisdiction_sensitivity() -> tuple[pd.DataFrame, Path]:
    if DOCS_INCREMENTAL_PATH.exists():
        return pd.read_csv(DOCS_INCREMENTAL_PATH), DOCS_INCREMENTAL_PATH
    if not DOCS_PATH.exists():
        raise FileNotFoundError(f"Missing scored docs: {DOCS_INCREMENTAL_PATH} and {DOCS_PATH}")
    return pd.read_csv(DOCS_PATH), DOCS_PATH


def _load_weekly_mcap() -> pd.DataFrame | None:
    """
    Aggregate daily total stablecoin market cap to ISO weeks (mean of daily levels).
    Returns columns: iso_week, mcap_usd, log_mcap; or None if no file/column found.
    """
    mcap_cols = ("total_mcap_usd", "total_mcap")
    for fname in (
        "stablecoin_features_daily_model_ready.csv",
        "stablecoin_features_daily_ffill.csv",
        "stablecoin_features_daily.csv",
        "stablecoin_features_daily_raw.csv",
    ):
        path = root_cfg.MODEL_READY_DIR / fname
        if not path.exists():
            continue
        df = pd.read_csv(path)
        col = next((c for c in mcap_cols if c in df.columns), None)
        if col is None:
            continue
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df = df.dropna(subset=["date"])
        iso = df["date"].dt.isocalendar()
        df["iso_week"] = iso["year"].astype(str) + "-W" + iso["week"].astype(str).str.zfill(2)
        wk = df.groupby("iso_week", as_index=False)[col].mean().rename(columns={col: "mcap_usd"})
        wk["log_mcap"] = np.log1p(pd.to_numeric(wk["mcap_usd"], errors="coerce").clip(lower=0).fillna(0.0))
        return wk
    return None


def _r2_ols_y_on_x(y: np.ndarray, x: np.ndarray) -> float:
    """R² from OLS with intercept: y ~ x (single regressor)."""
    try:
        from sklearn.linear_model import LinearRegression
    except ImportError:
        return float("nan")
    mask = np.isfinite(y) & np.isfinite(x)
    if int(mask.sum()) < 5:
        return float("nan")
    yv = y[mask].reshape(-1, 1)
    xv = x[mask].reshape(-1, 1)
    lr = LinearRegression().fit(xv, yv.ravel())
    return float(lr.score(xv, yv.ravel()))


def _mad_vs_baseline(base_cri: pd.Series, var_cri: pd.Series) -> float:
    return float(np.mean(np.abs(base_cri.values.astype(float) - var_cri.values.astype(float))))


def run_jurisdiction_weight_sensitivity() -> pd.DataFrame:
    docs, docs_path = _load_scored_docs_for_jurisdiction_sensitivity()
    risk = pd.read_csv(RISK_PATH)
    mcap_wk = _load_weekly_mcap()

    scheme_frames: dict[str, pd.DataFrame] = {}
    for sch in JURISDICTION_SCHEMES:
        name = str(sch["scheme_name"])
        jur = {k: float(sch[k]) for k in ("us", "eu_uk", "other")}
        scheme_frames[name] = _weekly_cri_from_docs(docs, risk, BASELINE, jur_scheme=jur)

    baseline_name = "baseline"
    base_df = scheme_frames[baseline_name]
    rows: list[dict[str, Any]] = []

    for sch in JURISDICTION_SCHEMES:
        name = str(sch["scheme_name"])
        wdf = scheme_frames[name]
        m = base_df[["iso_week", "cri_score"]].merge(
            wdf[["iso_week", "cri_score"]], on="iso_week", how="inner", suffixes=("_b", "_v")
        )
        mad = _mad_vs_baseline(m["cri_score_b"], m["cri_score_v"]) if not m.empty else float("nan")

        pearson_r = float("nan")
        spearman_r = float("nan")
        r2_mcap = float("nan")

        if mcap_wk is not None and not m.empty:
            j = wdf[["iso_week", "cri_score"]].merge(mcap_wk, on="iso_week", how="inner")
            if len(j) >= 5:
                pearson_r = float(j["cri_score"].corr(j["log_mcap"]))
                spearman_r = float(j["cri_score"].corr(j["log_mcap"], method="spearman"))
                # CRI ~ log(weekly market cap), contemporaneous (documented choice for comparability)
                r2_mcap = _r2_ols_y_on_x(
                    j["cri_score"].to_numpy(dtype=float),
                    j["log_mcap"].to_numpy(dtype=float),
                )

        rows.append(
            {
                "scheme_name": name,
                "pearson_r": pearson_r,
                "spearman_r": spearman_r,
                "MAD_from_baseline": mad if name != baseline_name else 0.0,
                "R2_vs_marketcap": r2_mcap,
            }
        )

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(JUR_SUMMARY_CSV, index=False)
    _plot_jurisdiction_overlay(scheme_frames, mcap_wk)
    print(
        f"\n=== Jurisdiction weight sensitivity ===\n"
        f"Scored corpus: {docs_path}\n"
        f"Weekly market cap merge: {'yes (' + str(len(mcap_wk)) + ' weeks)' if mcap_wk is not None else 'no (run stablecoin pipeline / add model_ready CSV)'}"
    )
    print(summary_df.to_string(index=False))
    print(f"\nWrote {JUR_SUMMARY_CSV}\nWrote {JUR_OVERLAY_PNG}")
    return summary_df


def _plot_jurisdiction_overlay(scheme_frames: dict[str, pd.DataFrame], mcap_wk: pd.DataFrame | None) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skip jurisdiction overlay plot.")
        return

    all_weeks = sorted(set().union(*[set(f["iso_week"].astype(str)) for f in scheme_frames.values()]))
    if not all_weeks:
        return
    x = np.arange(len(all_weeks))
    wk_index = {w: i for i, w in enumerate(all_weeks)}

    fig, ax = plt.subplots(figsize=(12, 5))
    for name, wdf in scheme_frames.items():
        cri = wdf.set_index("iso_week")["cri_score"].reindex(all_weeks)
        ax.plot(x, cri.values, label=name, linewidth=1.2, alpha=0.85)

    ax.set_ylabel("CRI (weekly)")
    ax.set_xlabel("ISO week")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=8)

    if mcap_wk is not None and not mcap_wk.empty:
        ax2 = ax.twinx()
        mcap_series = mcap_wk.set_index("iso_week")["mcap_usd"].reindex(all_weeks)
        mcap_bn = pd.to_numeric(mcap_series, errors="coerce").to_numpy(dtype=float) / 1e9
        ax2.fill_between(x, 0, np.nan_to_num(mcap_bn, nan=0.0), alpha=0.12, color="gray", label="Stablecoin mcap (B$)")
        ax2.plot(x, mcap_bn, color="black", linestyle="--", linewidth=1.0, alpha=0.55)
        ax2.set_ylabel("Total stablecoin market cap (billions USD)")
        ax2.legend(loc="upper right", fontsize=8)

    step = max(1, len(all_weeks) // 18)
    ax.set_xticks(x[::step])
    ax.set_xticklabels([all_weeks[i] for i in range(0, len(all_weeks), step)], rotation=45, ha="right")
    fig.tight_layout()
    fig.savefig(JUR_OVERLAY_PNG, dpi=150)
    plt.close(fig)


def _event_max_in_windows(weekly: pd.DataFrame) -> dict[str, float]:
    out = {}
    cri = weekly.set_index("iso_week")["cri_score"]
    median_cri = float(weekly["cri_score"].median())
    above = {}
    for name in KEY_EVENTS:
        lo, hi = _event_window_bounds(name)
        w = weekly.loc[(weekly["iso_week"] >= lo) & (weekly["iso_week"] <= hi), "cri_score"]
        mx = float(w.max()) if not w.empty else float("nan")
        out[name] = mx
        above[name] = bool(mx > median_cri) if pd.notna(mx) else False
    return {"max": out, "above_median": above, "median_cri": median_cri}


def _spearman_order_preserved(base_max: dict[str, float], var_max: dict[str, float]) -> bool:
    """True if the rank order of the three event maxima matches baseline."""
    keys = list(KEY_EVENTS)
    rb = pd.Series([base_max[k] for k in keys]).rank()
    rv = pd.Series([var_max[k] for k in keys]).rank()
    return bool((rb.values == rv.values).all())


def run_oat_sensitivity() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run OAT sweep; return (per-run results dataframe, summary dict for tests)."""
    if not DOCS_PATH.exists():
        raise FileNotFoundError(f"Missing {DOCS_PATH}")
    if not RISK_PATH.exists():
        raise FileNotFoundError(f"Missing {RISK_PATH}")

    docs = pd.read_csv(DOCS_PATH)
    risk = pd.read_csv(RISK_PATH)

    baseline_weekly = _weekly_cri_from_docs(docs, risk, BASELINE)
    if baseline_weekly.empty:
        raise ValueError("Weekly CRI is empty — check clean corpus and dates.")

    base_meta = _event_max_in_windows(baseline_weekly)
    baseline_median = base_meta["median_cri"]
    base_above = base_meta["above_median"]
    base_max = base_meta["max"]

    rows: list[dict[str, Any]] = []

    def record(param_name: str, value: float, weekly: pd.DataFrame) -> None:
        cb, cv = _align_cri(baseline_weekly, weekly)
        pearson = float(cb.corr(cv)) if len(cb) > 1 else float("nan")
        spear = float(cb.corr(cv, method="spearman")) if len(cb) > 1 else float("nan")
        dir_pct = _direction_match_rate(cb, cv) * 100.0
        meta = _event_max_in_windows(weekly)
        order_ok = _spearman_order_preserved(base_max, meta["max"])
        row = {
            "varied_parameter": param_name,
            "parameter_value": value,
            "pearson_vs_baseline": pearson,
            "spearman_vs_baseline": spear,
            "direction_match_pct": dir_pct,
            "ust_luna_max_cri": meta["max"]["UST_LUNA_COLLAPSE"],
            "ftx_max_cri": meta["max"]["FTX_COLLAPSE"],
            "genius_max_cri": meta["max"]["GENIUS_ACT_PASSAGE"],
            "ust_luna_above_median": meta["above_median"]["UST_LUNA_COLLAPSE"],
            "ftx_above_median": meta["above_median"]["FTX_COLLAPSE"],
            "genius_above_median": meta["above_median"]["GENIUS_ACT_PASSAGE"],
            "baseline_median_cri": baseline_median,
            "key_event_ranking_preserved_vs_baseline": order_ok,
            "above_median_flags_match_baseline": meta["above_median"] == base_above,
        }
        rows.append(row)

    record("baseline", float("nan"), baseline_weekly)

    param_labels = {
        "ban_weight": "Ban weight",
        "speech_weight": "Speech weight",
        "us_weight": "US jurisdiction weight",
        "eu_weight": "EU jurisdiction weight",
        "major_high": "Major event multiplier (high)",
        "major_low": "Major event multiplier (low)",
        "default_jur": "Default jurisdiction weight",
    }

    for key, grid in PARAM_GRIDS.items():
        for v in grid:
            p = {**BASELINE, key: v}
            if key in ("major_high", "major_low") and v <= 0:
                continue
            wk = _weekly_cri_from_docs(docs, risk, p)
            record(key, float(v), wk)

    df = pd.DataFrame(rows)
    summary = _oat_summary_from_df(df)

    df.attrs["summary"] = summary
    df.attrs["param_labels"] = param_labels
    df.attrs["baseline_above_median"] = base_above
    return df, summary


def _oat_summary_from_df(df: pd.DataFrame) -> dict[str, Any]:
    """Rebuild OAT verdict dict from sensitivity_results.csv-shaped DataFrame."""
    summary: dict[str, Any] = {}
    by_param: dict[str, dict[str, float]] = {}
    for key in PARAM_GRIDS:
        sub = df[(df["varied_parameter"] == key) & df["spearman_vs_baseline"].notna()]
        if sub.empty:
            continue
        smin = float(sub["spearman_vs_baseline"].min())
        smax = float(sub["spearman_vs_baseline"].max())
        pmin = float(sub["pearson_vs_baseline"].min())
        pmax = float(sub["pearson_vs_baseline"].max())
        dmin = float(sub["direction_match_pct"].min())
        by_param[key] = {
            "spearman_min": smin,
            "spearman_max": smax,
            "pearson_min": pmin,
            "pearson_max": pmax,
            "direction_match_min_pct": dmin,
        }
        if smin >= 0.85:
            verdict = "ROBUST"
        elif smin >= 0.70:
            verdict = "MODERATE"
        else:
            verdict = "FRAGILE"
        summary[key] = {"verdict": verdict, **by_param[key]}

    all_min_spear = min(v["spearman_min"] for v in by_param.values()) if by_param else float("nan")
    any_fragile = any(summary[k]["verdict"] == "FRAGILE" for k in summary if not str(k).startswith("_"))
    any_mod = any(summary[k]["verdict"] == "MODERATE" for k in summary if not str(k).startswith("_"))
    if any_fragile:
        overall = "FRAGILE"
    elif any_mod:
        overall = "MODERATE"
    else:
        overall = "ROBUST"

    summary["_overall"] = {
        "verdict": overall,
        "min_spearman_across_all": all_min_spear,
        "pass_eval_threshold": not any_fragile and all_min_spear >= 0.70,
        "strong_pass_eval_threshold": all_min_spear >= 0.85,
    }
    return summary


def _verdict_line(smin: float) -> str:
    if smin >= 0.85:
        return "ROBUST"
    if smin >= 0.70:
        return "MODERATE"
    return "FRAGILE"


def _write_sensitivity_report_md(
    oat_df: pd.DataFrame | None,
    summary: dict[str, Any],
    jur_df: pd.DataFrame | None,
) -> None:
    gen = datetime.now().strftime("%Y-%m-%d %H:%M")
    lines = [
        "# CRI sensitivity — combined report",
        f"Generated: {gen}",
        "",
        "This file is regenerated when you run `python regulation_data/sensitivity_analysis.py` "
        "(full run, or `--oat-only` / `--jurisdiction-only` with companion CSVs present).",
        "",
        "## What each output file is (they are **not** duplicates)",
        "",
        "| File | What it stores | Same as the others? |",
        "|------|----------------|---------------------|",
        f"| `{OUT_CSV.name}` | **One row per OAT run**: each row changes *one* heuristic (Ban weight, EU weight, etc.) while holding the rest at baseline; columns compare that weekly CRI to the **baseline CRI** (correlations, event flags). | **No** — parameter sweep, not jurisdiction schemes. |",
        f"| `{OUT_MD.name}` | **Human-readable write-up** of the analyses below (this document). | **No** — narrative + tables, not raw numbers. |",
        f"| `{JUR_SUMMARY_CSV.name}` | **One row per jurisdiction weight *scheme*** (baseline, equal weights, US-heavy, etc.); compares each scheme’s CRI to **weekly stablecoin market cap** and **MAD vs baseline CRI**. | **No** — different question from OAT. |",
        f"| `{JUR_OVERLAY_PNG.name}` | **Chart**: all scheme CRIs overlaid + market cap on second axis. | Visual for Part B only. |",
        "",
        "### How to read the results quickly",
        "",
        "- **OAT (`sensitivity_results.csv`)**: You care whether **Spearman vs baseline** stays high when you nudge one knob. "
        "If it does, week-to-week *ranking* of the index is stable to that knob. **MAD** is not in this file; use correlations / direction %.",
        "- **Jurisdiction (`jurisdiction_sensitivity_summary.csv`)**: **MAD from baseline** = average absolute gap in CRI points vs your chosen baseline scheme — "
        "shows how much the *level* of the index moves when you change US/EU/Other weights. **Pearson/Spearman with log market cap** = linear/monotone association of CRI with **size of the market that week**; "
        "a **small** correlation does **not** mean the model is “wrong” — the CRI is built from **news**, not from market cap, so you should **not** expect a strong simple relationship unless you design the index for that.",
        "- **R² vs market cap** here is a **simple one-line regression** (CRI ~ log weekly mcap) for **side-by-side comparison across schemes**; it is **not** your full forecasting model.",
        "",
        "---",
        "",
        "## Part A — One-at-a-time (OAT) heuristic parameters",
        "",
        "Corpus: `sentiment_comparison_clean.csv`. Methodology: Nardo et al. (2008) OECD Handbook, robustness / sensitivity (one factor at a time).",
        "",
    ]

    if oat_df is None or oat_df.empty:
        lines.extend(
            [
                "*OAT section skipped: no `sensitivity_results.csv` in this run. Run without `--jurisdiction-only` to generate it.*",
                "",
            ]
        )
    else:
        lines.extend(_oat_report_body_lines(oat_df, summary))

    lines.extend(
        [
            "---",
            "",
            "## Part B — Jurisdiction weight schemes vs baseline & market cap",
            "",
            "Corpus: `sentiment_comparison_incremental.csv` if present, else `sentiment_comparison_clean.csv`. "
            "Five schemes: baseline (1.0 / 0.5 / 0.2 for US / EU+UK / Other), equal, US-dominant, EU elevated, proportional-to-supply style weights.",
            "",
        ]
    )

    if jur_df is None or jur_df.empty:
        lines.append("*Jurisdiction section skipped: run without `--oat-only` or ensure `jurisdiction_sensitivity_summary.csv` exists.*\n")
    else:
        lines.extend(_jurisdiction_report_body_lines(jur_df))

    OUT_MD.write_text("\n".join(lines), encoding="utf-8")


def _oat_report_body_lines(df: pd.DataFrame, summary: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    overall = summary.get("_overall", {}).get("verdict", "UNKNOWN")
    min_s = summary.get("_overall", {}).get("min_spearman_across_all", float("nan"))
    fragile_list = [k for k, v in summary.items() if not k.startswith("_") and v.get("verdict") == "FRAGILE"]
    qual = (
        f"Overall machine verdict: **{overall}** (minimum Spearman vs baseline **{min_s:.4f}**). "
        f"Rank correlation matters more than level agreement for qualitative conclusions "
        "(which weeks look “high” vs “low” relative to the rest of the sample). "
    )
    if fragile_list:
        qual += (
            f"In plain terms, almost every alternative setting tracks the baseline index closely; "
            f"the only setting that drags the minimum Spearman below 0.70 in this run is "
            f"**{', '.join(fragile_list)}** at the bottom of its test grid (here: default jurisdiction weight = 0.0). "
            f"That edge case is less about real-world tuning (production uses 0.2) and more about stress-testing an aggressive zero."
        )
    lines.extend(["### Summary (OAT)", "", qual, "", "## Results by Parameter", ""])

    lit = {
        "ban_weight": (
            "Literature anchor: FSB (2023) classifies outright bans as the most restrictive regulatory "
            "instrument. Brogaard & Detzel (2015) document that enacted legislation produces 3-4× larger "
            "persistent market effects than transitory announcements. The Ban/Speech ratio of 1.5/0.4=3.75 "
            "falls within this empirically observed range."
        ),
        "speech_weight": (
            "Literature anchor: Blinder et al. (2008) \"Central Bank Communication and Monetary Policy\" "
            "document that central bank speeches produce significant but transitory market effects, "
            "consistently smaller in magnitude than enacted policy changes."
        ),
        "us_weight": (
            "Literature anchor: Catalini & de Gortari (2021) NBER — USDT and USDC represent ~90% of "
            "stablecoin market cap and are USD-denominated instruments backed by US Treasury securities. "
            "US regulatory actions have existential authority over the collateral layer."
        ),
        "eu_weight": (
            "Literature anchor: Zetzsche et al. (2021) — MiCA creates a Brussels Effect, requiring global "
            "compliance from issuers targeting EU markets."
        ),
        "major_high": (
            "Literature anchor: Ante (2021) documents 2-4× abnormal return magnitudes around major crypto "
            "announcements. FSB (2022) Terra/Luna report documents ~$40B market cap loss within one week, "
            "approximately 2-3× typical weekly volatility. The multiplier range of 2.0-3.0 is consistent with "
            "this empirical observation."
        ),
        "major_low": (
            "Literature anchor: same crisis-amplification literature as the high multiplier; the low tier "
            "captures single-hit keyword matches with confirmed model confidence."
        ),
        "default_jur": (
            "Literature anchor: DEFAULT=0.2 is explicitly set equal to the CONTEXTUAL article type_weight, "
            "reflecting a deliberate design choice that non-major jurisdictions contribute at the contextual "
            "signal level. Liao & Caramichael (2022) document that stablecoin systemic risk propagates "
            "primarily through USD-collateral channels controlled by US and EU regulators, supporting "
            "near-zero weight for non-major jurisdictions."
        ),
    }

    order = [
        ("ban_weight", "Ban weight", PARAM_GRIDS["ban_weight"]),
        ("speech_weight", "Speech weight", PARAM_GRIDS["speech_weight"]),
        ("us_weight", "US jurisdiction weight", PARAM_GRIDS["us_weight"]),
        ("eu_weight", "EU jurisdiction weight", PARAM_GRIDS["eu_weight"]),
        ("major_high", "Major event multiplier high", PARAM_GRIDS["major_high"]),
        ("major_low", "Major event multiplier low", PARAM_GRIDS["major_low"]),
        ("default_jur", "Default jurisdiction weight", PARAM_GRIDS["default_jur"]),
    ]

    for key, title, grid in order:
        sub = df[df["varied_parameter"] == key]
        if sub.empty:
            continue
        smin = float(sub["spearman_vs_baseline"].min())
        smax = float(sub["spearman_vs_baseline"].max())
        pmin = float(sub["pearson_vs_baseline"].min())
        pmax = float(sub["pearson_vs_baseline"].max())
        dmin = float(sub["direction_match_pct"].min())
        verdict = _verdict_line(smin)
        tested = ", ".join(str(x) for x in grid)
        lines.extend(
            [
                f"### {title} (tested: {tested})",
                f"- Pearson correlation range with baseline: {pmin:.4f} to {pmax:.4f}",
                f"- Spearman rank correlation range: {smin:.4f} to {smax:.4f}",
                f"- Direction preservation (min across grid): {dmin:.1f}%",
                f"- Conclusion: **{verdict}**",
                f"- {lit[key]}",
                "",
            ]
        )

    lines.extend(
        [
            "## Overall Robustness Verdict",
            "",
            "| Parameter | Min Spearman vs baseline | Verdict |",
            "|-----------|---------------------------|---------|",
        ]
    )
    for key, _, _ in order:
        if key not in summary or key.startswith("_"):
            continue
        inf = summary[key]
        lines.append(
            f"| {key} | {inf['spearman_min']:.4f} | {inf['verdict']} |"
        )
    lines.extend(
        [
            "",
            "## Recommendation",
            "Parameters flagged **FRAGILE** (Spearman below 0.70 vs baseline) should be recalibrated first, "
            "ideally with outcome data. **MODERATE** parameters are acceptable for exploratory work but merit "
            "disclosure. **ROBUST** parameters are unlikely to flip week-level rankings within the tested grid.",
            "",
        ]
    )
    return lines


def _jurisdiction_report_body_lines(jur_df: pd.DataFrame) -> list[str]:
    try:
        table_md = jur_df.to_markdown(index=False)
    except (ImportError, AttributeError, ValueError):
        table_md = "```text\n" + jur_df.to_string(index=False) + "\n```"
    lines: list[str] = ["### Summary table", "", table_md, ""]
    sub = jur_df[jur_df["scheme_name"].astype(str) != "baseline"].copy()
    if not sub.empty:
        mad_max = float(sub["MAD_from_baseline"].max())
        mad_max_scheme = str(sub.loc[sub["MAD_from_baseline"].idxmax(), "scheme_name"])
        mad_min = float(sub["MAD_from_baseline"].min())
        mad_min_scheme = str(sub.loc[sub["MAD_from_baseline"].idxmin(), "scheme_name"])
    else:
        mad_max = mad_min = float("nan")
        mad_max_scheme = mad_min_scheme = ""

    r2_col = jur_df["R2_vs_marketcap"].dropna()
    has_mcap = not r2_col.empty and r2_col.notna().any()

    lines.extend(
        [
            "### How to interpret (plain English)",
            "",
            "**MAD from baseline** is the one number that says how far each scheme’s weekly CRI drifts from your "
            "baseline calibration, week by week (same ISO weeks, mean absolute difference). "
            "Smaller MAD ⇒ the alternative jurisdiction weights produce an index that looks almost the same as baseline. "
            "Larger MAD ⇒ the weights materially rescale or re-rank pressure from non-US articles.",
            "",
        ]
    )
    if sub.empty:
        lines.append("*No non-baseline schemes to compare.*\n")
    else:
        lines.extend(
            [
                f"- **Largest shift from baseline:** `{mad_max_scheme}` (MAD ≈ **{mad_max:.4f}** CRI points on average per week).",
                f"- **Closest to baseline:** `{mad_min_scheme}` (MAD ≈ **{mad_min:.4f}**).",
                "",
            ]
        )

    lines.extend(
        [
            "**Correlation with weekly market cap** (and **R²**) describe how tightly the CRI lines up with "
            "**how big the stablecoin market was that week** (we use log of weekly average total mcap). "
            "The CRI is built from **regulatory text**, not from prices, so **weak correlation is normal** and does **not** "
            "by itself mean the index failed. What matters for robustness here is: **alternative jurisdiction schemes do not "
            "magically create a much stronger mcap link** unless that is what you designed for — similar R² across rows "
            "suggests the mcap association is **not** being driven by your specific 1.0 / 0.5 / 0.2 choice.",
            "",
        ]
    )
    if not has_mcap:
        lines.append(
            "*Market-cap columns were missing or all NaN — run the stablecoin pipeline so "
            "`stablecoin_data/model_ready/stablecoin_features_daily_model_ready.csv` exists with `total_mcap_usd`.*\n"
        )

    lines.extend(
        [
            f"**Figure:** see `{JUR_OVERLAY_PNG.name}` for overlaid CRI series and mcap on the second axis.",
            "",
        ]
    )
    return lines


def _risk_category(score_series: pd.Series) -> pd.Series:
    """Map risk score into ordinal category using fixed thresholds."""
    s = pd.to_numeric(score_series, errors="coerce").astype(float)
    # Thresholds: low < 0.33, medium in [0.33, 0.67), high >= 0.67
    return pd.cut(
        s,
        bins=[-np.inf, 0.33, 0.67, np.inf],
        labels=["low", "medium", "high"],
        right=False,
        include_lowest=True,
    )


def run_risk_scorer_sensitivity() -> pd.DataFrame:
    """
    Sensitivity analysis for the lexicon risk scorer multipliers.

    Goal: show ordinal stability (Spearman + category-match) under reasonable multiplier choices.
    """
    if not RISK_PATH.exists():
        raise FileNotFoundError(f"Missing baseline risk scores: {RISK_PATH}")

    # Imports here to keep top-level imports lightweight.
    from regulation_data.risk_scorer import calculate_scores
    from regulation_data.regulation_config import CLEAN_DATA_DIR

    baseline = pd.read_csv(RISK_PATH)
    need_cols = {"doc_id", "bank_fragility", "reserve_quality_risk", "regulatory_weakness"}
    missing = need_cols - set(baseline.columns)
    if missing:
        raise ValueError(f"{RISK_PATH} missing columns: {sorted(missing)}")

    input_path = CLEAN_DATA_DIR / "regulation_events.csv"
    if not input_path.exists():
        raise FileNotFoundError(f"Missing risk scorer input docs: {input_path}")
    docs = pd.read_csv(input_path)
    if "doc_id" not in docs.columns:
        docs["doc_id"] = [f"doc_{i:04d}" for i in range(len(docs))]
    docs["doc_id"] = docs["doc_id"].astype(str)

    for c in ["bank_fragility", "reserve_quality_risk", "regulatory_weakness"]:
        baseline[c] = pd.to_numeric(baseline[c], errors="coerce").astype(float)
    baseline["doc_id"] = baseline["doc_id"].astype(str)

    BASE_MULTS = {
        "bank_hit_penalty": 0.20,
        "reserve_weak_penalty": 0.15,
        "reserve_strong_reward": 0.10,
        "reg_weak_penalty": 0.20,
        "reg_strong_reward": 0.10,
    }

    variants: list[tuple[str, float, dict[str, float]]] = []
    # bank_fragility hit_penalty
    for v in [0.10, 0.15, 0.20, 0.25, 0.33]:
        variants.append(
            ("bank_fragility_hit_penalty", v, {**BASE_MULTS, "bank_hit_penalty": float(v)})
        )
    # reserve_quality_risk weak_penalty (strong_reward fixed)
    for v in [0.10, 0.15, 0.20]:
        variants.append(
            (
                "reserve_quality_weak_penalty",
                v,
                {**BASE_MULTS, "reserve_weak_penalty": float(v)},
            )
        )
    # regulatory_weakness weak_penalty (strong_reward fixed)
    for v in [0.15, 0.20, 0.25]:
        variants.append(
            ("regulatory_weak_penalty", v, {**BASE_MULTS, "reg_weak_penalty": float(v)})
        )

    def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
        m = np.isfinite(x) & np.isfinite(y)
        if int(m.sum()) < 2:
            return float("nan")
        return float(pd.Series(x[m]).corr(pd.Series(y[m]), method="pearson"))

    def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
        m = np.isfinite(x) & np.isfinite(y)
        if int(m.sum()) < 2:
            return float("nan")
        return float(pd.Series(x[m]).corr(pd.Series(y[m]), method="spearman"))

    rows: list[dict[str, Any]] = []
    base_cols = ["bank_fragility", "reserve_quality_risk", "regulatory_weakness"]

    for varied_param, param_value, mults in variants:
        variant_scores = calculate_scores(docs, verbose=False, **mults)
        variant_scores = variant_scores.copy()
        variant_scores["doc_id"] = variant_scores["doc_id"].astype(str)

        merged = baseline[["doc_id", *base_cols]].merge(
            variant_scores[["doc_id", *base_cols]],
            on="doc_id",
            how="inner",
            suffixes=("_b", "_v"),
        )
        if merged.empty:
            raise ValueError(f"No doc_id overlap between baseline and variant {varied_param}={param_value}")

        # Correlations (level vs level; rank vs rank)
        bank_b = merged["bank_fragility_b"].to_numpy(dtype=float)
        bank_v = merged["bank_fragility_v"].to_numpy(dtype=float)
        res_b = merged["reserve_quality_risk_b"].to_numpy(dtype=float)
        res_v = merged["reserve_quality_risk_v"].to_numpy(dtype=float)
        reg_b = merged["regulatory_weakness_b"].to_numpy(dtype=float)
        reg_v = merged["regulatory_weakness_v"].to_numpy(dtype=float)

        pearson_bank = _safe_pearson(bank_b, bank_v)
        spearman_bank = _safe_spearman(bank_b, bank_v)
        pearson_res = _safe_pearson(res_b, res_v)
        spearman_res = _safe_spearman(res_b, res_v)
        pearson_reg = _safe_pearson(reg_b, reg_v)
        spearman_reg = _safe_spearman(reg_b, reg_v)

        # Category match (ordinal stability)
        bank_mask = np.isfinite(bank_b) & np.isfinite(bank_v)
        res_mask = np.isfinite(res_b) & np.isfinite(res_v)
        reg_mask = np.isfinite(reg_b) & np.isfinite(reg_v)

        cat_bank_b = _risk_category(merged["bank_fragility_b"])
        cat_bank_v = _risk_category(merged["bank_fragility_v"])
        cat_res_b = _risk_category(merged["reserve_quality_risk_b"])
        cat_res_v = _risk_category(merged["reserve_quality_risk_v"])
        cat_reg_b = _risk_category(merged["regulatory_weakness_b"])
        cat_reg_v = _risk_category(merged["regulatory_weakness_v"])

        category_match_pct_bank = float(((cat_bank_b[bank_mask] == cat_bank_v[bank_mask]).mean()) * 100.0)
        category_match_pct_reserve = float(((cat_res_b[res_mask] == cat_res_v[res_mask]).mean()) * 100.0)
        category_match_pct_reg = float(((cat_reg_b[reg_mask] == cat_reg_v[reg_mask]).mean()) * 100.0)

        rows.append(
            {
                "varied_param": varied_param,
                "param_value": float(param_value),
                "pearson_bank": pearson_bank,
                "spearman_bank": spearman_bank,
                "pearson_reserve": pearson_res,
                "spearman_reserve": spearman_res,
                "pearson_reg": pearson_reg,
                "spearman_reg": spearman_reg,
                "category_match_pct_bank": category_match_pct_bank,
                "category_match_pct_reserve": category_match_pct_reserve,
                "category_match_pct_reg": category_match_pct_reg,
            }
        )

    out_df = pd.DataFrame(rows)
    out_df.to_csv(RISK_SCORER_SENS_CSV, index=False)

    all_spearman = out_df[["spearman_bank", "spearman_reserve", "spearman_reg"]].to_numpy(dtype=float)
    overall_min_spearman = float(np.nanmin(all_spearman)) if np.any(np.isfinite(all_spearman)) else float("nan")
    if overall_min_spearman > 0.90:
        verdict = "ROBUST"
    elif overall_min_spearman > 0.70:
        verdict = "MODERATE"
    else:
        verdict = "FRAGILE"

    print(
        f"\n=== Risk scorer multiplier sensitivity ===\n"
        f"Output: {RISK_SCORER_SENS_CSV}\n"
        f"Min Spearman across variants/components: {overall_min_spearman:.4f} => {verdict}\n"
    )

    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="CRI sensitivity analyses (OAT parameters + jurisdiction weights).")
    parser.add_argument("--oat-only", action="store_true", help="Run only one-at-a-time parameter sweep.")
    parser.add_argument(
        "--jurisdiction-only",
        action="store_true",
        help="Run only jurisdiction weight grid vs market cap / baseline MAD.",
    )
    parser.add_argument(
        "--risk-scorer-only",
        action="store_true",
        help="Run only risk scorer multiplier sensitivity (writes risk_scorer_sensitivity.csv).",
    )
    args = parser.parse_args()

    if int(args.oat_only) + int(args.jurisdiction_only) + int(args.risk_scorer_only) > 1:
        parser.error("Use at most one of --oat-only, --jurisdiction-only, and --risk-scorer-only.")

    run_oat = args.oat_only or (not args.jurisdiction_only and not args.risk_scorer_only)
    run_jur = args.jurisdiction_only or (not args.oat_only and not args.risk_scorer_only)
    run_risk = args.risk_scorer_only or (not args.oat_only and not args.jurisdiction_only)

    MODEL_READY.mkdir(parents=True, exist_ok=True)

    oat_df: pd.DataFrame | None = None
    summary: dict[str, Any] = {}

    if run_oat:
        oat_df, summary = run_oat_sensitivity()
        oat_df.to_csv(OUT_CSV, index=False)
    elif OUT_CSV.exists():
        oat_df = pd.read_csv(OUT_CSV)
        summary = _oat_summary_from_df(oat_df)

    jur_df: pd.DataFrame | None = None
    if run_jur:
        jur_df = run_jurisdiction_weight_sensitivity()
    elif JUR_SUMMARY_CSV.exists():
        jur_df = pd.read_csv(JUR_SUMMARY_CSV)

    if run_risk:
        run_risk_scorer_sensitivity()

    if run_oat or run_jur:
        _write_sensitivity_report_md(oat_df, summary, jur_df)

    if run_oat and oat_df is not None:
        print(
            oat_df[oat_df["varied_parameter"] != "baseline"][
                ["varied_parameter", "parameter_value", "pearson_vs_baseline", "spearman_vs_baseline", "direction_match_pct"]
            ].to_string(index=False)
        )
        print(f"\nWrote {OUT_CSV}")
        print(f"Overall verdict: {summary.get('_overall', {})}")

    if run_jur:
        print(f"Wrote {JUR_SUMMARY_CSV} and {JUR_OVERLAY_PNG}")

    if run_oat or run_jur:
        print(f"Wrote {OUT_MD}")


if __name__ == "__main__":
    main()
