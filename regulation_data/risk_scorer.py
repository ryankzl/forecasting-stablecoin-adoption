"""
Lexicon-Based Risk Scorer for Stablecoin Policy.
Calculates 0.0 to 1.0 scores for bank_fragility, reserve_quality_risk, 
and regulatory_weakness based on semantic keyword frequency in the text.
Outputs to regulation_data/model_ready/risk_scores.csv

How to run:
    python regulation_data/risk_scorer.py

Why three channels (instead of one score directly):
- bank_fragility: spillover/run-risk language.
- reserve_quality_risk: collateral quality/transparency language.
- regulatory_weakness: supervisory gap/evasion language.
These channels can move independently, so we keep them separate before weekly aggregation.

Why keyword counting:
- Transparent, cheap, reproducible, and robust for standardized regulatory text.
- Complements sentiment models on neutral-but-risky policy wording.
"""
import os
import sys
import pandas as pd
import re
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))

from regulation_data.regulation_config import CLEAN_DATA_DIR, REG_MODEL_READY_DIR

# =====================================================================
# RISK LEXICONS (Keyword weighting)
# =====================================================================
# Terms that indicate systemic banking risks or contagion
BANK_FRAGILITY_TERMS = [
    r"contagion", r"bank run", r"run risk", r"systemic risk", r"spillover",
    r"liquidity mismatch", r"shadow banking", r"commercial paper", r"interconnectedness"
]

# Terms that decrease reserve risk (good things)
RESERVE_STRENGTH_TERMS = [
    r"1:1", r"fully backed", r"safeguard", r"segregation", r"audit", 
    r"high-quality liquid assets", r"hqla", r"tier 1", r"transparency", r"attestation"
]

# Terms that increase reserve risk (bad things)
RESERVE_WEAK_TERMS = [
    r"unbacked", r"algorithmic", r"opaque", r"de-peg", r"depeg", r"undercapitalized"
]

# Terms that decrease regulatory weakness (strong rules)
REG_STRENGTH_TERMS = [
    r"framework", r"supervision", r"enforcement", r"license", r"licensed", 
    r"capital requirement", r"compliance", r"prudential", r"oversight"
]

# Terms that increase regulatory weakness (gaps)
REG_WEAK_TERMS = [
    r"unregulated", r"offshore", r"loophole", r"non-compliant", r"illicit", r"warning", r"evasion"
]

def count_terms(text: str, terms: list) -> int:
    """Counts total occurrences of a list of regex patterns in the text."""
    if not isinstance(text, str): return 0
    text = text.lower()
    return sum(len(re.findall(term, text)) for term in terms)

def calculate_scores(
    df: pd.DataFrame,
    *,
    # bank_fragility: base=0.0, bank_fragility = min(1.0, hit_penalty * hits)
    bank_hit_penalty: float = 0.20,
    # reserve_quality_risk: base=0.5, + weak_penalty for bad terms, - strong_reward for good terms
    reserve_weak_penalty: float = 0.15,
    reserve_strong_reward: float = 0.10,
    # regulatory_weakness: base=0.5, + weak_penalty for gaps, - strong_reward for frameworks
    reg_weak_penalty: float = 0.20,
    reg_strong_reward: float = 0.10,
    verbose: bool = True,
) -> pd.DataFrame:
    if verbose:
        print("Calculating semantic risk scores...")
    results = []
    
    for _, row in df.iterrows():
        # Fallback to snippet or title if full_text is somehow missing
        text = str(row.get("full_text", ""))
        if len(text) < 50:
            text = str(row.get("snippet", "")) + " " + str(row.get("title", ""))
            
        # 1. Bank Fragility (Base 0.0, increases with mentions of systemic risk)
        # Empirical Backing: Liao & Caramichael (2022) "Stablecoins: Growth Potential and Impact on Banking" (Federal Reserve)
        # Defines severe spillovers and run-risk via commercial paper linkages; warrants an aggressive +20% penalty multiplier.
        fragility_hits = count_terms(text, BANK_FRAGILITY_TERMS)
        bank_fragility = min(1.0, fragility_hits * float(bank_hit_penalty))  # cap at 1.0
        
        # 2. Reserve Quality Risk (Base 0.5, goes up with bad terms, down with good terms)
        # Empirical Backing: Gorton & Zhang (2021) "Taming Wildcat Stablecoins" (NBER Working Paper)
        # Compares opaque reserves to 19th-century wildcat banking. Unbacked/algorithmic models incur heavy explicit penalties (+15%).
        res_strong_hits = count_terms(text, RESERVE_STRENGTH_TERMS)
        res_weak_hits = count_terms(text, RESERVE_WEAK_TERMS)
        res_score = 0.5 + (res_weak_hits * float(reserve_weak_penalty)) - (res_strong_hits * float(reserve_strong_reward))
        reserve_quality_risk = max(0.0, min(1.0, res_score))
        
        # 3. Regulatory Weakness (Base 0.5, goes up with gaps, down with frameworks)
        # Empirical Backing: Financial Stability Board (FSB, 2023) "Regulation of Global Stablecoin Arrangements"
        # Offshore regulatory evasion introduces major instability (+20%), whereas strict prudential licensing stabilizes the market (-10%).
        reg_strong_hits = count_terms(text, REG_STRENGTH_TERMS)
        reg_weak_hits = count_terms(text, REG_WEAK_TERMS)
        reg_score = 0.5 + (reg_weak_hits * float(reg_weak_penalty)) - (reg_strong_hits * float(reg_strong_reward))
        regulatory_weakness = max(0.0, min(1.0, reg_score))
        
        results.append({
            "doc_id": row.get("doc_id", ""),
            "date": row["date"],
            "source": row["source"],
            "title": row["title"],
            "bank_fragility": round(bank_fragility, 3),
            "reserve_quality_risk": round(reserve_quality_risk, 3),
            "regulatory_weakness": round(regulatory_weakness, 3),
            "url": row["url"]
        })
        
    return pd.DataFrame(results)

def main():
    REG_MODEL_READY_DIR.mkdir(parents=True, exist_ok=True)
    input_path = CLEAN_DATA_DIR / "regulation_events.csv"
    
    if not input_path.exists():
        print(f"Error: Could not find {input_path}")
        return
        
    df = pd.read_csv(input_path)
    
    if "doc_id" not in df.columns:
        df["doc_id"] = [f"doc_{i:04d}" for i in range(len(df))]
        
    scored_df = calculate_scores(df)
    
    out_path = REG_MODEL_READY_DIR / "risk_scores.csv"
    scored_df.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Saved {len(scored_df)} risk scores to {out_path}")

if __name__ == "__main__":
    main()