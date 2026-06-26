"""
Sentiment Evaluation Script.
Compares FinBERT and GenAI sentiment scores against human ground-truth labels.
Calculates Macro-F1/Accuracy and prints a Confusion Matrix.

How to run:
    python regulation_data/evaluate_sentiment.py

Why Macro-F1 is primary:
- Regulatory labels are typically imbalanced (many neutral rows).
- Accuracy can look high while failing on positive/negative classes.
- Macro-F1 treats each class equally, so minority-class failures stay visible.
"""
import os
import sys
import pandas as pd
import json
from pathlib import Path

# If scikit-learn is not installed, we'll handle the accuracy manually, 
# but it's highly recommended to install it for the classification_report.
try:
    from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, f1_score
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False
    print("Notice: 'scikit-learn' is not installed. Using basic pandas math.")

_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))

from regulation_data.regulation_config import CLEAN_DATA_DIR, REG_MODEL_READY_DIR, HUMAN_LABELS_FILE

WEIGHTS_CONFIG_PATH = Path(__file__).resolve().parent / "weights_config.json"


def _load_calibration_thresholds() -> tuple[float, float]:
    # Defaults are intentionally conservative and user-tunable in weights_config.json.
    neg_thr = 0.30
    pos_thr = 0.30
    if not WEIGHTS_CONFIG_PATH.exists():
        return neg_thr, pos_thr
    try:
        cfg = json.loads(WEIGHTS_CONFIG_PATH.read_text())
        tunables = cfg.get("tunable_parameters", {}) or {}
        neg_thr = float(tunables.get("finbert_neg_threshold", neg_thr))
        pos_thr = float(tunables.get("finbert_pos_threshold", pos_thr))
    except Exception:
        pass
    return neg_thr, pos_thr

def evaluate_model(df: pd.DataFrame, model_col: str, human_col: str = "human_label"):
    """Evaluates a specific model's predictions against human labels."""
    print(f"\n{'='*50}")
    print(f"EVALUATING: {model_col.upper()}")
    print(f"{'='*50}")
    
    # Filter out rows where either the human label or the model prediction is missing
    eval_df = df.dropna(subset=[model_col, human_col]).copy()
    
    if eval_df.empty:
        print(f"No matching data found for {model_col} and {human_col}.")
        return

    # Ensure integer types for comparison (-1, 0, 1)
    eval_df[model_col] = eval_df[model_col].astype(int)
    eval_df[human_col] = eval_df[human_col].astype(int)

    if HAS_SKLEARN:
        acc = accuracy_score(eval_df[human_col], eval_df[model_col])
        macro_f1 = f1_score(eval_df[human_col], eval_df[model_col], average='macro')
        print(f"OVERALL ACCURACY: {acc * 100:.2f}%")
        print(f"MACRO-F1 SCORE:   {macro_f1:.4f}\n")
        
        print("--- Classification Report ---")
        # Labels: 1 (Positive/Constructive), 0 (Neutral), -1 (Negative/Restrictive)
        print(classification_report(eval_df[human_col], eval_df[model_col], 
                                    labels=[1, 0, -1], 
                                    target_names=["Positive (1)", "Neutral (0)", "Negative (-1)"],
                                    zero_division=0))
        
        print("--- Confusion Matrix ---")
        print("(Rows = True Human Label, Columns = Predicted Model Label)")
        cm = confusion_matrix(eval_df[human_col], eval_df[model_col], labels=[1, 0, -1])
        cm_df = pd.DataFrame(cm, 
                             index=["True Pos (1)", "True Neu (0)", "True Neg (-1)"], 
                             columns=["Pred Pos (1)", "Pred Neu (0)", "Pred Neg (-1)"])
        print(cm_df)
    else:
        # Basic fallback if sklearn is missing
        correct = (eval_df[model_col] == eval_df[human_col]).sum()
        total = len(eval_df)
        print(f"OVERALL ACCURACY: {(correct/total) * 100:.2f}% ({correct}/{total} correct)")

def main():
    # 1. Load the Model Predictions
    preds_path = REG_MODEL_READY_DIR / "sentiment_comparison_incremental.csv"
    if not preds_path.exists():
        print(f"Error: {preds_path} not found. Run sentiment_pipeline.py first.")
        return
    preds_df = pd.read_csv(preds_path)

    # 2. Load the Human Labels (Ground Truth)
    # Prefer model_ready/human_labels.csv (current workflow), fallback to config legacy path.
    preferred_human_path = REG_MODEL_READY_DIR / "human_labels.csv"
    human_path = preferred_human_path if preferred_human_path.exists() else HUMAN_LABELS_FILE
    if not human_path.exists():
        print(f"Error: Human labels not found at {preferred_human_path} or {HUMAN_LABELS_FILE}.")
        print("Please create this file with 'doc_id' and 'human_label' columns to evaluate.")
        return
    human_df = pd.read_csv(human_path)

    # 3. Merge them together.
    # Preferred path: direct doc_id overlap.
    merged_df = preds_df.merge(human_df[['doc_id', 'human_label']], on='doc_id', how='inner')
    # Fallback path for external gold sets where doc_id namespace differs:
    # use gold_set_v2.csv mapping (doc_id -> title/url), then join predictions by url/title.
    if merged_df.empty:
        gold_path = REG_MODEL_READY_DIR / "gold_set_v2.csv"
        if gold_path.exists():
            gold_df = pd.read_csv(gold_path)
            keyed = human_df.merge(gold_df, on="doc_id", how="left")
            # First try URL match when available.
            via_url = pd.DataFrame()
            if "url" in keyed.columns and "url" in preds_df.columns:
                via_url = keyed.merge(preds_df, on="url", how="left", suffixes=("_human", ""))
            # Fill remaining via exact title match.
            if "title" in keyed.columns and "title" in preds_df.columns:
                unmatched = keyed
                if not via_url.empty:
                    matched_ids = set(via_url[via_url["finbert_score"].notna()]["doc_id_human"].astype(str))
                    unmatched = keyed[~keyed["doc_id"].astype(str).isin(matched_ids)]
                via_title = unmatched.merge(preds_df, on="title", how="left", suffixes=("_human", ""))
                merged_df = pd.concat([via_url, via_title], ignore_index=True, sort=False)
            else:
                merged_df = via_url
            # Normalize human label/doc_id column names expected by evaluator.
            if "doc_id_human" in merged_df.columns:
                merged_df["doc_id"] = merged_df["doc_id_human"]
            if "human_label_human" in merged_df.columns:
                merged_df["human_label"] = merged_df["human_label_human"]
            merged_df = merged_df.drop_duplicates(subset=["doc_id"], keep="first")

    print(f"Found {len(merged_df.dropna(subset=['human_label']))} documents with both human labels and model predictions.")

    # 4. Evaluate FinBERT
    if 'finbert_score' in merged_df.columns:
        evaluate_model(merged_df, 'finbert_score')

    # 5. Evaluate GenAI
    if 'genai_score' in merged_df.columns:
        evaluate_model(merged_df, 'genai_score')

    # 6. Threshold-calibrated overlay:
    # if GenAI is neutral, use FinBERT class probability thresholds to flip to +/-1.
    needed = {'genai_score', 'finbert_neg_prob', 'finbert_pos_prob'}
    if needed.issubset(set(merged_df.columns)):
        neg_thr, pos_thr = _load_calibration_thresholds()
        calib = merged_df.copy()
        calib['genai_score'] = pd.to_numeric(calib['genai_score'], errors='coerce').fillna(0).astype(int)
        calib['finbert_neg_prob'] = pd.to_numeric(calib['finbert_neg_prob'], errors='coerce').fillna(0.0)
        calib['finbert_pos_prob'] = pd.to_numeric(calib['finbert_pos_prob'], errors='coerce').fillna(0.0)

        def _calibrated(row):
            pred = int(row['genai_score'])
            if pred == 0:
                if float(row['finbert_neg_prob']) >= neg_thr:
                    return -1
                if float(row['finbert_pos_prob']) >= pos_thr:
                    return 1
            return pred

        calib['genai_score_calibrated'] = calib.apply(_calibrated, axis=1).astype(int)
        print(f"\nCalibration thresholds used: finbert_neg_threshold={neg_thr:.2f}, finbert_pos_threshold={pos_thr:.2f}")
        evaluate_model(calib, 'genai_score_calibrated')

if __name__ == "__main__":
    main()