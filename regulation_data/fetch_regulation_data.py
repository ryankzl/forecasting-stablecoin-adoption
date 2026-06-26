"""
Main Orchestrator for the Regulation Data Pipeline.
Execution Order: Fetch Raw Data -> Clean & Merge -> Scrape Missing Text -> Run Sentiment Models
"""
import os
import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_root))

# Ensure correct module paths
from regulation_data import regulation_config 
from regulation_data.regulation_config import FETCHERS, REG_RAW_DATA_DIR  
from pipeline_config import CONGRESS_API_KEY

# Set working directory to project root for absolute consistency
os.chdir(_root)

def _run(name: str, fn):
    print(f"\n--- Starting: {name} ---")
    try:
        fn()
        print(f"--- Finished: {name} ---")
    except Exception as e:
        print(f"!!! Error in {name}: {e} !!!")

def main():
    print("=== Phase 1: Fetch Regulation Data ===")
    REG_RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    
    for cfg in FETCHERS:
        # Dynamically import and run each fetcher
        _run(cfg["name"], lambda m=cfg["module"]: __import__(m, fromlist=["main"]).main())
    
    # CRITICAL FIX: Cleaner MUST run before the Scraper so the scraper has a master file to read
    print("\n=== Phase 2: Clean & Merge ===")
    _run("Cleaner", lambda: __import__("regulation_data.clean_regulation", fromlist=["clean_regulation"]).clean_regulation())
    
    print("\n=== Phase 3: Scrape Missing Full Text ===")
    _run("Full Text Scraper", lambda: __import__("regulation_data.scrape_full_text", fromlist=["main"]).main())

    # NEW: Automatically trigger the sentiment pipeline on the newly enriched text
    print("\n=== Phase 4: Sentiment Analysis Pipelines ===")
    _run("Sentiment Models (FinBERT/GenAI)", lambda: __import__("regulation_data.sentiment_pipeline", fromlist=["main"]).main())
    
    print("\n✅ End-to-End Pipeline Complete!")

if __name__ == "__main__":
    main()