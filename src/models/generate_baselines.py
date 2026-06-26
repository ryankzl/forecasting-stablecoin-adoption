import pandas as pd
from config.baseline_config import BASELINE_CONFIG 

def generate_baselines(feature_df, config=BASELINE_CONFIG):
    """Compute mean feature values for each named baseline period."""
    baselines = {}
    
    for name, params in config.items():
        df = feature_df.copy()

        if params.get("last_n_weeks"):
            df = df.iloc[-params["last_n_weeks"]:]
        else:
            if params.get("start"):
                df = df.loc[params["start"]:]
            if params.get("end"):
                df = df.loc[:params["end"]]

        baselines[name] = df.mean()

    return baselines