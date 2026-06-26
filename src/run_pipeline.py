import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import joblib
from models.elastic_net import ElasticNetSelector
from models.arimax import ARIMAXForecaster
from models.generate_baselines import generate_baselines

enet_feature_df = pd.read_csv("data/processed/enet_feature_dataset.csv", index_col="date", parse_dates=True)
target_df = pd.read_csv("data/processed/target_dataset.csv", index_col="date", parse_dates=True)
target_series = target_df.squeeze()

enet = ElasticNetSelector()
enet.prepare_data(enet_feature_df, target_series).fit()

results = enet.get_results()

print("===== Hyperparameters =====")
print(f"Best alpha: {results['best_alpha']}")
print(f"Best l1_ratio: {results['best_l1_ratio']}")

print("===== Metrics =====")
print(f"R² train: {results['r2_train']}")
print(f"R² test: {results['r2_test']}")

print("===== Selected Features =====")
print(f"Features selected: {results['n_features_selected']}")
print(f"Selected features:")
for feat, coef in results['selected_features'].items():
    print(f"  {feat}: {coef:.6f}")

print("===== Saving Artifacts =====")
enet.save_artifacts()


arimax_feature_df = pd.read_csv("data/processed/arimax_feature_dataset.csv", index_col="date", parse_dates=True)
enet_selected = list(results["selected_features"].keys())

# specify the spacing between obs
try:
    arimax_feature_df.index.freq = "W-FRI"
    target_series.index.freq = "W-FRI"
except ValueError:
    pass

arimax = ARIMAXForecaster()
arimax.prepare_data(arimax_feature_df, target_series, enet_selected).fit()

print("===== ARIMAX Full Model ======")
arimax_results = arimax.get_results()
print(f"AIC: {arimax_results['aic']}")
print(f"BIC: {arimax_results['bic']}")
print(f"Significant: {arimax_results['significant_features']}")
print(f"Dropped: {arimax_results['insignificant_features']}")
print(f"\nCoefficients:")
for feat, coef in arimax_results['coefficients'].items():
    print(f"  {feat}: {coef:.6f}")

# Re-train on full dataset
arimax.fit_full()
print(arimax.results_full.summary())
arimax.save_artifacts()

baselines = generate_baselines(arimax_feature_df)
joblib.dump(baselines, "artifacts/baselines.joblib")

last_date = target_series.index[-1]
master_df = pd.read_csv("data/clean/master_dataset.csv", index_col="date", parse_dates=True)
last_observed_mcap = master_df.loc[last_date, "total_mcap"]
joblib.dump(last_observed_mcap, "artifacts/last_observed_mcap.joblib")
