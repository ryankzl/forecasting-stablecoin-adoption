import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
import json

from config.model_config import ARIMAX_CONFIG

class ARIMAXForecaster:

    def __init__(self, config=ARIMAX_CONFIG):
        self.config = config
        self.model = None
        self.results = None
        self.results_trimmed = None
        self.results_full = None
        self.significant_features = None
        self.insignificant_features = None

    def prepare_data(self, feature_df, target_series, enet_features=None):
        # start with all columns in feature_df (lag1 features)
        base_features = feature_df.columns.tolist()
        
        # add any extra enet features not already in base
        if enet_features is not None:
            extra = [f for f in enet_features if f not in base_features]
            base_features = base_features + extra
        
        # remove target lags — ARIMAX AR handles those
        exog_features = [f for f in base_features 
                        if not f.startswith("total_mcap_")
                        and f in feature_df.columns]
        
        self.exog_features = exog_features
        X = feature_df[exog_features]
        y = target_series

        common_idx = X.index.intersection(y.index)
        X = X.loc[common_idx]
        y = y.loc[common_idx]

        split = len(X) - self.config["test_size"]
        self.exog_train = X.iloc[:split]
        self.exog_test = X.iloc[split:]
        self.y_train = y.iloc[:split]
        self.y_test = y.iloc[split:]

        return self

    def fit(self):
        self.model = SARIMAX(
            self.y_train,
            exog=self.exog_train,
            order=self.config["order"]
        )
        self.results = self.model.fit(
            maxiter=self.config["max_iter"], disp=False
        )
        return self

    def trim_features(self):
        pvalues = self.results.pvalues
        exog_pvalues = pvalues[self.exog_features]

        self.significant_features = exog_pvalues[
            exog_pvalues < self.config["p_value_threshold"]
        ].index.tolist()

        self.insignificant_features = exog_pvalues[
            exog_pvalues >= self.config["p_value_threshold"]
        ].index.tolist()

        if self.significant_features:
            model_trimmed = SARIMAX(
                self.y_train,
                exog=self.exog_train[self.significant_features],
                order=self.config["order"]
            )
            self.results_trimmed = model_trimmed.fit(
                maxiter=self.config["max_iter"], disp=False
            )
        else:
            model_trimmed = SARIMAX(
                self.y_train,
                order=self.config["order"]
            )
            self.results_trimmed = model_trimmed.fit(
                maxiter=self.config["max_iter"], disp=False
            )

        return self
    
    def fit_full(self):
        """Retrain on full dataset for production use."""
        full_exog = pd.concat([self.exog_train, self.exog_test])
        full_y = pd.concat([self.y_train, self.y_test])
        
        model = SARIMAX(full_y, exog=full_exog, order=self.config["order"])
        self.results_full = model.fit(maxiter=self.config["max_iter"], disp=False)

        return self

    def get_results(self):
        model = self.results_full or self.results_trimmed or self.results
        pvalues = model.pvalues

        exog_pvalues = pvalues[self.exog_features]
        sig = exog_pvalues[exog_pvalues < self.config["p_value_threshold"]].index.tolist()
        insig = exog_pvalues[exog_pvalues >= self.config["p_value_threshold"]].index.tolist()

        return {
            "order": self.config["order"],
            "aic": model.aic,
            "bic": model.bic,
            "significant_features": sig,
            "insignificant_features": insig,
            "coefficients": model.params.to_dict(),
            "pvalues": model.pvalues.to_dict(),
            "y_train_mean": float(self.y_train.mean()),
            "y_test_mean": float(self.y_test.mean())
        }

    def save_artifacts(self):
        path = self.config["artifacts_path"]
        model = self.results_full or self.results_trimmed or self.results

        model.save(f"{path}/arimax_model.pkl")
        model.params.to_csv(f"{path}/arimax_coefs.csv")

        with open(f"{path}/arimax_results.json", "w") as f:
            json.dump(self.get_results(), f, indent=2, default=str)

        return self