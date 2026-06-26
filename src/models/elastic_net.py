import pandas as pd
import numpy as np
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from joblib import dump
import json

from config.model_config import ELASTIC_NET_CONFIG

class ElasticNetSelector:
    def __init__(self, config=ELASTIC_NET_CONFIG):
        self.config = config

        # these get populated during fit
        self.model = None
        self.scaler = None
        self.coefs = None
        self.selected_features = None
        self.r2_train = None
        self.r2_test = None

    def prepare_data(self, feature_df, target_series):
        """
        Split into train/test, scale features.
        Returns X_train_scaled, X_test_scaled, y_train, y_test
        """
        # remove any excluded columns
        feature_cols = [c for c in feature_df.columns
                        if c not in self.config["exclude_cols"]]
        X = feature_df[feature_cols]
        y = target_series

        # align indices
        common_idx = X.index.intersection(y.index)
        X = X.loc[common_idx]
        y = y.loc[common_idx]

        # train/test split
        split = len(X) - self.config["test_size"]
        self.X_train = X.iloc[:split]
        self.X_test = X.iloc[split:]
        self.y_train = y.iloc[:split]
        self.y_test = y.iloc[split:]

        # scale — fit on train only
        self.scaler = StandardScaler()
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)

        return self

    def fit(self):
        """Fit ElasticNetCV with time series cross-validation."""
        tscv = TimeSeriesSplit(n_splits=self.config["cv_splits"])

        self.model = ElasticNetCV(
            l1_ratio=self.config["l1_ratios"],
            alphas=None,
            cv=tscv,
            max_iter=self.config["max_iter"],
            random_state=self.config["random_state"]
        )

        self.model.fit(self.X_train_scaled, self.y_train.values.ravel())

        # store results
        self.coefs = pd.Series(
            self.model.coef_, index=self.X_train.columns
        )
        self.selected_features = self.coefs[self.coefs != 0]\
            .sort_values(key=abs, ascending=False)

        self.r2_train = self.model.score(
            self.X_train_scaled, self.y_train
        )
        self.r2_test = self.model.score(
            self.X_test_scaled, self.y_test
        )

        return self

    def get_results(self):
        """Return a summary dict of the elastic net results."""
        return {
            "best_alpha": self.model.alpha_,
            "best_l1_ratio": self.model.l1_ratio_,
            "r2_train": self.r2_train,
            "r2_test": self.r2_test,
            "n_features_selected": len(self.selected_features),
            "selected_features": self.selected_features.to_dict(),
            "all_coefs": self.coefs.to_dict()
        }

    def save_artifacts(self):
        """Save coefficients, feature names, and scaler."""
        path = self.config["artifacts_path"]

        self.coefs.to_csv(f"{path}/elastic_net_coefs.csv")

        # save selected feature names as JSON
        with open(f"{path}/selected_features.json", "w") as f:
            json.dump(self.selected_features.index.tolist(), f)

        dump(self.scaler, f"{path}/scaler.joblib")

        # save config for reproducibility
        with open(f"{path}/elastic_net_config.json", "w") as f:
            json.dump(self.config, f, indent=2)

        return self