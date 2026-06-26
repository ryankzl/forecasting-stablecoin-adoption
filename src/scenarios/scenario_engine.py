import pandas as pd
import numpy as np
import joblib


class ScenarioEngine:
    def __init__(self, model_path, feature_averages, arimax_features, last_observed_mcap):

        self.model = joblib.load(model_path)
        self.feature_averages = feature_averages
        self.arimax_features = arimax_features
        self.last_observed_mcap = last_observed_mcap

    def build_exog_matrix(self, horizon, feature_tune, steps):
        # series with features & baseline value
        base = self.feature_averages[self.arimax_features].copy()

        # if there is an adjustment in the baseline average
        if feature_tune:
            for feature, value in feature_tune.items():
                if value is not None and feature in base.index:
                    base[feature] = value
        
        # constructing rows of same value averages
        exog = pd.DataFrame(
            [base.values] * horizon,
            columns=self.arimax_features
        )
        # steps the averages up
        if steps:
            for feature,config in steps.items():
                if feature in exog.columns:
                    at_week = config["at_week"]
                    new_value = config["value"]
                    exog.loc[at_week:,feature] = new_value

        return exog

    def forecast_from_exog(self, exog):
        forecast = self.model.get_forecast(
            steps = len(exog),
            exog = exog
        )
        return forecast.predicted_mean # forecast is an object that returns means, se_means, conf_int
    def apply_regime_scalars(self, forecast, regime_blocks, horizon):
        """
        Applies a regime scalar to the forecast.

        Parameters:
            forecast: pd.Series of log return forecasts
            regime_blocks: list of dicts or none
            e.g. [
                {"from_week":0, "to_week":5, "scalar": 1.5},
                {"from_week":6, "to_week":8, "scalar": 3.0}
            ]
            horizon: int

        Returns:
            pd.Series - scaled forecast
        """
        
        if not regime_blocks: # if not none returns true
            return forecast
        
        scalars = pd.Series(1.0, index = range(horizon))

        for block in regime_blocks:
            from_week = block["from_week"]
            to_week = block["to_week"]
            scalar = block["scalar"]
            scalars.loc[from_week:to_week] = scalar

        scalars.index = forecast.index
        return forecast * scalars
    
    # def regime_scalar(self, forecast, scalar):
    #     # applies a regime scalar onto the forecast

    #     # we should think of how we want to tune this
    #     return forecast * scalar  
    

    def reconstruct_levels(self, log_return_forecast):
        """Converts log returns to market cap levels"""
        cum_ret = log_return_forecast.cumsum()
        mcap_forecast = self.last_observed_mcap * np.exp(cum_ret)
        return mcap_forecast
    
    def run_scenario(self, horizon, feature_tune = None, steps = None, regime_blocks = None, regime_scalar = 1.0):
        
        # we build the matrix first
        exog = self.build_exog_matrix(horizon, feature_tune, steps)
        # get log-ret forecast
        forecast_returns = self.forecast_from_exog(exog)
        # apply blocked scalar vs full scalar
        if regime_blocks:
            forecast_returns = self.apply_regime_scalars(forecast_returns, regime_blocks, horizon)
        
        elif regime_scalar != 1.0:
            forecast_returns = forecast_returns * regime_scalar
        # reconstruct levels
        forecast_levels = self.reconstruct_levels(forecast_returns)

        return forecast_levels
        # if feature_tune:
        #     forecast_returns = self.adjust_features(feature_tune, horizon)
        # else:
        #     forecast_returns = self.base_forecast(horizon)

        # forecast_returns = self.regime_scalar(forecast_returns, regime_scalar)

        # forecast_levels = self.reconstruct_levels(forecast_returns)

        # return forecast_levels