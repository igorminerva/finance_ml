import numpy as np
import pandas as pd
import joblib
import os
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
import logging

logging.basicConfig(level=logging.INFO)

class StockPredictor:
    def __init__(self, model_type='RandomForest'):
        self.model_type = model_type.lower()
        self.model = self._get_model()
        self.tscv = TimeSeriesSplit(n_splits=5)

    def _get_model(self):
        if self.model_type in ['randomforest', 'random_forest']:
            return RandomForestRegressor(n_estimators=100, random_state=42)
        elif self.model_type in ['xgboost', 'xgb']:
            return xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, 
                               random_state=42, verbosity=0)
        elif self.model_type in ['gradientboosting', 'gradient_boosting']:
            return GradientBoostingRegressor(n_estimators=100, random_state=42)
        elif self.model_type in ['ridge']:
            return Ridge(alpha=1.0)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

    def hyperparameter_tuning(self, X_train, y_train):
        param_grid = {
            'randomforest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10]
            },
            'xgboost': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.05, 0.1],
                'max_depth': [3, 5, 7]
            },
            'gradientboosting': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.05, 0.1],
                'max_depth': [3, 5, 7]
            },
            'ridge': {
                'alpha': [0.1, 1.0, 10.0]
            }
        }

        if self.model_type not in param_grid:
            logging.warning(f"No hyperparameter grid for {self.model_type}. Skipping tuning.")
            return self.model
        
        grid_search = GridSearchCV(self.model, param_grid=param_grid[self.model_type], 
                                   cv=self.tscv, scoring='neg_mean_squared_error', n_jobs=-1, verbose=0)

        grid_search.fit(X_train, y_train)
        self.model = grid_search.best_estimator_
        logging.info(f"Best hyperparameters: {grid_search.best_params_}")

        return self.model


    def train(self, X_train, y_train, tune=False):
        if tune:
            self.hyperparameter_tuning(X_train, y_train)
        
        self.model.fit(X_train, y_train)
        logging.info("Model training completed.")
        return self.model
            

    def predict(self, X_test):
        return self.model.predict(X_test)

    def save_model(self, filepath="models/stock_model.pkl"):
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.model, filepath)
        logging.info(f"Model saved to {filepath}")

    def load_model(self, filepath="models/stock_model.pkl"):
        self.model = joblib.load(filepath)
        logging.info(f"Model loaded from {filepath}")
