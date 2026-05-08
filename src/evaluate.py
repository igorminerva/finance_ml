import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import logging

logging.basicConfig(level=logging.INFO)

class ModelEvaluator:
    def __init__(self, model, scaler_y):
        self.model = model
        self.scaler_y = scaler_y

    def calculate_metrics(self, y_true, y_pred):

        mae = mean_absolute_error(y_true, y_pred)
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true, y_pred)
        
        direction_true = np.sign(np.diff(y_true))
        direction_pred = np.sign(np.diff(y_pred))
        direction_accuracy = np.mean(direction_true == direction_pred) * 100

        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

        metrics = {
            'MAE': mae,
            'MSE': mse,
            'RMSE': rmse,
            'R2': r2,
            'Direction Accuracy_%': direction_accuracy,
            'MAPE_%': mape
        }
        return metrics

    def plot_results(self, y_true, y_pred, title="Model Predictions"):
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Time series plot
        axes[0, 0].plot(y_true, label='Actual', alpha=0.7)
        axes[0, 0].plot(y_pred, label='Predicted', alpha=0.7)
        axes[0, 0].set_title('Actual vs Predicted Prices')
        axes[0, 0].set_xlabel('Time')
        axes[0, 0].set_ylabel('Price')
        axes[0, 0].legend()
        
        # Residuals plot
        residuals = y_true - y_pred
        axes[0, 1].scatter(y_pred, residuals, alpha=0.5)
        axes[0, 1].axhline(y=0, color='r', linestyle='--')
        axes[0, 1].set_title('Residuals vs Predicted Values')
        axes[0, 1].set_xlabel('Predicted Price')
        axes[0, 1].set_ylabel('Residuals')
        
        # Distribution of residuals
        axes[1, 0].hist(residuals, bins=30, edgecolor='black', alpha=0.7)
        axes[1, 0].set_title('Distribution of Residuals')
        axes[1, 0].set_xlabel('Residuals')
        axes[1, 0].set_ylabel('Frequency')
        
        # Actual vs Predicted scatter
        axes[1, 1].scatter(y_true, y_pred, alpha=0.5)
        axes[1, 1].plot([y_true.min(), y_true.max()], 
                       [y_true.min(), y_true.max()], 'r--', lw=2)
        axes[1, 1].set_title(f'Actual vs Predicted (R² = {r2_score(y_true, y_pred):.3f})')
        axes[1, 1].set_xlabel('Actual Price')
        axes[1, 1].set_ylabel('Predicted Price')
        
        plt.tight_layout()
        os.makedirs("models", exist_ok=True)
        plt.savefig('models/evaluation_plots.png', dpi=100)
        plt.show()
        
        return fig

    def print_metrics_table(self, metrics):

        print("\n" + "="*50)
        print("MODEL PERFORMANCE METRICS")
        print("="*50)
        for metric, value in metrics.items():
            print(f"{metric:25} : {value:.4f}")
        print("="*50)

    def analyze_feature_importance(self, feature_names, model):
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            indices = np.argsort(importances)[::-1][:10]
            
            print("\nTOP 10 FEATURE IMPORTANCES:")
            print("-"*40)
            for i, idx in enumerate(indices):
                print(f"{i+1}. {feature_names[idx]:30} : {importances[idx]:.4f}")
            
            # Plot feature importance
            plt.figure(figsize=(10, 6))
            plt.title("Feature Importances")
            plt.bar(range(len(indices)), importances[indices])
            plt.xticks(range(len(indices)), [feature_names[i] for i in indices], rotation=45)
            plt.tight_layout()
            os.makedirs("models", exist_ok=True)
            plt.savefig('models/feature_importance.png')
            plt.show()