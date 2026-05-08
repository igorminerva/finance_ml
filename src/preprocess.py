import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

class DataPreprocessor:
    def __init__(self, target_column='Close', lookback_days=10):
        self.target_col = target_column
        self.lookback_days = lookback_days
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()

    def create_features(self, df):
        df = df.dropna().copy()

        df['Target'] = df[self.target_col].shift(-1)
        df['Open_Close_Ratio'] = df['Open'] / df['Close']
        df['High_Low_Ratio'] = df['High'] / df['Low']
        
        # Handle potential division by zero
        df['Open_Close_Ratio'] = df['Open_Close_Ratio'].replace([np.inf, -np.inf], np.nan)
        df['High_Low_Ratio'] = df['High_Low_Ratio'].replace([np.inf, -np.inf], np.nan)

        for lag in [1,2,3,5]:
            df[f'Close_Lag_{lag}'] = df['Close'].shift(lag)
            df[f'Volume_Lag_{lag}'] = df['Volume'].shift(lag)

        for window in [5, 10, 20]:
            df[f'Close_Std_{window}'] = df['Close'].rolling(window=window).std()
            df[f'Volume_Mean_{window}'] = df['Volume'].rolling(window=window).mean()

        df = df.dropna()
        
        if len(df) < 10:
            raise ValueError(f"Not enough data after feature engineering: {len(df)} rows. Increase date range or reduce lookback period.")

        features_cols = [col for col in df.columns if col not in ['Date', self.target_col, 'Target', 'Ticker', 'Dividends', 'Stock Splits']]
        X = df[features_cols]
        y = df['Target']

        return X, y, features_cols

    def preprocess_data(self, df):
        for col in ['Close', 'Volume']:
            Q1 = df[col].quantile(0.01)
            Q3 = df[col].quantile(0.99)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            df[col] = df[col].clip(lower, upper)
        
        return df

    def train_test_split_data(self, X, y, test_size=0.2):
        split_idx = int(len(X) * (1 - test_size))

        X_train = X[:split_idx]
        X_test = X[split_idx:]
        y_train = y[:split_idx]
        y_test = y[split_idx:]

        X_train_scaled = self.scaler_X.fit_transform(X_train)
        X_test_scaled = self.scaler_X.transform(X_test)
        
        y_train_scaled = self.scaler_y.fit_transform(y_train.values.reshape(-1,1)).ravel()
        y_test_scaled = self.scaler_y.transform(y_test.values.reshape(-1,1)).ravel()

        return X_train_scaled, X_test_scaled, y_train_scaled, y_test_scaled