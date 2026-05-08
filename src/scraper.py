import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import logging
import os

logging.basicConfig(level=logging.INFO)

class YahooFinanceScraper:
    def __init__(self, ticker, start_date=None, end_date=None):
        self.ticker = ticker
        self.start_date = start_date or (datetime.now() - timedelta(days=365)).strftime('%Y-%m-%d')
        self.end_date = end_date or datetime.now().strftime('%Y-%m-%d')

    def fetch_data(self):
        try:
            stock = yf.Ticker(self.ticker)
            df = stock.history(start=self.start_date, end=self.end_date)
            if df.empty:
                raise ValueError(f"No data found for ticker {self.ticker} between {self.start_date} and {self.end_date}")
            
            if len(df) < 50:
                logging.warning(f"Warning: Only {len(df)} data points retrieved. Consider increasing date range.")
            
            df.reset_index(inplace=True)
            logging.info(f"Data fetched successfully for {self.ticker}: {len(df)} records from {self.start_date} to {self.end_date}")
            return df
        except Exception as e:
            logging.error(f"Error fetching data for {self.ticker}: {e}")
            raise

    def add_indicators(self, df):
        df = df.copy()
        df['MA_10'] = df['Close'].rolling(window=10).mean()
        df['MA_50'] = df['Close'].rolling(window=50).mean()

        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        # Handle division by zero in RSI calculation
        df['RSI'] = 100 - (100 / (1 + rs)).replace([np.inf, -np.inf], np.nan)
        
        df['Volume_MA'] = df['Volume'].rolling(window=20).mean()
        df['Volume_Ratio'] = df['Volume'] / df['Volume_MA']
        
        df['Daily_Return'] = df['Close'].pct_change()
        df['Price_Range'] = df['High'] - df['Low']
        
        return df

    def save_to_csv(self, df, filename):
        filepath = f"data/raw/{filename}.csv"
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        df.to_csv(filepath, index=False)
        logging.info(f"Data saved to {filepath}")
        return filepath