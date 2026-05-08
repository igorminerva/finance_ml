import yaml
import logging
from src.scraper import YahooFinanceScraper
from src.preprocess import DataPreprocessor
from src.train_model import StockPredictor
from src.evaluate import ModelEvaluator

logging.basicConfig(level=logging.INFO)

def load_config():
    """Load configuration from config.yaml or use defaults"""
    try:
        config = yaml.safe_load(open('config.yaml')) or {}
    except (FileNotFoundError, yaml.YAMLError):
        logging.warning("config.yaml not found or invalid. Using default configuration.")
        config = {}
    
    # Set defaults for missing keys
    defaults = {
        'ticker': 'AAPL',
        'start_date': '2020-01-01',
        'end_date': '2024-01-01',
    }
    
    for key, value in defaults.items():
        config.setdefault(key, value)
    
    logging.info(f"Configuration loaded: {config}")
    return config

def run_pipeline():
    """Execute the complete pipeline"""
    config = load_config()
    
    try:
        logging.info("Step 1: Scraping Yahoo Finance data")
        scraper = YahooFinanceScraper(
            ticker=config['ticker'],
            start_date=config['start_date'],
            end_date=config['end_date']
        )
        df = scraper.fetch_data()
        if df is None or df.empty:
            raise ValueError("Failed to fetch data")
        
        df = scraper.add_indicators(df)
        scraper.save_to_csv(df, f"{config['ticker']}_data")
    except Exception as e:
        logging.error(f"Pipeline failed at data scraping: {e}")
        raise
    
    try:
        logging.info("Step 2: Preprocessing data")
        preprocessor = DataPreprocessor(target_column='Close', lookback_days=10)
        df = preprocessor.preprocess_data(df)
        X, y, feature_cols = preprocessor.create_features(df)
        
        logging.info(f"Feature shape: {X.shape}, Target shape: {y.shape}")
        
        if len(feature_cols) < 5:
            logging.warning(f"Warning: Only {len(feature_cols)} features created. Model performance may be limited.")
        
        logging.info("Step 3: Splitting data")
        X_train, X_test, y_train, y_test = preprocessor.train_test_split_data(
            X, y, test_size=config['test_size']
        )
        
        logging.info("Step 4: Training model")
        predictor = StockPredictor(model_type=config['model_type'])
        model = predictor.train(X_train, y_train, tune=config['tune_hyperparameters'])
        predictor.save_model()
        
        logging.info("Step 5: Making predictions")
        y_pred_scaled = predictor.predict(X_test)
        
        # Inverse transform predictions
        y_test_original = preprocessor.scaler_y.inverse_transform(y_test.reshape(-1, 1)).ravel()
        y_pred_original = preprocessor.scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
        
        logging.info("Step 6: Evaluating model")
        evaluator = ModelEvaluator(predictor.model, preprocessor.scaler_y)
        metrics = evaluator.calculate_metrics(y_test_original, y_pred_original)
        evaluator.print_metrics_table(metrics)
        evaluator.plot_results(y_test_original, y_pred_original)
        evaluator.analyze_feature_importance(feature_cols, predictor.model)
        
        logging.info("Pipeline completed successfully!")
        return metrics
    except Exception as e:
        logging.error(f"Pipeline failed: {e}")
        raise

if __name__ == "__main__":
    run_pipeline()