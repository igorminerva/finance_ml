# Finance ML Pipeline

This repository contains a stock price prediction pipeline using Yahoo Finance data. The pipeline includes data scraping, preprocessing, model training, and evaluation.

## Contents

- `main.py` — entry point for the pipeline
- `config.yaml` — pipeline configuration
- `src/` — project modules
  - `scraper.py` — downloads stock data and computes technical indicators
  - `preprocess.py` — cleans data and builds features
  - `train_model.py` — trains the regression model
  - `evaluate.py` — calculates metrics and generates plots
- `data/raw/` — saved raw scraped data
- `models/` — model artifact and evaluation plots

## How to run

1. Activate the virtual environment:

```bash
source .venv/bin/activate
```

2. Run the pipeline:

```bash
python main.py
```

## Configuration

The behavior is controlled by `config.yaml`.

Example options:

```yaml
ticker: AAPL
start_date: '2020-01-01'
end_date: '2024-01-01'
model_type: ridge
test_size: 0.2
tune_hyperparameters: True
```

## Metrics

The latest run produced the following performance metrics:

- MAE: 1.6514
- MSE: 4.8671
- RMSE: 2.2062
- R2: 0.9476
- Direction Accuracy: 48.6631%
- MAPE: 0.9279%

## Evaluation plots

The pipeline saves plots in the `models/` directory.

### Actual vs Predicted and residuals

![Evaluation plots](models/evaluation_plots.png)

### Feature importance

![Feature importance](models/feature_importance.png)

## Notes

- The regression fit is strong based on R2 and error metrics.
- Direction accuracy is below 50%, so the model may not reliably predict up/down moves.
- Adjust `config.yaml` to change the ticker, modeling strategy, or hyperparameter tuning.
