# Thiranex Predictive Analytics - Historical Oil Price Forecasting

End-to-end time-series predictive analytics pipeline built with Python, pandas, scikit-learn, and matplotlib using historical WTI crude oil prices (dcoilwtico).

## Dataset & Preprocessing
- Input dataset: historical_data.csv (1,218 rows, date and dcoilwtico).
- Removed duplicates, parsed date chronologically, and imputed 43 missing price values via linear interpolation with edge fill.
- Engineered calendar features (year, month, day_of_week, time_idx) and historical lags (lag_1, lag_7, rolling_mean_7).
- Chronological 80/20 train-test split (no shuffling).

## Model Evaluation (Test Set)
| Model | MAE | RMSE | R2 |
| :--- | :---: | :---: | :---: |
| LinearRegression | 0.6380 | 0.8447 | 0.9206 |
| RandomForestRegressor | 0.8663 | 1.1016 | 0.8650 |

Best Model: LinearRegression

## Outputs
- predict.py - Data cleaning, feature engineering, training, evaluation, and export script.
- predictions.csv - Actual vs. predicted test values.
- actual_vs_predicted.png - Visual comparison of actual and forecasted prices.

## How to Run
Run: python predict.py
