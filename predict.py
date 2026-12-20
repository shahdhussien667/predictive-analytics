import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

FILE_PATH = "historical_data.csv" if os.path.exists("historical_data.csv") else "historical data.csv"

df = pd.read_csv(FILE_PATH)
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df = df.dropna(subset=["date"]).sort_values("date").drop_duplicates()

df["dcoilwtico"] = df["dcoilwtico"].interpolate(method="linear").ffill().bfill()

df = df.reset_index(drop=True)
df["time_idx"] = np.arange(len(df))
df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month
df["dayofweek"] = df["date"].dt.dayofweek
df["lag_1"] = df["dcoilwtico"].shift(1)
df["lag_7"] = df["dcoilwtico"].shift(7)
df["rolling_mean_7"] = df["dcoilwtico"].rolling(7).mean()
df = df.dropna().reset_index(drop=True)

feature_cols = ["time_idx", "year", "month", "dayofweek", "lag_1", "lag_7", "rolling_mean_7"]
X = df[feature_cols]
y = df["dcoilwtico"]

split_idx = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
dates_test = df["date"].iloc[split_idx:]

models = {
    "LinearRegression": LinearRegression(),
    "RandomForestRegressor": RandomForestRegressor(n_estimators=200, random_state=42),
}

best_name, best_model, best_rmse = None, None, float("inf")
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    print(f"[{name}] MAE={mae:.4f} | RMSE={rmse:.4f} | R2={r2:.4f}")
    if rmse < best_rmse:
        best_rmse, best_name, best_model = rmse, name, model

best_preds = best_model.predict(X_test)
print(f"\nBest Model: {best_name}")

results_df = pd.DataFrame({
    "date": dates_test.dt.strftime("%Y-%m-%d").values,
    "actual": y_test.values,
    "predicted": np.round(best_preds, 4),
})
results_df.to_csv("predictions.csv", index=False)

plt.figure(figsize=(11, 5))
plt.plot(dates_test, y_test.values, label="Actual", linewidth=2)
plt.plot(dates_test, best_preds, label=f"Predicted ({best_name})", linewidth=1.8)
plt.title("Historical Oil Price Forecast (Actual vs Predicted)")
plt.xlabel("Date")
plt.ylabel("Oil Price (dcoilwtico)")
plt.legend()
plt.tight_layout()
plt.savefig("actual_vs_predicted.png", dpi=150)
plt.close()

print("Saved: predictions.csv and actual_vs_predicted.png")
