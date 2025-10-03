import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error

# === Paths ===
data_path = os.path.join("data", "engineered_data.csv")
plots_dir = "plots"
os.makedirs(plots_dir, exist_ok=True)

# === Load Engineered Data ===
df = pd.read_csv(data_path, parse_dates=["date"])

# === Optional: Add a promotion feature if missing ===
if "promotion_flag" not in df.columns:
    np.random.seed(42)
    df["promotion_flag"] = np.random.randint(0, 2, size=len(df))

# === Select Features & Target ===
# Features: day, month, weekday, is_weekend, holiday_flag, promotion_flag, lag_7, lag_30
feature_cols = ["day", "month", "weekday", "is_weekend", "holiday_flag", 
                "promotion_flag", "lag_7", "lag_30"]
X = df[feature_cols]
y = df["sales"]

# === Train/Test Split ===
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# === Multiple Linear Regression ===
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# === Evaluation Metrics ===
rmse = np.sqrt(mean_squared_error(y_test, y_pred))  # manually compute RMSE
mae = mean_absolute_error(y_test, y_pred)
print(f"RMSE: {rmse:.2f}")
print(f"MAE: {mae:.2f}")

# === Plot Predictions vs Actual ===
plt.figure(figsize=(14,6))
plt.plot(df["date"][-len(y_test):], y_test, label="Actual Sales", color="blue")
plt.plot(df["date"][-len(y_test):], y_pred, label="Predicted Sales", color="orange")
plt.title("Multiple Regression Sales Prediction")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)

plot_file = os.path.join(plots_dir, "multiple_regression_prediction.png")
plt.savefig(plot_file, dpi=300)
plt.show()
print(f"✅ Plot saved to {plot_file}")

