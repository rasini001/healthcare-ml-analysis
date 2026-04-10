import os
import pandas as pd
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_PATH = "data/processed/board_month_panel_model.csv"
RESULTS_DIR = "results/models"

os.makedirs(RESULTS_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

target = "ae_pct_within4"

candidate_features = [
    "ae_attendances",
    "beds_occupancy_pct",
    "delayed_beddays_scotland"
]

features = [col for col in candidate_features if col in df.columns]

if target not in df.columns:
    raise ValueError(f"Target column '{target}' not found in dataset.")

if len(features) == 0:
    raise ValueError("No valid feature columns found.")

print("Using target:", target)
print("Using features:", features)

model_df = df[features + [target]].copy()

for col in features + [target]:
    model_df[col] = pd.to_numeric(model_df[col], errors="coerce")

model_df = model_df.replace([np.inf, -np.inf], np.nan).dropna()

print("Model dataset shape after cleaning:", model_df.shape)

X = model_df[features]
y = model_df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)

def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    model.fit(X_train, y_train)

    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    results = {
        "Model": name,
        "Train_MAE": mean_absolute_error(y_train, y_pred_train),
        "Test_MAE": mean_absolute_error(y_test, y_pred_test),
        "Train_RMSE": np.sqrt(mean_squared_error(y_train, y_pred_train)),
        "Test_RMSE": np.sqrt(mean_squared_error(y_test, y_pred_test)),
        "Train_R2": r2_score(y_train, y_pred_train),
        "Test_R2": r2_score(y_test, y_pred_test),
    }

    plt.figure(figsize=(7, 5))
    plt.scatter(y_test, y_pred_test)
    plt.xlabel("Actual A&E % Within 4 Hours")
    plt.ylabel("Predicted A&E % Within 4 Hours")
    plt.title(f"Actual vs Predicted - {name}")

    min_val = min(y_test.min(), y_pred_test.min())
    max_val = max(y_test.max(), y_pred_test.max())
    plt.plot([min_val, max_val], [min_val, max_val], linestyle="--")

    plt.tight_layout()
    file_name = name.lower().replace(" ", "_")
    plt.savefig(f"{RESULTS_DIR}/{file_name}_actual_vs_predicted.png", dpi=200)
    plt.close()

    return results, model


# MODEL 1 - STANDARDIZED LINEAR REGRESSION
linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

lr_results, lr_model = evaluate_model(
    "Linear Regression", linear_pipeline, X_train, X_test, y_train, y_test
)

# MODEL 2 - RIDGE REGRESSION
ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge(alpha=1.0))
])

ridge_results, ridge_model = evaluate_model(
    "Ridge Regression", ridge_pipeline, X_train, X_test, y_train, y_test
)

# MODEL 3 - RANDOM FOREST
rf = RandomForestRegressor(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

rf_results, rf_model = evaluate_model(
    "Random Forest", rf, X_train, X_test, y_train, y_test
)

results_df = pd.DataFrame([lr_results, ridge_results, rf_results])
results_df.to_csv(f"{RESULTS_DIR}/model_comparison.csv", index=False)

print("\nModel comparison:")
print(results_df)

# RANDOM FOREST FEATURE IMPORTANCE
rf_importance = pd.DataFrame({
    "Feature": features,
    "Importance": rf_model.feature_importances_
}).sort_values(by="Importance", ascending=False)

rf_importance.to_csv(f"{RESULTS_DIR}/random_forest_feature_importance.csv", index=False)

plt.figure(figsize=(8, 5))
sns.barplot(data=rf_importance, x="Importance", y="Feature")
plt.title("Random Forest Feature Importance")
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/random_forest_feature_importance.png", dpi=200)
plt.close()

print("\nSaved results to:", RESULTS_DIR)
print("Done.")