import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


os.makedirs("results", exist_ok=True)


# Load data
df = pd.read_csv("Housing.csv")


# Feature Engineering
df["area_per_room"]        = df["area"] / (df["bedrooms"] + 1)
df["bathroom_per_bedroom"] = df["bathrooms"] / (df["bedrooms"] + 1)
df["total_rooms"]          = df["bedrooms"] + df["bathrooms"]

binary_cols = ["mainroad", "guestroom", "basement", "hotwaterheating", "airconditioning", "prefarea"]
df[binary_cols] = df[binary_cols].replace({"yes": 1, "no": 0})

df = pd.get_dummies(df, columns=["furnishingstatus"], drop_first=True)


# Train / Test Split
x     = df.drop("price", axis=1)
y_raw = df["price"]               # original rupees  — for Random Forest

x_train, x_test, y_train_raw, y_test_raw = train_test_split(
    x, y_raw, test_size=0.2, random_state=42
)
y_train_log = np.log(y_train_raw)   # log price — for Linear Regression


# Standard Scaler
num_cols = ["area", "bedrooms", "bathrooms", "stories", "parking",
            "area_per_room", "bathroom_per_bedroom", "total_rooms"]

scaler = StandardScaler()
x_train_scaled = x_train.copy()
x_test_scaled  = x_test.copy()

x_train_scaled[num_cols] = scaler.fit_transform(x_train[num_cols])
x_test_scaled[num_cols]  = scaler.transform(x_test[num_cols])


# Train Models
lr = LinearRegression()
lr.fit(x_train_scaled, y_train_log)

rf = RandomForestRegressor(n_estimators=300, max_depth=10, min_samples_leaf=5, random_state=42)
rf.fit(x_train, y_train_raw)


# Evaluate
def evaluate(y_true, y_pred, name):
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae  = mean_absolute_error(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)

    print(f"\n{'─'*40}")
    print(f"  {name}")
    print(f"{'─'*40}")
    print(f"  MSE  : {mse:>15,.2f}")
    print(f"  RMSE : {rmse:>15,.2f}")
    print(f"  MAE  : {mae:>15,.2f}")
    print(f"  R2   : {r2:>15.4f}")

    return {"Model": name, "MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2}


y_pred_lr = np.exp(lr.predict(x_test_scaled))   # reverse log transform
y_pred_rf = rf.predict(x_test)

results = [
    evaluate(y_test_raw, y_pred_lr, "Linear Regression"),
    evaluate(y_test_raw, y_pred_rf, "Random Forest"),
]


# Cross Validation 
cv_lr = cross_val_score(lr, x_train_scaled, y_train_log, cv=5, scoring="r2")
cv_rf = cross_val_score(rf, x_train,        y_train_raw, cv=5, scoring="r2")

print(f"\nCV R2  Linear Regression : {cv_lr.mean():.4f} +/- {cv_lr.std():.4f}")
print(f"CV R2  Random Forest     : {cv_rf.mean():.4f} +/- {cv_rf.std():.4f}")


# Save: Metrics CSV
results_df = pd.DataFrame(results)
results_df.to_csv("results/metrics.csv", index=False)
print("\nSaved results/metrics.csv")


# Save: Actual vs Predicted
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, y_pred, title, color in zip(
    axes,
    [y_pred_lr, y_pred_rf],
    ["Linear Regression", "Random Forest"],
    ["steelblue", "seagreen"]
):
    ax.scatter(y_test_raw, y_pred, alpha=0.5, color=color, edgecolors="white", linewidth=0.3)
    lims = [min(y_test_raw.min(), y_pred.min()), max(y_test_raw.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect prediction")
    ax.set_xlabel("Actual Price")
    ax.set_ylabel("Predicted Price")
    ax.set_title(f"{title}  |  R2 = {r2_score(y_test_raw, y_pred):.4f}")
    ax.legend()

plt.suptitle("Actual vs Predicted House Prices", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("results/actual_vs_predicted.png", dpi=150)
plt.close()
print("Saved results/actual_vs_predicted.png")


# Save: Residual Plot
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, y_pred, title, color in zip(
    axes,
    [y_pred_lr, y_pred_rf],
    ["Linear Regression", "Random Forest"],
    ["steelblue", "seagreen"]
):
    residuals = y_test_raw - y_pred
    ax.scatter(y_pred, residuals, alpha=0.5, color=color, edgecolors="white", linewidth=0.3)
    ax.axhline(0, color="red", linestyle="--", linewidth=1.5)
    ax.set_xlabel("Predicted Price")
    ax.set_ylabel("Residual")
    ax.set_title(f"{title} — Residuals")

plt.suptitle("Residual Plots", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("results/residuals.png", dpi=150)
plt.close()
print("Saved results/residuals.png")


# Save: Feature Importance (RF)
feat_imp = pd.Series(rf.feature_importances_, index=x_train.columns)
feat_imp = feat_imp.sort_values(ascending=True)

plt.figure(figsize=(8, 6))
feat_imp.plot(kind="barh", color="seagreen", edgecolor="white")
plt.title("Random Forest — Feature Importances")
plt.xlabel("Importance Score")
plt.tight_layout()
plt.savefig("results/feature_importance.png", dpi=150)
plt.close()
print("Saved results/feature_importance.png")