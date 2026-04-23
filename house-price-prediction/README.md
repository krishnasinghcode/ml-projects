# House Price Prediction

> Predicting residential house prices using Linear Regression and Random Forest with feature engineering.

![Algorithm](https://img.shields.io/badge/Algorithm-Linear%20Regression%20%7C%20Random%20Forest-blue)
![Dataset](https://img.shields.io/badge/Dataset-Kaggle%20Housing-orange)
![R2 Score](https://img.shields.io/badge/R2%20Score-0.65-success)

---

## 🎯 Objective

Regression task to predict the sale price of a house based on its physical attributes, amenities, and location features.

---

## 📁 Files

```
house-price-prediction/
├── README.md                        ← you are here
├── house-price-prediction.ipynb     ← full notebook with EDA & modeling
├── Housing.csv                      ← dataset (download from Kaggle)
├── house-price-prediction.py        ← clean final pipeline, run this to reproduce results
├── requirements.txt                 ← dependencies
└── results/
    ├── metrics.csv                  ← MSE, RMSE, MAE, R2 for both models
    ├── actual_vs_predicted.png      ← predicted vs actual price scatter
    ├── residuals.png                ← residual distribution plots
    └── feature_importance.png       ← Random Forest feature importances
```

---

## 📦 Dataset

| Property | Details |
|----------|---------|
| **Source** | [Kaggle Housing Prices Dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset) |
| **Size** | 545 rows × 13 features |
| **Target** | Price (continuous, in ₹) |
| **Price range** | ₹17.5L – ₹1.33Cr (mean ₹47.7L) |

---

## 🔍 Approach

**1. EDA**
- Visualised price distribution (right-skewed)
- Correlation heatmap to identify strong predictors

**2. Feature Engineering**
- Created `area_per_room`, `bathroom_per_bedroom`, `total_rooms`
- Binary encoded yes/no columns (mainroad, guestroom, basement, etc.)
- One-hot encoded `furnishingstatus`

**3. Modeling**
- Linear Regression trained on `log(price)` to correct for right skew; predictions reversed with `exp()`
- Random Forest trained on raw price (tree-based models are scale/skew invariant)
- StandardScaler applied to numeric columns for Linear Regression only
- Train/test split: 80/20

---

## 📈 Results

```
────────────────────────────────────────
  Linear Regression
────────────────────────────────────────
  MSE  :  1,747,482,216,244.79
  RMSE :          1,321,923.68
  MAE  :            957,405.92
  R2   :                0.6543

────────────────────────────────────────
  Random Forest
────────────────────────────────────────
  MSE  :  2,200,773,072,009.64
  RMSE :          1,483,500.28
  MAE  :          1,117,704.13
  R2   :                0.5646
```

### Actual vs Predicted
<img src="./results/actual_vs_predicted.png" width="700" alt="Actual vs Predicted">

### Residual Plots
<img src="./results/residuals.png" width="700" alt="Residual Plots">

### Feature Importances
<img src="./results/feature_importance.png" width="500" alt="Feature Importances">

---

## 💡 Key Learnings

- Linear Regression outperformed Random Forest on this dataset — 545 rows with mostly binary features favour linear models over complex ensembles
- Log-transforming the target (`log(price)`) benefits Linear Regression by normalising the right-skewed price distribution, but hurts Random Forest which makes no distributional assumptions
- `area` was the strongest continuous predictor; `airconditioning` and `prefarea` had the highest impact among binary features

---

## ⚙️ How to Run

See the main setup guide:  
### [Run Instructions](../README.md#-how-to-run-any-project)

---

## 📚 References

- [Kaggle Housing Prices Dataset](https://www.kaggle.com/datasets/yasserh/housing-prices-dataset)
