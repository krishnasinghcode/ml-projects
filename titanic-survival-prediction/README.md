# Titanic Survival Prediction

> Predicting passenger survival using Logistic Regression with feature engineering.

![Algorithm](https://img.shields.io/badge/Algorithm-Logistic%20Regression-blue)
![Dataset](https://img.shields.io/badge/Dataset-Kaggle%20Titanic-orange)
![Accuracy](https://img.shields.io/badge/Accuracy-80%25-success)

---

## 🎯 Objective

Binary classification to predict whether a passenger survived the Titanic disaster based on demographic and travel information.

---

## 📁 Files
```
titanic-survival-prediction/
├── README.md                           ← you are here
├── Titanic-Survival-Prediction.ipynb   ← full notebook with EDA & modeling
├── Titanic-Dataset.csv                 ← dataset
├── Titanic-Survival-Prediction.py      ← clean final pipeline, run this to reproduce results
├── requirements.txt                    ← dependencies
└── results/
    └── confusion_matrix.png            ← model evaluation visualization
```
---

## 📦 Dataset

| Property | Details |
|----------|---------|
| **Source** | [Kaggle Titanic](https://www.kaggle.com/datasets/yasserh/titanic-dataset) |
| **Size** | 891 rows × 12 features |
| **Target** | Survived (0 = No, 1 = Yes) |
| **Class balance** | 38% survivors, 62% non-survivors |

---

## 🔍 Approach

**1. Data Cleaning**
- Filled missing Age values with median
- Filled missing Embarked values with mode
- Dropped irrelevant columns: Ticket, Cabin, PassengerId, Name

**2. Feature Engineering**
- Created `FamilySize` and `IsAlone` features
- Encoded Sex (male=0, female=1)
- One-hot encoded Embarked

**3. Modeling**
- StandardScaler for feature scaling
- Logistic Regression with max_iter=1000
- Train/test split: 80/20

---

## 📈 Results

```
Test Accuracy : 80.4%
CV Accuracy   : 79.5% ± 2.4%

              precision    recall  f1-score   support

        Died       0.82      0.88      0.85       110
    Survived       0.78      0.68      0.73        69

    accuracy                           0.80       179
   macro avg       0.80      0.78      0.79       179
weighted avg       0.80      0.80      0.80       179

```
### Survival Overview 
<img src="./results/survival_overview.png" width="600" alt="Survival Overview">

### confusion matrix
<img src="./results/confusion_matrix.png" width="600" alt="Confusion Matrix">

---

## 💡 Key Learnings

- Sex was the strongest predictor (74% survival for women vs 19% for men)
- Feature engineering (FamilySize, IsAlone) improved accuracy by ~2%
- Scaling features is crucial for logistic regression convergence

---

## ⚙️ How to Run
 See the main setup guide:  
### [Run Instructions](../README.md#-how-to-run-any-project)

---

## 📚 References

- [Kaggle Titanic Competition](https://www.kaggle.com/c/titanic)

---
