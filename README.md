# ML Projects

> A hands-on learning journal — building Machine Learning projects from scratch.

![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-orange?logo=scikit-learn&logoColor=white)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)
![Projects](https://img.shields.io/badge/Projects-2-purple)

---

## 👋 About This Repo

I'm learning Machine Learning from the ground up, focusing on understanding algorithms deeply before using abstractions. Each project in this repo is a small, focused implementation built while studying a specific concept — with working code and documented findings.

**Stack:** Python · NumPy · Pandas · Scikit-learn · Matplotlib · Seaborn

---

## 📂 Project Index

### 🔵 Phase 2 — Core / Classic ML

| # | Project | Algorithm | Dataset | Key Result |
|---|---------|-----------|---------|------------|
| 01 | [Titanic Survival Prediction](./titanic-survival-prediction/) | Logistic Regression | Kaggle Titanic | Accuracy = 80% |
| 02 | [House Price Prediction](./house-price-prediction/) | Linear Regression · Random Forest | Kaggle Housing | R² = 0.65 |

---

## 📁 Folder Structure

```
ml-projects/
│
├── titanic-survival-prediction/
│   ├── README.md               ← project overview, results, learnings
│   ├── notebook.ipynb          ← full exploration + experiments
│   ├── model.py                ← clean, reusable final code
│   ├── requirements.txt        ← project-specific dependencies
│   └── results/
│       ├── learning_curve.png
│       └── feature_importance.png
│
├── house-price-prediction/
│   └── ...
│
└── README.md                   ← this file
```

---

## 🚀 How to Run Any Project

```bash
# Clone the repo
git clone https://github.com/Krishnasinghcode/ml-projects.git
cd ml-projects

# Navigate to a project
cd <project-name> #eg : cd titanic-survival-prediction

# Install dependencies
pip install -r requirements.txt

# Download the required dataset
# → Check the project's README.md for the dataset download link
# → Place the CSV file in the project folder before running

# Run the notebook or script
# Change the file names accordingly
jupyter notebook notebook.ipynb
# or
python model.py
```

---

## 📬 Connect

If you're also learning ML or have feedback on any project, feel free to open an issue or reach out!

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://linkedin.com/in/krishnasinghdev)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black?logo=github)](https://github.com/krishnasinghcode)

---