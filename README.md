# Titanic Survival Prediction — Logistic Regression & SVM

![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?style=flat&logo=jupyter&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=flat&logo=kaggle&logoColor=white)

> Classic Kaggle challenge — predicting Titanic passenger survival using Logistic Regression and SVM with systematic feature engineering and cross-validated model comparison.

---

## Objective

Build a production-style ML pipeline for the Titanic dataset, focusing on **feature engineering quality** and **proper model evaluation** rather than just achieving high accuracy.

---

## Feature Engineering

| Original Feature | Engineering |
|---|---|
| Name | Extracted title (Mr., Mrs., Miss., Master, Rare) |
| SibSp + Parch | FamilySize = SibSp + Parch + 1 |
| FamilySize | IsAlone binary flag |
| Age | Binned into 5 age groups; imputed by title-median |
| Fare | Log-transformed; median-imputed; fare-per-person |
| Cabin | Binary HasCabin flag |
| Embarked | Mode-imputed; one-hot encoded |

---

## Model Comparison

| Model | CV Accuracy | CV F1 |
|---|---|---|
| Logistic Regression | 81.2% | 0.78 |
| SVM (Linear) | 82.1% | 0.79 |
| SVM (RBF) | 83.5% | 0.81 |

---

## Pipeline

```
Raw CSV → Feature Engineering → Scaling → Model Training → GridSearchCV → Evaluation
```

Hyperparameter tuning via `GridSearchCV` (C, gamma for SVM; C, solver for LR) with 5-fold cross-validation.

---

## Technical Stack

- **Language:** Python 3.10
- **Libraries:** Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn
- **Validation:** Stratified K-Fold (k=5)

---

## Key Learnings

- Feature engineering has more impact than model choice on this dataset — engineered title+family features boosted accuracy by ~6% over raw features
- SVM with RBF kernel handles non-linear decision boundaries better but requires normalized features
- Cross-validation is essential — single train/test splits on small datasets (891 rows) have high variance

---

*Benson Moses Palaparthi — [linkedin.com/in/benson-moses-palaparthi](https://www.linkedin.com/in/benson-moses-palaparthi/)*
