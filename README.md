# ❤️ Heart Disease Prediction

End-to-end machine learning project that predicts the presence of heart disease from 13 clinical features
(UCI Heart Disease dataset), including model comparison, hyperparameter tuning, explainability and an interactive Streamlit app.

> ⚠️ Educational project. Not a medical diagnosis tool.

## Results
| Model | CV F1 (5-fold) | Test F1 | Test Recall | Test ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.8326 | 0.8475 | 0.8929 | 0.9535 |
| Random Forest | 0.8088 | 0.8814 | 0.9286 | 0.9502 |
| XGBoost | 0.7987 | 0.8772 | 0.8929 | 0.9491 |
| SVM | 0.8125 | 0.8525 | 0.9286 | 0.9545 |

Plots: `reports/confusion_matrix.png`, `reports/roc_curves.png`, `reports/feature_importance.png`
![Streamlit App Demo](reports/app_demo.jpg)
## Approach
1. **EDA**: distributions, missing values (`ca`, `thal`), outliers, class balance, correlations.
2. **Stratified train/test split (80/20) before any preprocessing** to prevent data leakage.
3. **Preprocessing pipeline** (`ColumnTransformer`): median imputation + scaling for numeric, mode imputation + one-hot for categorical.
4. **4 models** (Logistic Regression, Random Forest, XGBoost, SVM) compared with **5-fold Stratified CV**, tuned with **GridSearchCV** (optimizing F1).
5. **Evaluation** on the held-out test set: F1, Recall, Precision, ROC-AUC, Confusion Matrix (not accuracy alone).
6. **Explainability**: Permutation Importance and SHAP.
7. **Streamlit app** to get a risk estimate from user input.

## Project structure