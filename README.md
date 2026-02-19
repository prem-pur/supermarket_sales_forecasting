# Supermarket Sales Forecasting

A machine learning project to forecast sales of various products across BigMart outlets, using multiple regression models and a structured preprocessing pipeline.

---

## Problem Statement

Predict future sales (`Item_Outlet_Sales`) of various products across BigMart outlets to help optimize inventory management, reduce waste, and improve business decision-making.

---

## Dataset

| Property | Detail |
|---|---|
| **Name** | Big Mart Sales Dataset |
| **Source** | [Kaggle](https://www.kaggle.com/datasets/brijbhushannanda1979/bigmart-sales-data) |
| **Type** | Structured Tabular Data |
| **Features** | 12 columns (product & outlet information) |
| **Train Records** | 8,523 rows (with sales values) |
| **Test Records** | 5,687 rows (for prediction) |
| **Target Variable** | `Item_Outlet_Sales` (continuous, in INR) |

---

## Preprocessing Pipeline

- **Missing Data:** Mean/Median imputation for numerical columns; Mode imputation for `Outlet_Size`
- **Fat Content Standardization:** Unified inconsistent labels (e.g., `"LF"`, `"low fat"` → `"Low Fat"`)
- **Encoding:** Label Encoding for ordinal features; One-Hot Encoding for nominal features
- **Outlier Handling:** IQR method applied to `Item_Outlet_Sales`
- **Feature Scaling:** `StandardScaler` applied to `Item_Weight`, `Item_Visibility`, and `Item_MRP`
- **Feature Engineering:** Added `Outlet_Age`, `Item_MRP_Category`, and interaction features

---

## Models Implemented

| Model | Best Variant | Test R² | Test RMSE (INR) | Test MAE (INR) |
|---|---|---|---|---|
| Decision Tree Regressor | Pruned | **0.6266** | **966.98** | 697.52 |
| XGBoost Regressor | Tuned | ~0.61–0.63 | ~980–990 | ~690–740 |
| Random Forest Regressor | Tuned | ~0.60–0.62 | ~990–1000 | ~700–750 |
| MLP Regressor | Deep | 0.5943 | 1007.92 | — |
| Linear Regression | Lasso Tuned | 0.5920 | 1010.80 | 769.31 |
| ElasticNet Regressor | Tuned | 0.5894 | 1013.91 | 772.36 |

### Selected Model: Pruned Decision Tree Regressor

The Pruned Decision Tree achieved the highest R² (0.6266) and lowest RMSE (966.98 INR), while also offering strong interpretability through feature importance scores — making it the best trade-off between accuracy and explainability.

---

## Key Insights

- Preprocessing and feature engineering (especially `Outlet_Age`) significantly improved model accuracy.
- Pruning was critical for the Decision Tree — the untuned baseline suffered from overfitting.
- Simple linear models (Linear Regression, ElasticNet) underperformed due to non-linear patterns in the data.
- Ensemble models (Random Forest, XGBoost) performed competitively but were edged out by the interpretable Pruned Decision Tree.

---

## Ethical Considerations

- **Transparency:** Pruned Decision Tree selected for its interpretability.
- **Fairness:** Ensured balanced predictions across outlet types and locations.
- **Bias Mitigation:** Cross-validation, balanced preprocessing, and regularization applied throughout.
- **Privacy:** Data anonymized and processed locally.
- **Human Oversight:** Models are advisory tools, not automated decision-makers.

---

## Future Improvements

- Incorporate more rural outlet data to reduce geographic bias.
- Deepen feature importance analysis for more refined predictions.
- Build a real-time forecasting dashboard for practical deployment.

---

## Tech Stack

- **Language:** Python 3.x
- **Libraries:** `pandas`, `numpy`, `scikit-learn`, `xgboost`, `tensorflow/keras`, `matplotlib`, `seaborn`
