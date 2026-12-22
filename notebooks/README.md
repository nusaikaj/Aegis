# Notebooks

| Notebook | Owner | Contents |
|---|---|---|
| `00_Shared_Pipeline.ipynb` | Group | Data audit and cleaning, EDA, feature selection, splits, preprocessor, step-beyond analysis (threshold calibration, zero-day simulation, TTL ablation, SHAP), final model |
| `Aegis_Model_A_Linear.ipynb` | M.J. Fesal | Family A: Logistic Regression (L1/L2) and Gaussian Naïve Bayes |
| `Aegis_Model_B_Trees.ipynb` | A.J. Nusaik Ahamath | Family B: Random Forest and XGBoost |
| `Aegis_Model_C_NeuralNet.ipynb` | A.K.M. Mohammed Ashrif | Family C: multilayer perceptron (Keras) |

Run `00_Shared_Pipeline.ipynb` first: it creates `splits.pkl` and `preprocessor.pkl`, which the family notebooks load.
