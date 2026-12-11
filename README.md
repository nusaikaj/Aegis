# 🛡️ Aegis: ML-Based Network Intrusion Detection System

Aegis flags network connections as **normal or attack**, names the **attack type**, and explains **why** each alert was raised.

Built for CCS4340 Machine Learning (Sri Lanka Technology Campus, 2026) on the UNSW-NB15 dataset.

## Live demo
Streamlit app: *add your link here*

## What the app does
- **Dashboard:** analyses 1,000 unseen connections (or your own CSV) and shows attacks caught, false alarms and attack types
- **Live replay:** replays traffic one connection at a time with real-time alerts
- **Explain an alert:** exact SHAP values from XGBoost show which features drove each alert
- **Model comparison:** results for all five models and the TTL ablation

## Key results (UNSW-NB15 clean test set)
| Model | ROC-AUC | Recall at 5% false alarms |
|---|---|---|
| Logistic Regression | 0.960 | 0.809 |
| Linear SVM | 0.961 | 0.809 |
| Random Forest | 0.978 | 0.880 |
| XGBoost | 0.980 | 0.894 |
| MLP (Keras) | 0.981 | 0.893 |

**Deployed model:** XGBoost trained without TTL features. Removing TTL drops Logistic Regression's recall at 5% false alarms from 0.809 to 0.617, but XGBoost keeps 0.885, so it relies on real traffic behaviour rather than a lab artefact. With a threshold calibrated on local normal traffic it catches 88.3% of attacks at 4.7% false alarms.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Dataset and licence
UNSW-NB15, UNSW Canberra Cyber Range Lab ([source](https://research.unsw.edu.au/projects/unsw-nb15-dataset)). Free for academic research; commercial use is not permitted.

Moustafa, N. and Slay, J. (2015). UNSW-NB15: a comprehensive data set for network intrusion detection systems. *Military Communications and Information Systems Conference (MilCIS)*, IEEE.
