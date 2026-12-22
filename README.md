# 🛡️ Aegis: ML-Based Network Intrusion Detection System

**CCS4340 Machine Learning · Group Assignment · ML_Group_01**
Sri Lanka Technology Campus, Faculty of Computing · Year 3, Semester 2 (2026)

**Live demo:** https://aegis-network-detection-system.streamlit.app

## Group members

| Member | Name | Student ID | Model family | Branch |
|---|---|---|---|---|
| Member 1 (Leader) | M.J. Fesal | CIT-24-01-0074 | A: Linear and probabilistic (Logistic Regression, Naïve Bayes) | `feature/CIT-24-01-0074-model` |
| Member 2 | A.J. Nusaik Ahamath | CIT-24-01-0502 | B: Trees and margins (Random Forest, XGBoost) | `feature/CIT-24-01-0502-model` |
| Member 3 | A.K.M. Mohammed Ashrif | CIT-24-01-0503 | C: Neural network (MLP) | `feature/CIT-24-01-0503-model` |

## Problem statement

Firewalls block traffic with fixed IP and port rules, so they miss attacks that use allowed ports and new attacks with no rule. Aegis learns the behaviour of network traffic to flag each connection as **normal or attack** and to name the **attack type**. It is intended for network and security teams (SOC analysts) as a second layer of defence beside the firewall.

**ML category:** supervised learning. Binary classification (normal vs attack) and multi-class classification (Normal + 9 attack types).

## Dataset

| Item | Details |
|---|---|
| Name | UNSW-NB15 (UNSW Canberra Cyber Range Lab) |
| Source | https://research.unsw.edu.au/projects/unsw-nb15-dataset |
| Licence | Free for academic research; commercial use not permitted; the authors' papers must be cited |
| Size | 175,341 training and 82,332 testing records; 42 features |
| Target | `label` (0 = normal, 1 = attack) and `attack_cat` (9 attack types) |
| After cleaning | 101,040 unique training records; 73,791-record clean test set |

The full dataset is **not** committed. See [`data/README.md`](data/README.md) for download instructions.

## Step beyond

- **Leakage-aware evaluation:** removed 74,301 duplicate or conflicting training records (42.4%) and built a clean test set without the 8,541 rows shared with training.
- **Real-world twist, cost-sensitive threshold:** thresholds calibrated to a 5% false-alarm budget; a threshold set on local traffic gives 88.3% recall at 4.7% false alarms.
- **Zero-day simulation:** Reconnaissance removed from training; XGBoost still detects 98% of it.
- **TTL ablation:** removing a suspected testbed artefact cuts Logistic Regression's recall at 5% false alarms from 0.809 to 0.617, but XGBoost keeps 0.885, so the deployed model is TTL-free.
- **Deeper analysis:** SHAP explanations for every alert in the app.

**Why:** a security team needs to know whether a detector will work on *their* network, not just its accuracy on a benchmark.

## Results summary (clean test set)

| Model | Family | Built by | Best hyperparameters | F1 | ROC-AUC | False alarms | Train / val F1 |
|---|---|---|---|---|---|---|---|
| Logistic Regression | A | M.J. Fesal | L1, C = 10 | 0.853 | 0.964 | 35.0% | 0.908 / 0.907 |
| Gaussian Naïve Bayes | A | M.J. Fesal | var_smoothing = 0.1 | 0.812 | 0.853 | 47.7% | 0.889 / 0.888 |
| Random Forest | B | A.J. Nusaik Ahamath | 200 trees, depth 25 | 0.882 | 0.978 | 26.7% | 0.998 / 0.931 |
| **XGBoost** | B | A.J. Nusaik Ahamath | 400 trees, depth 6 | **0.883** | **0.980** | **25.7%** | 0.966 / 0.934 |
| MLP (Keras) | C | A.K.M. Mohammed Ashrif | 128-64, dropout 0.3, lr 0.001 | 0.871 | 0.980 | 29.9% | 0.925 / 0.921 |

Threshold 0.5. **Attack typing (10 classes), macro F1:** Logistic Regression 0.388, XGBoost **0.548**, MLP 0.419.
Linear models slightly underfit, Random Forest overfits, XGBoost has the best balance.

**Selected model:** XGBoost trained without TTL features (calibrated threshold 0.9008): recall 0.883, false-alarm rate 4.7%, ROC-AUC 0.978 on unseen data.

## Repository structure

```
ML_Group_01/
├── data/          download instructions + small demo sample (demo_traffic.csv)
├── notebooks/     one notebook per model family + shared pipeline notebook
├── src/           reusable code: cleaning, features, evaluation
├── models/        deployed model bundle (aegis_final.pkl)
├── app/           Streamlit demo (app.py)
├── reports/       final report
├── screenshots/   app and Git screenshots
├── videos/        progress video link
├── requirements.txt
├── README.md
└── .gitignore
```

## Setup and running

Python 3.12 is recommended.

```bash
git clone https://github.com/nusaikaj/ML_Group_01.git
cd ML_Group_01
pip install -r requirements.txt
```

**Run the demo locally**

```bash
streamlit run app/app.py
```

**Reproduce the models**

1. Download the dataset as described in `data/README.md`.
2. Run the shared pipeline notebook in `notebooks/` (cleaning, EDA, splits, preprocessor).
3. Run each family notebook: `Aegis_Model_A_Linear.ipynb`, `Aegis_Model_B_Trees.ipynb`, `Aegis_Model_C_NeuralNet.ipynb`.

All notebooks were developed in Google Colab with data in Google Drive (`/content/drive/MyDrive/Aegis/`); change `BASE` in the first cell to run elsewhere. Random seeds are fixed at 42.

## Git workflow

Each member works on their own `feature/<studentID>-model` branch and opens a pull request into `main`, which is reviewed and merged.

## Citation

N. Moustafa and J. Slay, "UNSW-NB15: A comprehensive data set for network intrusion detection systems (UNSW-NB15 network data set)," in *Proc. MilCIS*, 2015.

AI assistance (Claude) was used for code and drafting; all results were run and checked by the group.
