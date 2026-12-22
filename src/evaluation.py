"""Evaluation helpers shared by all model families."""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score


def attack_scores(model, X):
    """Probability of attack, or a decision score for models without probabilities."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def binary_scores(model, X, y):
    pred = model.predict(X)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"precision": precision_score(y, pred), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, attack_scores(model, X)),
            "false_alarm_rate": fp / (fp + tn)}


def evaluate_binary(name, model, splits):
    """splits: dict of name -> (X, y), e.g. {'val': (X_val, y_val), 'clean_test': (...)}."""
    rows = [{"model": name, "split": s, **binary_scores(model, X, y)} for s, (X, y) in splits.items()]
    return pd.DataFrame(rows).round(4)


def threshold_for_budget(normal_scores, budget=0.05):
    """Threshold at which `budget` of normal traffic raises an alert."""
    return float(np.quantile(normal_scores, 1 - budget))


def recall_far(y_true, scores, threshold):
    y_true = np.asarray(y_true)
    pred = (np.asarray(scores) > threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return tp / (tp + fn), fp / (fp + tn)
