"""Aegis: ML-Based Network Intrusion Detection System (Streamlit demo).

Loads the final XGBoost models (trained without TTL features) from aegis_final.pkl
and flags each network connection as normal or attack, with the attack type,
a confidence score and a per-alert explanation (SHAP values from XGBoost).
"""
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

st.set_page_config(page_title="Aegis | Network Intrusion Detection", page_icon="🛡️", layout="wide")

CAT = ["proto", "service", "state"]


# ---------------------------------------------------------------- loading
@st.cache_resource
def load_bundle():
    return joblib.load("aegis_final.pkl")


@st.cache_data
def load_demo():
    return pd.read_csv("demo_traffic.csv")


bundle = load_bundle()
bin_model, multi_model = bundle["binary"], bundle["multi"]
encoder, features = bundle["encoder"], bundle["features"]
CALIBRATED_THR = bundle["threshold"]
NUM = [c for c in features if c not in CAT]


@st.cache_data
def predict(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    X = df[features].copy()
    X["service"] = X["service"].replace("-", "none")
    p_attack = bin_model.predict_proba(X)[:, 1]
    is_attack = p_attack > threshold

    # attack type = most likely class among the attack classes only
    proba = multi_model.predict_proba(X)
    classes = list(encoder.classes_)
    attack_idx = [i for i, c in enumerate(classes) if c != "Normal"]
    attack_type = np.array(classes)[attack_idx][proba[:, attack_idx].argmax(axis=1)]

    out = pd.DataFrame({
        "verdict": np.where(is_attack, "🔴 Attack", "🟢 Normal"),
        "attack type": np.where(is_attack, attack_type, "-"),
        "attack probability": p_attack.round(4),
    }, index=df.index)
    if "true_attack_cat" in df:
        out["true class"] = df["true_attack_cat"].values
    return pd.concat([out, df[["proto", "service", "state", "dur", "sbytes", "dbytes", "rate"]]], axis=1)


def explain(row: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """Exact SHAP values for one connection, using XGBoost's built-in TreeSHAP."""
    pre, clf = bin_model.named_steps["pre"], bin_model.named_steps["clf"]
    X = row[features].copy()
    X["service"] = X["service"].replace("-", "none")
    Xt = pre.transform(X)
    contribs = clf.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)[0][:-1]

    cat_names = list(pre.named_transformers_["cat"].get_feature_names_out(CAT))
    names = cat_names + NUM

    rows = []
    for name, value in zip(names, contribs):
        if name in NUM:
            shown = f"{name} = {row[name].iloc[0]:,.4g}"
        else:
            col = next(c for c in CAT if name.startswith(c + "_"))
            shown = f"{col} = {row[col].iloc[0]}"
        rows.append((shown, float(value)))
    exp = pd.DataFrame(rows, columns=["feature", "impact"])
    exp = exp.groupby("feature", as_index=False)["impact"].sum()   # one-hot parts of one column
    return exp.reindex(exp["impact"].abs().sort_values(ascending=False).index).head(top)


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🛡️ Aegis")
st.sidebar.caption("ML-based network intrusion detection · CCS4340 Machine Learning")

source = st.sidebar.radio("Traffic source", ["Demo traffic (1,000 connections)", "Upload a CSV"])
if source.startswith("Demo"):
    data = load_demo()
else:
    up = st.sidebar.file_uploader("Network connections (UNSW-NB15 columns)", type="csv")
    if up is None:
        st.info("Upload a CSV with the UNSW-NB15 feature columns, or switch to the demo traffic.")
        st.stop()
    data = pd.read_csv(up)
    missing = [c for c in features if c not in data.columns]
    if missing:
        st.error(f"The file is missing {len(missing)} required columns: {', '.join(missing)}")
        st.stop()

mode = st.sidebar.radio("Alert threshold",
                        ["Calibrated (5% false-alarm budget)", "Default (0.5)"],
                        help="The calibrated threshold was set on local normal traffic so that "
                             "about 5% of normal connections raise an alert.")
threshold = CALIBRATED_THR if mode.startswith("Calibrated") else 0.5
st.sidebar.metric("Threshold in use", f"{threshold:.4f}")

results = predict(data, threshold)
attacks = results["verdict"].str.contains("Attack")

# ---------------------------------------------------------------- tabs
tab_dash, tab_live, tab_explain, tab_models = st.tabs(
    ["📊 Dashboard", "▶️ Live replay", "🔍 Explain an alert", "🏆 Model comparison"])

with tab_dash:
    st.header("Traffic overview")
    c1, c2, c3 = st.columns(3)
    c1.metric("Connections analysed", f"{len(results):,}")
    c2.metric("Flagged as attack", f"{attacks.sum():,}", f"{attacks.mean():.1%} of traffic", delta_color="off")
    c3.metric("Normal", f"{(~attacks).sum():,}")

    if "true_label" in data:
        y = data["true_label"].values.astype(bool)
        c4, c5 = st.columns(2)
        c4.metric("Attacks caught (recall)", f"{(attacks.values & y).sum() / y.sum():.1%}")
        c5.metric("False alarms on normal traffic", f"{(attacks.values & ~y).sum() / (~y).sum():.1%}")

    left, right = st.columns(2)
    with left:
        st.subheader("Detected attack types")
        counts = results.loc[attacks, "attack type"].value_counts()
        if counts.empty:
            st.write("No attacks detected.")
        else:
            st.bar_chart(counts)
    with right:
        st.subheader("Flagged connections")
        st.dataframe(results[attacks].sort_values("attack probability", ascending=False),
                     height=320, width='stretch')

    st.download_button("Download all results (CSV)", results.to_csv().encode(),
                       "aegis_results.csv", "text/csv")

with tab_live:
    st.header("Live traffic replay")
    st.caption("Replays connections one by one, as if they were arriving on the network.")
    a, b = st.columns(2)
    n = a.slider("Connections to replay", 10, 200, 40)
    delay = b.slider("Seconds between connections", 0.05, 1.0, 0.2)

    if st.button("▶️ Start replay", type="primary"):
        counter, alert_box, feed = st.empty(), st.empty(), st.empty()
        seen = []
        n_attacks = 0
        for i, (idx, r) in enumerate(results.head(n).iterrows(), start=1):
            seen.insert(0, r)
            is_att = "Attack" in r["verdict"]
            n_attacks += is_att
            counter.metric("Connections / attacks so far", f"{i} / {n_attacks}")
            if is_att:
                alert_box.error(f"🚨 ALERT · connection #{idx} · {r['attack type']} · "
                                f"{r['attack probability']:.1%} attack probability")
            else:
                alert_box.success(f"✅ connection #{idx} · normal")
            feed.dataframe(pd.DataFrame(seen[:12]), width='stretch')
            time.sleep(delay)
        st.info(f"Replay finished: {n_attacks} of {n} connections flagged as attacks.")

with tab_explain:
    st.header("Why was this connection flagged?")
    flagged = results.index[attacks]
    if len(flagged) == 0:
        st.write("No alerts to explain.")
    else:
        pick = st.selectbox("Choose an alert", flagged,
                            format_func=lambda i: f"#{i} · {results.loc[i, 'attack type']} · "
                                                  f"{results.loc[i, 'attack probability']:.1%}")
        exp = explain(data.loc[[pick]])
        fig, ax = plt.subplots(figsize=(8, 4.5))
        colors = ["#d62728" if v > 0 else "#1f77b4" for v in exp["impact"]]
        ax.barh(exp["feature"][::-1], exp["impact"][::-1], color=colors[::-1])
        ax.axvline(0, color="grey", lw=0.8)
        ax.set_xlabel("Impact on the attack score (SHAP, log-odds)")
        ax.set_title("Red pushes towards attack, blue towards normal")
        plt.tight_layout()
        st.pyplot(fig)
        st.caption("Values are exact SHAP contributions computed by XGBoost (TreeSHAP) for this connection.")

with tab_models:
    st.header("How the models compare")
    st.caption("UNSW-NB15 clean test set (test rows that also appear in training removed). "
               "Default threshold 0.5 unless stated.")
    st.dataframe(pd.DataFrame({
        "family": ["A: linear", "A: linear", "B: tree ensemble", "B: tree ensemble", "C: neural network"],
        "model": ["Logistic Regression", "Linear SVM", "Random Forest", "XGBoost", "MLP (Keras)"],
        "F1": [0.850, 0.848, 0.882, 0.883, 0.871],
        "ROC-AUC": [0.960, 0.961, 0.978, 0.980, 0.981],
        "recall @ 5% false alarms": [0.809, 0.809, 0.880, 0.894, 0.893],
    }), hide_index=True, width='stretch')

    st.subheader("Does the model rely on a lab artefact? (TTL ablation)")
    st.dataframe(pd.DataFrame({
        "model": ["Logistic Regression", "Logistic Regression", "XGBoost", "XGBoost"],
        "TTL features": ["with", "without", "with", "without"],
        "ROC-AUC": [0.960, 0.915, 0.980, 0.977],
        "recall @ 5% false alarms": [0.809, 0.617, 0.894, 0.885],
        "unseen Reconnaissance detected": [0.996, 0.965, 0.981, 0.982],
    }), hide_index=True, width='stretch')
    st.markdown("**Deployed model:** XGBoost trained without TTL features. It keeps almost all of its "
                "performance without them, so it relies on real traffic behaviour rather than a "
                "lab artefact.")
