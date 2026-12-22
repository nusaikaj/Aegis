"""Aegis: ML-Based Network Intrusion Detection System (Streamlit demo).

Loads the final XGBoost models (trained without TTL features) from aegis_final.pkl
and flags each network connection as normal or attack, with the attack type,
a confidence score, a per-alert explanation (exact SHAP values from XGBoost)
and an audible alert.
"""
import io
import time
import wave
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

st.set_page_config(page_title="Aegis | Network Intrusion Detection", page_icon="🛡️", layout="wide")

CAT = ["proto", "service", "state"]
ROOT = Path(__file__).resolve().parent.parent          # repository root
MODEL_PATH = ROOT / "models" / "aegis_final.pkl"
DEMO_PATH = ROOT / "data" / "demo_traffic.csv"
BG, PANEL, TEXT, MUTED = "#0B1220", "#111A2E", "#E6EDF7", "#94A3B8"
RED, TEAL, BLUE = "#F87171", "#14B8A6", "#60A5FA"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": TEXT, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": "#334155", "axes.titleweight": "bold", "font.size": 10,
})

st.markdown(f"""
<style>
[data-testid="stMetric"] {{ background:{PANEL}; border:1px solid #1F2A44; border-radius:12px; padding:14px 18px; }}
[data-testid="stMetricLabel"] p {{ color:{MUTED}; }}
.stAudio, [data-testid="stAudio"] {{ display:none; }}
.aegis-hero {{ background:linear-gradient(90deg, #0F2A3D 0%, {PANEL} 100%); border:1px solid #1F2A44;
              border-radius:16px; padding:22px 28px; margin-bottom:18px; display:flex; align-items:center; gap:22px; }}
.aegis-hero h1 {{ margin:0; padding:0; font-size:2.1rem; color:{TEXT}; }}
.aegis-hero p {{ margin:4px 0 10px 0; color:{MUTED}; }}
.aegis-badge {{ display:inline-block; background:#0B1220; border:1px solid #1F2A44; color:{TEAL};
               border-radius:999px; padding:3px 12px; margin-right:8px; font-size:0.8rem; }}
.aegis-verdict {{ border-radius:14px; padding:18px 22px; font-size:1.3rem; font-weight:700; }}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- loading
@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_demo():
    return pd.read_csv(DEMO_PATH)


bundle = load_bundle()
bin_model, multi_model = bundle["binary"], bundle["multi"]
encoder, features = bundle["encoder"], bundle["features"]
CALIBRATED_THR = bundle["threshold"]
NUM = [c for c in features if c not in CAT]
PRE = bin_model.named_steps["pre"]
CAT_OPTIONS = dict(zip(CAT, PRE.named_transformers_["cat"].categories_))


@st.cache_data
def scores(df: pd.DataFrame):
    X = df[features].copy()
    X["service"] = X["service"].replace("-", "none")
    p_attack = bin_model.predict_proba(X)[:, 1]
    proba = multi_model.predict_proba(X)
    classes = list(encoder.classes_)
    attack_idx = [i for i, c in enumerate(classes) if c != "Normal"]
    attack_type = np.array(classes)[attack_idx][proba[:, attack_idx].argmax(axis=1)]
    return p_attack, attack_type


def predict(df: pd.DataFrame, threshold: float) -> pd.DataFrame:
    p_attack, attack_type = scores(df)
    is_attack = p_attack > threshold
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
    clf = bin_model.named_steps["clf"]
    X = row[features].copy()
    X["service"] = X["service"].replace("-", "none")
    contribs = clf.get_booster().predict(xgb.DMatrix(PRE.transform(X)), pred_contribs=True)[0][:-1]
    names = list(PRE.named_transformers_["cat"].get_feature_names_out(CAT)) + NUM
    rows = []
    for name, value in zip(names, contribs):
        if name in NUM:
            shown = f"{name} = {row[name].iloc[0]:,.4g}"
        else:
            col = next(c for c in CAT if name.startswith(c + "_"))
            shown = f"{col} = {X[col].iloc[0]}"
        rows.append((shown, float(value)))
    exp = pd.DataFrame(rows, columns=["feature", "impact"])
    exp = exp.groupby("feature", as_index=False)["impact"].sum()
    return exp.reindex(exp["impact"].abs().sort_values(ascending=False).index).head(top)


def explain_chart(row: pd.DataFrame):
    exp = explain(row)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    colors = [RED if v > 0 else BLUE for v in exp["impact"]]
    ax.barh(exp["feature"][::-1], exp["impact"][::-1], color=colors[::-1])
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_xlabel("Impact on the attack score (SHAP, log-odds)")
    ax.set_title("Red pushes towards attack, blue towards normal", loc="left")
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def beep(n: int) -> bytes:
    """Two short alarm tones as a WAV file; the length varies with n so each alert replays."""
    sr = 22050
    t = np.linspace(0, 0.16, int(sr * 0.16), endpoint=False)
    tone = np.sin(2 * np.pi * 880 * t) * np.hanning(len(t))
    gap = np.zeros(int(sr * 0.06))
    signal = np.concatenate([tone, gap, tone, np.zeros(n % 50 + 1)])
    pcm = (signal * 0.45 * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def play_alarm(slot, n: int):
    if sound_on:
        slot.audio(beep(n), format="audio/wav", autoplay=True)


# ---------------------------------------------------------------- sidebar
st.sidebar.markdown("## 🛡️ Aegis")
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
                        ["Calibrated (5% false-alarm budget)", "Default (0.5)", "Custom"],
                        help="The calibrated threshold was set on local normal traffic so that "
                             "about 5% of normal connections raise an alert.")
if mode.startswith("Calibrated"):
    threshold = CALIBRATED_THR
elif mode.startswith("Default"):
    threshold = 0.5
else:
    threshold = st.sidebar.slider("Custom threshold", 0.01, 0.99, round(CALIBRATED_THR, 2), 0.01)
st.sidebar.metric("Threshold in use", f"{threshold:.4f}")
sound_on = st.sidebar.toggle("🔊 Alert sound", value=True)

results = predict(data, threshold)
attacks = results["verdict"].str.contains("Attack")
has_truth = "true_label" in data

# ---------------------------------------------------------------- header
st.markdown("""
<div class="aegis-hero">
  <div style="font-size:3.2rem">🛡️</div>
  <div>
    <h1>Aegis</h1>
    <p>Machine learning that watches network traffic, flags attacks and explains every alert.</p>
    <span class="aegis-badge">XGBoost</span><span class="aegis-badge">TTL-free features</span>
    <span class="aegis-badge">Calibrated threshold</span><span class="aegis-badge">SHAP explanations</span>
  </div>
</div>
""", unsafe_allow_html=True)

tab_dash, tab_live, tab_test, tab_explain, tab_types, tab_models = st.tabs(
    ["📊 Dashboard", "▶️ Live replay", "🧪 Test a connection", "🔍 Explain an alert",
     "🧩 Attack types", "🏆 Model comparison"])

with tab_dash:
    c1, c2, c3 = st.columns(3)
    c1.metric("Connections analysed", f"{len(results):,}")
    c2.metric("Flagged as attack", f"{attacks.sum():,}", f"{attacks.mean():.1%} of traffic", delta_color="off")
    c3.metric("Normal", f"{(~attacks).sum():,}")

    if has_truth:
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
            st.bar_chart(counts, color=RED, horizontal=True)
    with right:
        st.subheader("Flagged connections")
        st.dataframe(results[attacks].sort_values("attack probability", ascending=False),
                     height=320, width="stretch")

    if has_truth:
        st.subheader("Threshold trade-off")
        p, _ = scores(data)
        grid = np.linspace(0.01, 0.99, 99)
        rec = [((p > t) & y).sum() / y.sum() for t in grid]
        far = [((p > t) & ~y).sum() / (~y).sum() for t in grid]
        fig, ax = plt.subplots(figsize=(10, 3.2))
        ax.plot(grid, rec, color=TEAL, lw=2, label="Attacks caught (recall)")
        ax.plot(grid, far, color=RED, lw=2, label="False alarms")
        ax.axvline(threshold, color=TEXT, ls="--", lw=1)
        ax.text(threshold, 1.02, f" threshold {threshold:.2f}", color=TEXT, fontsize=9)
        ax.set_xlabel("Alert threshold"); ax.set_ylim(0, 1.08)
        ax.legend(frameon=False, loc="center left")
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Moving the threshold right cuts false alarms but misses more attacks.")

    st.download_button("Download all results (CSV)", results.to_csv().encode(),
                       "aegis_results.csv", "text/csv")

with tab_live:
    st.subheader("Live traffic replay")
    st.caption("Replays connections one by one, as if they were arriving on the network. "
               "Turn on your speakers to hear the alarm.")
    a, b = st.columns(2)
    n = a.slider("Connections to replay", 10, 200, 40)
    delay = b.slider("Seconds between connections", 0.1, 1.5, 0.5)

    if st.button("▶️ Start replay", type="primary"):
        counter, alert_box, sound_box, feed = st.empty(), st.empty(), st.empty(), st.empty()
        seen, n_attacks = [], 0
        for i, (idx, r) in enumerate(results.head(n).iterrows(), start=1):
            seen.insert(0, r)
            is_att = "Attack" in r["verdict"]
            n_attacks += is_att
            counter.metric("Connections / attacks so far", f"{i} / {n_attacks}")
            if is_att:
                alert_box.error(f"🚨 ALERT · connection #{idx} · {r['attack type']} · "
                                f"{r['attack probability']:.1%} attack probability")
                play_alarm(sound_box, i)
            else:
                alert_box.success(f"✅ connection #{idx} · normal")
                sound_box.empty()
            feed.dataframe(pd.DataFrame(seen[:12]), width="stretch")
            time.sleep(delay)
        st.info(f"Replay finished: {n_attacks} of {n} connections flagged as attacks.")

with tab_test:
    st.subheader("Test a single connection")
    st.caption("Start from a real connection, change any values, and see how Aegis reacts.")
    if has_truth:
        kinds = ["Normal"] + sorted(k for k in data["true_attack_cat"].unique() if k != "Normal")
        start = st.selectbox("Start from an example of", kinds)
        base = data[data["true_attack_cat"] == start].iloc[[0]].copy()
    else:
        start = "row 0"
        base = data.iloc[[0]].copy()

    EDIT = [("dur", "Duration (seconds)"), ("sbytes", "Bytes sent"), ("dbytes", "Bytes received"),
            ("spkts", "Packets sent"), ("dpkts", "Packets received"), ("rate", "Packets per second"),
            ("smean", "Mean packet size sent"), ("dmean", "Mean packet size received"),
            ("ct_srv_src", "Same service + source, last 100 conns"),
            ("ct_dst_sport_ltm", "Same destination + source port, last 100"),
            ("ct_srv_dst", "Same service + destination, last 100"),
            ("ct_src_dport_ltm", "Same source + destination port, last 100")]

    with st.form("manual"):
        vals = {}
        cc = st.columns(3)
        for col, box in zip(CAT, cc):
            opts = list(CAT_OPTIONS[col])
            cur = str(base[col].iloc[0]).replace("-", "none") if col == "service" else str(base[col].iloc[0])
            vals[col] = box.selectbox(col, opts, index=opts.index(cur) if cur in opts else 0,
                                      key=f"m_{start}_{col}")
        nc = st.columns(3)
        for k, (f, label) in enumerate(EDIT):
            vals[f] = nc[k % 3].number_input(label, min_value=0.0, value=float(base[f].iloc[0]),
                                             key=f"m_{start}_{f}")
        go = st.form_submit_button("🔍 Analyse connection", type="primary")

    if go:
        row = base.copy()
        for f, v in vals.items():
            row[f] = v
        r = predict(row, threshold).iloc[0]
        if "Attack" in r["verdict"]:
            st.markdown(f'<div class="aegis-verdict" style="background:#3B1219;border:1px solid {RED}">'
                        f'🚨 ATTACK DETECTED · {r["attack type"]} · '
                        f'{r["attack probability"]:.1%} attack probability</div>', unsafe_allow_html=True)
            play_alarm(st.empty(), int(time.time()))
        else:
            st.markdown(f'<div class="aegis-verdict" style="background:#0F2E2A;border:1px solid {TEAL}">'
                        f'✅ NORMAL · {r["attack probability"]:.1%} attack probability</div>',
                        unsafe_allow_html=True)
        st.write("")
        explain_chart(row)

with tab_explain:
    st.subheader("Why was this connection flagged?")
    flagged = results.index[attacks]
    if len(flagged) == 0:
        st.write("No alerts to explain.")
    else:
        pick = st.selectbox("Choose an alert", flagged,
                            format_func=lambda i: f"#{i} · {results.loc[i, 'attack type']} · "
                                                  f"{results.loc[i, 'attack probability']:.1%}")
        explain_chart(data.loc[[pick]])
        st.caption("Exact SHAP contributions computed by XGBoost (TreeSHAP) for this connection.")

with tab_types:
    st.subheader("Which attack types get confused?")
    if not has_truth:
        st.info("This view needs true labels, so it is available for the demo traffic only.")
    else:
        pred_cls = np.where(attacks, results["attack type"], "Normal")
        true_cls = data["true_attack_cat"].values
        order = ["Normal"] + sorted(set(true_cls) - {"Normal"})
        cols_order = ["Normal"] + sorted((set(pred_cls) | set(true_cls)) - {"Normal"})
        cm = pd.crosstab(pd.Series(true_cls, name="true"), pd.Series(pred_cls, name="predicted"))
        cm = cm.reindex(index=order, columns=cols_order, fill_value=0)
        share = cm.div(cm.sum(axis=1), axis=0)

        from matplotlib.colors import LinearSegmentedColormap
        cmap = LinearSegmentedColormap.from_list("aegis", [PANEL, "#0E7C70", TEAL])
        fig, ax = plt.subplots(figsize=(8, 5.5))
        ax.imshow(share.values, cmap=cmap, vmin=0, vmax=1)
        ax.set_xticks(range(len(cols_order)), cols_order, rotation=40, ha="right")
        ax.set_yticks(range(len(order)), order)
        for i in range(len(order)):
            for j in range(len(cols_order)):
                v = cm.values[i, j]
                if v:
                    ax.text(j, i, v, ha="center", va="center", fontsize=9,
                            color=BG if share.values[i, j] > 0.6 else TEXT, fontweight="bold")
        ax.set_xlabel("Predicted by Aegis"); ax.set_ylabel("True class")
        ax.set_title("Each row shows where that class's connections ended up", loc="left")
        plt.tight_layout()
        left, _ = st.columns([3, 2])
        left.pyplot(fig)
        plt.close(fig)
        st.caption("Counts on the demo traffic at the current threshold; colour shows the share of each row. "
                   "Analysis, Backdoor and DoS look alike in UNSW-NB15, so they are often confused with Exploits.")

with tab_models:
    st.subheader("How the models compare")
    st.caption("UNSW-NB15 clean test set (test rows that also appear in training removed). "
               "Default threshold 0.5 unless stated.")
    st.dataframe(pd.DataFrame({
        "family": ["A: linear / probabilistic", "A: linear / probabilistic", "B: tree ensemble",
                   "B: tree ensemble", "C: neural network"],
        "model": ["Logistic Regression (L1, C=10)", "Gaussian Naive Bayes", "Random Forest (depth 25)",
                  "XGBoost (depth 6)", "MLP (128-64, dropout 0.3)"],
        "built by": ["M.J. Fesal", "M.J. Fesal", "A.J. Nusaik Ahamath", "A.J. Nusaik Ahamath",
                     "A.K.M. Mohammed Ashrif"],
        "F1": [0.853, 0.812, 0.882, 0.883, 0.871],
        "ROC-AUC": [0.964, 0.853, 0.978, 0.980, 0.980],
        "false alarms": ["35.0%", "47.7%", "26.7%", "25.7%", "29.9%"],
        "train / val F1": ["0.908 / 0.907", "0.889 / 0.888", "0.998 / 0.931", "0.966 / 0.934",
                           "0.925 / 0.921"],
    }), hide_index=True, width="stretch")
    st.caption("Attack typing (10 classes), macro F1 on the clean test set: Logistic Regression 0.388, "
               "XGBoost 0.548, MLP 0.419. Random Forest overfits (train F1 0.998); Naive Bayes assumes "
               "independent features, which traffic features are not, so it raises the most false alarms.")

    st.subheader("Calibrated threshold (5% false-alarm budget)")
    st.dataframe(pd.DataFrame({
        "model": ["Logistic Regression", "Random Forest", "XGBoost", "MLP"],
        "recall @ 5% false alarms": [0.809, 0.880, 0.894, 0.893],
    }), hide_index=True, width="stretch")

    st.subheader("Does the model rely on a lab artefact? (TTL ablation)")
    st.dataframe(pd.DataFrame({
        "model": ["Logistic Regression", "Logistic Regression", "XGBoost", "XGBoost"],
        "TTL features": ["with", "without", "with", "without"],
        "ROC-AUC": [0.960, 0.915, 0.980, 0.977],
        "recall @ 5% false alarms": [0.809, 0.617, 0.894, 0.885],
        "unseen Reconnaissance detected": [0.996, 0.965, 0.981, 0.982],
    }), hide_index=True, width="stretch")
    st.markdown("**Deployed model:** XGBoost trained without TTL features. It keeps almost all of its "
                "performance without them, so it relies on real traffic behaviour rather than a "
                "lab artefact.")
