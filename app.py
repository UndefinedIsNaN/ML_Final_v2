import os
import time
import uuid

import numpy as np
import pandas as pd
import requests
import streamlit as st

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
)
from scipy.stats import chi2_contingency, fisher_exact
import matplotlib.pyplot as plt


# ----------------------------
# Config
# ----------------------------
FEATURES = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

DATA_DIR = "data"
LOG_DIR = "logs"
TRAIN_CSV = os.path.join(DATA_DIR, "train.csv")
CURRENT_CSV = os.path.join(DATA_DIR, "current.csv")
IRIS_EXTENDED_CSV = os.path.join(DATA_DIR, "iris_extended.csv")
AB_LOG_CSV = os.path.join(LOG_DIR, "ab_requests.csv")

DEFAULT_BASE_URL = "http://localhost:8000"  # Flask port mapped наружу


# ----------------------------
# Helpers: dataset ops
# ----------------------------
def ensure_dirs():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)


def make_baseline_iris(train_path=TRAIN_CSV, current_path=CURRENT_CSV,
                       classes=("versicolor", "virginica"), positive_class="virginica",
                       test_size=0.3, random_state=42):
    iris = load_iris(as_frame=True)
    df = iris.frame.copy()

    df = df.rename(columns={
        "sepal length (cm)": "sepal_length",
        "sepal width (cm)": "sepal_width",
        "petal length (cm)": "petal_length",
        "petal width (cm)": "petal_width",
        "target": "species_id",
    })

    id_to_name = {i: name for i, name in enumerate(iris.target_names)}
    df["species"] = df["species_id"].map(id_to_name)

    df = df[df["species"].isin(classes)].copy()
    df["target"] = (df["species"] == positive_class).astype(int)
    df = df[FEATURES + ["target"]].dropna().copy()

    train_df, current_df = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df["target"]
    )
    train_df.to_csv(train_path, index=False)
    current_df.to_csv(current_path, index=False)

    return train_df, current_df


def make_current_from_iris_extended(extended_csv=IRIS_EXTENDED_CSV,
                                   out_current=CURRENT_CSV,
                                   classes=("versicolor", "virginica"),
                                   positive_class="virginica",
                                   n=None,
                                   random_state=42):
    df = pd.read_csv(extended_csv)

    required = set(["species"] + FEATURES)
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"iris_extended.csv missing columns: {sorted(missing)}")

    df = df[df["species"].isin(classes)].copy()
    df = df[["species"] + FEATURES].dropna().copy()
    df["target"] = (df["species"] == positive_class).astype(int)
    df = df[FEATURES + ["target"]]

    if n is not None:
        df = df.sample(n=min(int(n), len(df)), random_state=random_state).reset_index(drop=True)

    df.to_csv(out_current, index=False)
    return df


def apply_drift_to_current(path=CURRENT_CSV,
                           shift_petal_length=0.25,
                           scale_petal_width=1.10,
                           noise_sepal_width=0.03,
                           seed=123):
    df = pd.read_csv(path)
    for c in FEATURES + ["target"]:
        if c not in df.columns:
            raise ValueError(f"{path} must contain columns {FEATURES + ['target']}")

    rng = np.random.default_rng(seed)
    df2 = df.copy()

    if shift_petal_length != 0:
        df2["petal_length"] = df2["petal_length"] + shift_petal_length
    if scale_petal_width != 1.0:
        df2["petal_width"] = df2["petal_width"] * scale_petal_width
    if noise_sepal_width != 0:
        df2["sepal_width"] = df2["sepal_width"] + rng.normal(0, noise_sepal_width, size=len(df2))

    df2.to_csv(path, index=False)
    return df, df2


# ----------------------------
# Helpers: Flask calls
# ----------------------------
def flask_set_b_traffic(base_url: str, b_traffic: float):
    r = requests.post(f"{base_url}/config/traffic", json={"b_traffic": float(b_traffic)}, timeout=15)
    r.raise_for_status()
    return r.json()


def flask_reload_models(base_url: str):
    r = requests.post(f"{base_url}/reload_models", timeout=15)
    r.raise_for_status()
    return r.json()


def send_requests_from_current(base_url: str, current_csv: str, n: int, shuffle: bool, user_id_start: int):
    df = pd.read_csv(current_csv)
    need = set(FEATURES + ["target"])
    if not need.issubset(df.columns):
        raise ValueError(f"{current_csv} must contain columns {sorted(need)}")

    if shuffle:
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    url = f"{base_url}/predict"

    ok, fail = 0, 0
    t0 = time.time()

    prog = st.progress(0)
    status = st.empty()

    for i in range(n):
        row = df.iloc[i % len(df)].to_dict()
        y_true = int(row["target"])
        features = {k: float(row[k]) for k in FEATURES}

        payload = {
            "request_id": str(uuid.uuid4()),
            "user_id": int(user_id_start + i),
            "y_true": y_true,
            "features": features,
        }

        try:
            resp = requests.post(url, json=payload, timeout=15)
            resp.raise_for_status()
            ok += 1
        except Exception:
            fail += 1

        if (i + 1) % 10 == 0 or (i + 1) == n:
            prog.progress((i + 1) / n)
            status.write(f"sent={i+1}/{n}, ok={ok}, fail={fail}")

    dt = time.time() - t0
    return {"sent": n, "ok": ok, "fail": fail, "time_sec": dt, "rps": ok / max(dt, 1e-9)}


# ----------------------------
# Helpers: analysis & plots
# ----------------------------
def plot_confusion(y_true, y_pred, title="Confusion matrix", labels=("0 (neg)", "1 (pos)")):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")

    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(labels); ax.set_yticklabels(labels)

    tags = np.array([["TN", "FP"], ["FN", "TP"]])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{tags[i,j]}\n{cm[i,j]}", ha="center", va="center", fontsize=12)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    st.pyplot(fig)

    return {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def metrics_block(df: pd.DataFrame) -> dict:
    y = df["y_true"].astype(int).values
    p = df["prediction_label"].astype(int).values

    out = {
        "n": len(df),
        "accuracy": float(accuracy_score(y, p)),
        "precision": float(precision_score(y, p, zero_division=0)),
        "recall": float(recall_score(y, p, zero_division=0)),
        "f1": float(f1_score(y, p, zero_division=0)),
        "confusion_matrix": confusion_matrix(y, p, labels=[0,1]).tolist(),
    }

    if "prediction_proba" in df.columns and df["prediction_proba"].notna().any():
        proba = df["prediction_proba"].astype(float).values
        try:
            out["roc_auc"] = float(roc_auc_score(y, proba))
        except Exception:
            pass

    return out


def significance_test_correct_vs_incorrect(A: pd.DataFrame, B: pd.DataFrame):
    A_correct = int((A["y_true"].astype(int) == A["prediction_label"].astype(int)).sum())
    B_correct = int((B["y_true"].astype(int) == B["prediction_label"].astype(int)).sum())

    cont = np.array([
        [A_correct, len(A) - A_correct],
        [B_correct, len(B) - B_correct],
    ])

    # если есть нули — берём Fisher (устойчив к малым частотам)
    if (cont == 0).any():
        _, p_value = fisher_exact(cont)
        test = "Fisher exact"
    else:
        _, p_value, _, _ = chi2_contingency(cont)
        test = "Chi-square"

    return {"test": test, "p_value": float(p_value), "contingency": cont.tolist()}


# ----------------------------
# Streamlit UI
# ----------------------------
st.set_page_config(page_title="MLOps Control Panel", layout="wide")
ensure_dirs()

st.title("MLOps Control Panel (dataset → drift → traffic → analysis)")

with st.sidebar:
    st.header("Connections")
    base_url = st.text_input("Flask base URL", value=DEFAULT_BASE_URL)
    st.caption("Ожидаются роуты: /predict, /config, /config/traffic, /reload_models, /sample (опционально).")

    st.header("Classification setup")
    classes_str = st.text_input("Classes (2 comma-separated)", value="versicolor,virginica")
    positive_class = st.text_input("Positive class (label=1)", value="virginica")
    classes = tuple([x.strip() for x in classes_str.split(",") if x.strip()])
    if len(classes) != 2:
        st.warning("Classes должны содержать ровно 2 класса.")

    st.header("Traffic")
    b_traffic = st.slider("B traffic share (Staging)", 0.0, 1.0, 0.3, 0.05)

    st.header("Request generator")
    n_requests = st.number_input("N requests", min_value=1, max_value=100000, value=1000, step=100)
    shuffle_rows = st.checkbox("Shuffle rows", value=True)
    user_id_start = st.number_input("user_id start", min_value=0, value=100000, step=1000)

    st.header("Drift params")
    shift_pl = st.number_input("shift_petal_length", value=0.25, step=0.05)
    scale_pw = st.number_input("scale_petal_width", value=1.10, step=0.05)
    noise_sw = st.number_input("noise_sepal_width", value=0.03, step=0.01)

col1, col2 = st.columns(2, gap="large")

with col1:
    st.subheader("Step 1 — Load/Create datasets")

    uploaded = st.file_uploader("Upload iris_extended.csv (optional)", type=["csv"])
    if uploaded is not None:
        df_up = pd.read_csv(uploaded)
        df_up.to_csv(IRIS_EXTENDED_CSV, index=False)
        st.success(f"Saved uploaded iris_extended to {IRIS_EXTENDED_CSV} (rows={len(df_up)})")

    if st.button("Create baseline Iris train.csv + current.csv (NO drift)", type="primary"):
        if len(classes) != 2 or positive_class not in classes:
            st.error("Проверьте classes и positive_class.")
        else:
            train_df, current_df = make_baseline_iris(
                train_path=TRAIN_CSV,
                current_path=CURRENT_CSV,
                classes=classes,
                positive_class=positive_class,
                test_size=0.3,
                random_state=42
            )
            st.success("Baseline files created.")
            st.write("train.csv target mean:", float(train_df["target"].mean()))
            st.write("current.csv target mean:", float(current_df["target"].mean()))
            st.dataframe(train_df.head(10))

    st.write("---")
    if st.button("Replace ONLY current.csv from iris_extended.csv (NO drift)"):
        if not os.path.exists(IRIS_EXTENDED_CSV):
            st.error(f"File not found: {IRIS_EXTENDED_CSV}. Upload it first.")
        elif len(classes) != 2 or positive_class not in classes:
            st.error("Проверьте classes и positive_class.")
        else:
            df_cur = make_current_from_iris_extended(
                extended_csv=IRIS_EXTENDED_CSV,
                out_current=CURRENT_CSV,
                classes=classes,
                positive_class=positive_class,
                n=None,
                random_state=42
            )
            st.success(f"current.csv replaced from iris_extended.csv (rows={len(df_cur)})")
            st.write("current.csv target mean:", float(df_cur["target"].mean()))
            st.dataframe(df_cur.head(10))

    st.write("---")
    st.subheader("Step 2 — Apply drift to current.csv")
    if st.button("Apply drift to current.csv"):
        if not os.path.exists(CURRENT_CSV):
            st.error(f"File not found: {CURRENT_CSV}")
        else:
            before, after = apply_drift_to_current(
                path=CURRENT_CSV,
                shift_petal_length=float(shift_pl),
                scale_petal_width=float(scale_pw),
                noise_sepal_width=float(noise_sw),
                seed=123
            )
            st.success("Drift applied to current.csv")
            st.write("Before mean:", before[FEATURES].mean().to_dict())
            st.write("After mean:", after[FEATURES].mean().to_dict())
            st.dataframe(after.head(10))

with col2:
    st.subheader("Step 3 — Send traffic to Flask A/B")

    cols_btn = st.columns(2)
    with cols_btn[0]:
        if st.button("Set B traffic"):
            try:
                j = flask_set_b_traffic(base_url, float(b_traffic))
                st.success("Traffic updated")
                st.json(j)
            except Exception as e:
                st.error(f"Failed: {e}")

    with cols_btn[1]:
        if st.button("Reload models"):
            try:
                j = flask_reload_models(base_url)
                st.success("Models reloaded")
                st.json(j)
            except Exception as e:
                st.error(f"Failed: {e}")

    st.write("---")
    if st.button("Send N requests from current.csv → /predict", type="primary"):
        if not os.path.exists(CURRENT_CSV):
            st.error(f"File not found: {CURRENT_CSV}")
        else:
            try:
                res = send_requests_from_current(
                    base_url=base_url,
                    current_csv=CURRENT_CSV,
                    n=int(n_requests),
                    shuffle=bool(shuffle_rows),
                    user_id_start=int(user_id_start),
                )
                st.success("Requests sent")
                st.json(res)
                st.info(f"Log file path: {AB_LOG_CSV} (exists={os.path.exists(AB_LOG_CSV)})")
            except Exception as e:
                st.error(f"Failed: {e}")

    st.write("---")
    st.subheader("Step 4 — Analyze A/B logs")

    if st.button("Analyze logs (metrics + p-value + confusion matrices)"):
        if not os.path.exists(AB_LOG_CSV):
            st.error(f"Log file not found: {AB_LOG_CSV}. Send requests first.")
        else:
            ab = pd.read_csv(AB_LOG_CSV)
            ab = ab.dropna(subset=["variant", "y_true", "prediction_label"])
            ab["y_true"] = ab["y_true"].astype(int)
            ab["prediction_label"] = ab["prediction_label"].astype(int)

            st.write("Total rows:", len(ab))
            st.write("Variant counts:")
            st.dataframe(ab["variant"].value_counts().to_frame("count"))

            A = ab[ab["variant"] == "A"].copy()
            B = ab[ab["variant"] == "B"].copy()

            mA = metrics_block(A) if len(A) else {"n": 0}
            mB = metrics_block(B) if len(B) else {"n": 0}

            st.markdown("### Metrics")
            st.write("A (Production):", mA)
            st.write("B (Staging):", mB)

            st.markdown("### Confusion matrices (0=neg, 1=pos)")
            if len(A):
                plot_confusion(A["y_true"], A["prediction_label"], title="A (Production)",
                               labels=(f"{classes[0]} (0)", f"{positive_class} (1)"))
            if len(B):
                plot_confusion(B["y_true"], B["prediction_label"], title="B (Staging)",
                               labels=(f"{classes[0]} (0)", f"{positive_class} (1)"))

            st.markdown("### Significance test (correct vs incorrect)")
            if len(A) and len(B):
                sig = significance_test_correct_vs_incorrect(A, B)
                st.write(sig)
                # простое правило принятия решения
                if sig["p_value"] < 0.05 and mB.get("accuracy", 0) >= mA.get("accuracy", 0):
                    st.success("Decision: B statistically not worse/better than A → can promote B to Production")
                else:
                    st.warning("Decision: not enough evidence to promote B (or B worse / not significant)")
            else:
                st.warning("Need both A and B samples to run significance test.")

    st.write("---")
    if st.button("Clear A/B log file (delete logs/ab_requests.csv)"):
        if os.path.exists(AB_LOG_CSV):
            os.remove(AB_LOG_CSV)
            st.success(f"Deleted {AB_LOG_CSV}")
        else:
            st.info("No log file to delete.")