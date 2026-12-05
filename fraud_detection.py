"""Credit card fraud detection on the ULB/Kaggle dataset.

Steps: inspect imbalance -> handle it (class weights / SMOTE) -> train
Logistic Regression, Random Forest, XGBoost -> evaluate with Precision,
Recall, F1, PR-AUC -> tune the decision threshold on a validation set.
"""
from pathlib import Path
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import make_pipeline as make_imb_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, f1_score, fbeta_score,
                             precision_recall_curve, precision_score,
                             recall_score, confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 42
BETA = 2  # F2: recall counts twice as much as precision (missed fraud costs more)
DATA = Path("data/creditcard.csv")
# Public mirror of the Kaggle file (same 284,807 rows).
URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
OUT = Path("results")


def load():
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        print(f"Downloading dataset to {DATA} ...")
        urllib.request.urlretrieve(URL, DATA)
    return pd.read_csv(DATA)


def metrics(y, prob, thr):
    pred = (prob >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"threshold": round(thr, 4),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred),
            "f1": f1_score(y, pred),
            f"f{BETA}": fbeta_score(y, pred, beta=BETA),
            "pr_auc": average_precision_score(y, prob),
            "TP": tp, "FP": fp, "FN": fn}


def best_threshold(y, prob, beta=BETA):
    """Threshold that maximises F-beta on the given (validation) data."""
    p, r, t = precision_recall_curve(y, prob)
    p, r = p[:-1], r[:-1]
    fbeta = (1 + beta**2) * p * r / np.maximum(beta**2 * p + r, 1e-12)
    return float(t[np.argmax(fbeta)])


def main():
    OUT.mkdir(exist_ok=True)
    df = load()

    # 1. How imbalanced is it?
    counts = df["Class"].value_counts()
    print(f"Transactions: {len(df):,}  Fraud: {counts[1]:,}  "
          f"Normal: {counts[0]:,}  Fraud share: {counts[1] / len(df):.4%}")

    X, y = df.drop(columns="Class"), df["Class"]
    # 60/20/20 stratified split. Thresholds are tuned on validation only,
    # so the test set stays untouched for the final numbers.
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=SEED)
    X_val, X_te, y_val, y_te = train_test_split(
        X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=SEED)

    # 2-3. Imbalance handling + models
    neg_pos = (y_tr == 0).sum() / (y_tr == 1).sum()
    models = {
        "LogReg (class_weight)": make_pipeline(
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=2000)),
        "LogReg (SMOTE)": make_imb_pipeline(
            StandardScaler(), SMOTE(random_state=SEED),
            LogisticRegression(max_iter=2000)),
        "RandomForest (class_weight)": RandomForestClassifier(
            n_estimators=300, class_weight="balanced_subsample",
            min_samples_leaf=2, n_jobs=-1, random_state=SEED),
        "XGBoost (scale_pos_weight)": XGBClassifier(
            n_estimators=400, learning_rate=0.05, max_depth=6,
            scale_pos_weight=neg_pos, eval_metric="aucpr",
            n_jobs=-1, random_state=SEED),
    }

    rows, curves = [], {}
    for name, model in models.items():
        print(f"Training {name} ...")
        model.fit(X_tr, y_tr)
        p_val = model.predict_proba(X_val)[:, 1]
        p_te = model.predict_proba(X_te)[:, 1]

        # 4. Default threshold 0.5
        rows.append({"model": name, "setting": "default 0.5",
                     **metrics(y_te, p_te, 0.5)})
        # 5. Tuned threshold: chosen on validation, reported on test
        thr = best_threshold(y_val, p_val)
        rows.append({"model": name, "setting": f"tuned (max F{BETA} on val)",
                     **metrics(y_te, p_te, thr)})
        curves[name] = (p_te, thr)

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "metrics.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(res.to_string(index=False))

    # Plot: PR curves on the test set
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, (p_te, _) in curves.items():
        pr, rc, _ = precision_recall_curve(y_te, p_te)
        ax.plot(rc, pr, label=f"{name} (AP={average_precision_score(y_te, p_te):.3f})")
    ax.axhline(y_te.mean(), ls="--", c="grey", label="random baseline")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curves (test set)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "pr_curves.png", dpi=120)

    # Plot: precision/recall vs threshold for the best model by PR-AUC
    best = res.loc[res["pr_auc"].idxmax(), "model"]
    p_te, thr = curves[best]
    pr, rc, t = precision_recall_curve(y_te, p_te)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(t, pr[:-1], label="Precision")
    ax.plot(t, rc[:-1], label="Recall")
    ax.axvline(0.5, ls="--", c="grey", label="default 0.5")
    ax.axvline(thr, ls="--", c="red", label=f"tuned {thr:.3f}")
    ax.set(xlabel="Decision threshold", ylabel="Score", title=f"Threshold trade-off: {best}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "threshold_tradeoff.png", dpi=120)
    print(f"Saved results to {OUT}/")


if __name__ == "__main__":
    main()
