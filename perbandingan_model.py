import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (RocCurveDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score)

from logregHujan import load_and_split

DATA_PATH = "data/open-meteo-6.22S106.78E15m.csv"
MODEL_FILES = {
    "Baseline": "model_baseline.joblib",
    "Logistic Regression": "model_logreg.joblib",
    "Random Forest": "model_rf.joblib",
    "Gradient Boosting": "model_gb.joblib",
}


def load_models():
    hilang = [f for f in MODEL_FILES.values() if not os.path.exists(f)]
    if hilang:
        sys.exit(f"File model belum ada: {hilang}\n"
                 "Jalankan dulu logregHujan.py, randomForestHujan.py, gradientBoostingHujan.py")
    return {nama: joblib.load(f) for nama, f in MODEL_FILES.items()}


def hitung_metrik(model, X_te, y_te):
    pred = model.predict(X_te)
    proba = model.predict_proba(X_te)[:, 1]
    return {
        "Accuracy": accuracy_score(y_te, pred),
        "Precision": precision_score(y_te, pred, zero_division=0),
        "Recall": recall_score(y_te, pred, zero_division=0),
        "F1": f1_score(y_te, pred, zero_division=0),
        "AUC": roc_auc_score(y_te, proba) if y_te.nunique() > 1 else float("nan"),
    }


def tabel_perbandingan(models, X_te, y_te):
    return pd.DataFrame({n: hitung_metrik(m, X_te, y_te) for n, m in models.items()}).T


def main(path):
    _, X_te, _, y_te = load_and_split(path)
    models = load_models()

    hasil = tabel_perbandingan(models, X_te, y_te)
    print("=== Perbandingan Model (data test) ===")
    print(hasil.round(4).to_string())
    hasil.to_csv("hasil_evaluasi.csv")

    # Versi persen, siap dipindah ke tabel laporan
    persen = hasil.copy()
    for k in ["Accuracy", "Precision", "Recall", "F1"]:
        persen[k] = (persen[k] * 100).round(2)
    persen["AUC"] = persen["AUC"].round(3)
    print("\n=== Format laporan (%) ===")
    print(persen.to_string())

    # Kurva ROC
    if y_te.nunique() > 1:
        fig, ax = plt.subplots(figsize=(6, 5))
        for n in ["Logistic Regression", "Random Forest", "Gradient Boosting"]:
            RocCurveDisplay.from_estimator(models[n], X_te, y_te, name=n, ax=ax)
        ax.plot([0, 1], [0, 1], "k--", label="Acak")
        ax.legend()
        plt.tight_layout()
        plt.savefig("roc_curve.png", dpi=150)
        plt.close()
    print("\nTersimpan: hasil_evaluasi.csv, roc_curve.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DATA_PATH)
