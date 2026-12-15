import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42


def skor(model, X, y):
    pred = model.predict(X)
    out = {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
    }
    out["AUC"] = (roc_auc_score(y, model.predict_proba(X)[:, 1])
                  if y.nunique() > 1 else float("nan"))
    return out


def kandidat():
    return {
        "Logistic Regression": (
            Pipeline([("scale", StandardScaler()),
                      ("clf", LogisticRegression(max_iter=1000, random_state=SEED))]),
            {"clf__C": [0.01, 0.1, 1, 10],
             "clf__class_weight": [None, "balanced"]},
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=SEED, n_jobs=-1),
            {"n_estimators": [100, 300],
             "max_depth": [3, 5, 8],
             "min_samples_leaf": [10, 20, 50],
             "class_weight": [None, "balanced"]},
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(random_state=SEED),
            {"n_estimators": [50, 100, 200],
             "learning_rate": [0.01, 0.05],
             "max_depth": [2, 3],
             "min_samples_leaf": [20, 50],
             "subsample": [0.7, 0.8]},
        ),
    }


def latih_semua(X_tr, X_va, X_te, y_tr, y_va, y_te):
    X_tv = pd.concat([X_tr, X_va])
    y_tv = pd.concat([y_tr, y_va])
    hasil = {}

    # Baseline: selalu menebak kelas mayoritas
    base_tr = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    base_tv = DummyClassifier(strategy="most_frequent").fit(X_tv, y_tv)
    hasil["Baseline"] = {
        "train": skor(base_tr, X_tr, y_tr),
        "val": skor(base_tr, X_va, y_va),
        "test": skor(base_tv, X_te, y_te),
    }

    cv = TimeSeriesSplit(n_splits=5)
    for nama, (est, grid) in kandidat().items():
        # Pilih setting hanya dengan data train
        gs = GridSearchCV(est, grid, cv=cv, scoring="f1", n_jobs=-1).fit(X_tr, y_tr)
        m_tr = gs.best_estimator_
        # Latih ulang dengan train + validasi, lalu test sekali saja
        m_tv = clone(m_tr).fit(X_tv, y_tv)
        hasil[nama] = {
            "params": gs.best_params_,
            "train": skor(m_tr, X_tr, y_tr),
            "val": skor(m_tr, X_va, y_va),
            "test": skor(m_tv, X_te, y_te),
            "model": m_tv,
        }

    # Pemenang dipilih dari validasi, bukan dari test
    kandidat_nama = [n for n in hasil if n != "Baseline"]
    terpilih = max(kandidat_nama, key=lambda n: hasil[n]["val"]["F1"])
    return hasil, terpilih


def tabel(hasil):
    rows = []
    for nama, r in hasil.items():
        rows.append({
            "Model": nama,
            "Akurasi Train": r["train"]["Accuracy"],
            "Akurasi Val": r["val"]["Accuracy"],
            "F1 Val": r["val"]["F1"],
            "Gap Train-Val": r["train"]["Accuracy"] - r["val"]["Accuracy"],
            "Akurasi Test": r["test"]["Accuracy"],
            "Precision Test": r["test"]["Precision"],
            "Recall Test": r["test"]["Recall"],
            "F1 Test": r["test"]["F1"],
            "AUC Test": r["test"]["AUC"],
        })
    return pd.DataFrame(rows).set_index("Model")