import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

try:
    from lightgbm import LGBMClassifier
except ImportError:
    LGBMClassifier = None

SEED = 42
NAMA_BASELINE = {"Baseline (Mayoritas)", "Baseline (Persistensi)"}


class EnsembleSoftVoting(BaseEstimator, ClassifierMixin):
    """
    Ensemble soft-voting berbobot dari beberapa model terkalibrasi yang sudah dilatih.
    Kompatibel dengan joblib.dump/load dan sklearn permutation_importance.
    """

    def __init__(self, estimators, weights=None):
        self.estimators = estimators
        self.weights = weights
        self.classes_ = np.array([0, 1])

    def _bobot_normal(self):
        if self.weights is None:
            w = np.ones(len(self.estimators), dtype=float)
        else:
            w = np.asarray(self.weights, dtype=float)
        total = w.sum()
        return w / total if total > 0 else np.ones(len(self.estimators), dtype=float) / len(self.estimators)

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X):
        w = self._bobot_normal()
        proba_pos = np.zeros(len(X), dtype=float)
        for weight, (_, est) in zip(w, self.estimators):
            proba_pos += weight * est.predict_proba(X)[:, 1]
        proba_pos = np.clip(proba_pos, 0.0, 1.0)
        return np.column_stack([1.0 - proba_pos, proba_pos])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def cari_ambang_optimal(y_true, proba, grid=None):
    """
    Cari ambang probabilitas optimal yang memaksimalkan F1 pada data validasi.
    Jika ada skor seri, pilih ambang yang paling dekat dengan 0.50.
    """
    if grid is None:
        grid = np.linspace(0.10, 0.90, 81)

    y_arr = np.asarray(y_true)
    p_arr = np.asarray(proba)

    ambang_terbaik = 0.50
    f1_terbaik = -1.0
    for ambang in grid:
        pred = (p_arr >= ambang).astype(int)
        nilai_f1 = f1_score(y_arr, pred, zero_division=0)
        if (nilai_f1 > f1_terbaik + 1e-12) or (
            abs(nilai_f1 - f1_terbaik) <= 1e-12
            and abs(ambang - 0.50) < abs(ambang_terbaik - 0.50)
        ):
            f1_terbaik = nilai_f1
            ambang_terbaik = float(ambang)
    return round(ambang_terbaik, 4)


def skor_dari_proba(y_true, proba, ambang=0.50):
    """Hitung metrik klasifikasi (termasuk NPV) dan Brier score pada ambang tertentu."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.clip(np.asarray(proba, dtype=float), 0.0, 1.0)
    pred = (p_arr >= ambang).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_arr, pred, labels=[0, 1]).ravel()
    npv = float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0

    out = {
        "Accuracy": float(accuracy_score(y_arr, pred)),
        "Precision": float(precision_score(y_arr, pred, zero_division=0)),
        "NPV": npv,
        "Recall": float(recall_score(y_arr, pred, zero_division=0)),
        "F1": float(f1_score(y_arr, pred, zero_division=0)),
        "Brier": float(brier_score_loss(y_arr, p_arr)),
        "Ambang": float(ambang),
    }
    out["AUC"] = (
        float(roc_auc_score(y_arr, p_arr))
        if len(np.unique(y_arr)) > 1
        else float("nan")
    )
    return out, pred


def skor(model, X, y, ambang=0.50):
    """Evaluasi estimator menggunakan predict_proba bila tersedia."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[:, 1]
    else:
        proba = model.predict(X).astype(float)
    metrik, _ = skor_dari_proba(y, proba, ambang=ambang)
    return metrik


def kunci_seleksi_val(metrik_val):
    """Kunci peringkat validasi: F1 dibulatkan 0.001, tie-break AUC lalu -Brier."""
    return (
        round(metrik_val["F1"], 3),
        metrik_val["AUC"],
        -metrik_val["Brier"],
    )


def kandidat(cepat=False):
    """
    Daftar model kandidat beserta ruang pencarian hiperparameter terkalibrasi.
    Memuat Logistic Regression, Random Forest, Gradient Boosting,
    HistGradientBoosting, serta XGBoost/LightGBM bila terpasang.
    """
    spesifikasi = [
        (
            "Logistic Regression",
            Pipeline([
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=SEED)),
            ]),
            {"clf__C": [0.1, 1.0]},
            {"clf__C": [0.01, 0.1, 1.0, 10.0]},
        ),
        (
            "Random Forest",
            RandomForestClassifier(random_state=SEED, n_jobs=-1),
            {
                "n_estimators": [100],
                "max_depth": [6, 10],
                "min_samples_leaf": [15],
            },
            {
                "n_estimators": [200],
                "max_depth": [5, 10, None],
                "min_samples_leaf": [10, 25],
            },
        ),
        (
            "Gradient Boosting",
            GradientBoostingClassifier(random_state=SEED),
            {
                "n_estimators": [80],
                "learning_rate": [0.05],
                "max_depth": [3],
                "min_samples_leaf": [25],
                "subsample": [0.8],
            },
            {
                "n_estimators": [100, 200],
                "learning_rate": [0.03, 0.08],
                "max_depth": [2, 3],
                "min_samples_leaf": [25],
                "subsample": [0.8],
            },
        ),
        (
            "HistGradientBoosting",
            HistGradientBoostingClassifier(random_state=SEED, early_stopping=False),
            {
                "max_iter": [100],
                "learning_rate": [0.05],
                "max_depth": [4],
                "min_samples_leaf": [25],
            },
            {
                "max_iter": [100, 200],
                "learning_rate": [0.03, 0.08],
                "max_depth": [3, 6],
                "min_samples_leaf": [20, 50],
                "l2_regularization": [0.0, 1.0],
            },
        ),
    ]

    if XGBClassifier is not None:
        spesifikasi.append((
            "XGBoost",
            XGBClassifier(
                random_state=SEED,
                eval_metric="logloss",
                n_jobs=-1,
                tree_method="hist",
            ),
            {
                "n_estimators": [120],
                "learning_rate": [0.05],
                "max_depth": [4],
                "min_child_weight": [15],
                "subsample": [0.8],
                "colsample_bytree": [0.8],
            },
            {
                "n_estimators": [150, 250],
                "learning_rate": [0.03, 0.08],
                "max_depth": [3, 5],
                "min_child_weight": [15],
                "subsample": [0.8],
                "colsample_bytree": [0.8],
                "reg_lambda": [2.0],
            },
        ))

    if LGBMClassifier is not None:
        spesifikasi.append((
            "LightGBM",
            LGBMClassifier(random_state=SEED, n_jobs=-1, verbose=-1),
            {
                "n_estimators": [120],
                "learning_rate": [0.05],
                "num_leaves": [31],
                "min_child_samples": [25],
                "subsample": [0.8],
            },
            {
                "n_estimators": [150, 250],
                "learning_rate": [0.03, 0.08],
                "num_leaves": [15, 31],
                "min_child_samples": [25],
                "subsample": [0.8],
                "colsample_bytree": [0.8],
            },
        ))

    return {
        nama: (est, grid_cepat if cepat else grid_penuh)
        for nama, est, grid_cepat, grid_penuh in spesifikasi
    }


def evaluasi_baseline(
    X_tr, X_va, X_te, y_tr, y_va, y_te,
    persist_tr=None, persist_va=None, persist_te=None,
):
    """Hitung baseline kelas mayoritas, dan persistensi bila seri hujan_hari_ini diberikan."""
    X_tv = pd.concat([X_tr, X_va])
    y_tv = pd.concat([y_tr, y_va])
    out = {}

    base_tr = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    base_tv = DummyClassifier(strategy="most_frequent").fit(X_tv, y_tv)
    m_tr, _ = skor_dari_proba(y_tr, base_tr.predict_proba(X_tr)[:, 1], ambang=0.50)
    m_va, _ = skor_dari_proba(y_va, base_tr.predict_proba(X_va)[:, 1], ambang=0.50)
    proba_te_maj = base_tv.predict_proba(X_te)[:, 1]
    m_te, pred_te_maj = skor_dari_proba(y_te, proba_te_maj, ambang=0.50)
    out["Baseline (Mayoritas)"] = {
        "params": {},
        "ambang": 0.50,
        "terkalibrasi": False,
        "train": m_tr,
        "val": m_va,
        "val_05": m_va,
        "test": m_te,
        "test_05": m_te,
        "proba_te": proba_te_maj,
        "pred_te": pred_te_maj,
    }

    if persist_tr is not None and persist_va is not None and persist_te is not None:
        p_tr = np.asarray(persist_tr, dtype=float)
        p_va = np.asarray(persist_va, dtype=float)
        p_te = np.asarray(persist_te, dtype=float)
        mp_tr, _ = skor_dari_proba(y_tr, p_tr, ambang=0.50)
        mp_va, _ = skor_dari_proba(y_va, p_va, ambang=0.50)
        mp_te, pred_te_per = skor_dari_proba(y_te, p_te, ambang=0.50)
        out["Baseline (Persistensi)"] = {
            "params": {},
            "ambang": 0.50,
            "terkalibrasi": False,
            "train": mp_tr,
            "val": mp_va,
            "val_05": mp_va,
            "test": mp_te,
            "test_05": mp_te,
            "proba_te": p_te,
            "pred_te": pred_te_per,
        }
    return out


def _kalibrasi_model(est, X_fit, y_fit, fraksi_kal=0.15):
    """
    Kalibrasi probabilitas (Platt sigmoid) secara kronologis tanpa rata-rata fold usang:
    latih estimator dasar pada 85% awal jendela latih, lalu kalibrasi probabilitas pada
    15% ekor terbaru (cv='prefit') agar selaras dengan rezim iklim terkini.
    """
    n = len(X_fit)
    potong = int(n * (1.0 - fraksi_kal))
    if potong < 50 or (n - potong) < 30 or pd.Series(y_fit).iloc[potong:].nunique() < 2:
        return clone(est).fit(X_fit, y_fit)

    base = clone(est).fit(X_fit.iloc[:potong], y_fit.iloc[:potong])
    cal = CalibratedClassifierCV(base, method="sigmoid", cv="prefit")
    cal.fit(X_fit.iloc[potong:], y_fit.iloc[potong:])
    return cal


def latih_semua(
    X_tr, X_va, X_te, y_tr, y_va, y_te,
    persist_tr=None, persist_va=None, persist_te=None,
    cepat=False,
    aktifkan_kalibrasi=True,
    aktifkan_ensemble=True,
):
    """
    Latih seluruh baseline, kandidat model terkalibrasi, dan Ensemble Soft-Voting:
    1. Tuning hiperparameter di X_tr dengan TimeSeriesSplit (metrik ROC-AUC).
    2. Kalibrasi probabilitas sigmoid kronologis di X_tr; pilih versi terkalibrasi
       bila Brier validasi membaik/setara.
    3. Optimasi ambang klasifikasi di X_va untuk memaksimalkan F1.
    4. Bangun Ensemble Soft-Voting dari 3 model terbaik (AUC validasi tertinggi).
    5. Latih ulang pada X_tr + X_va, lalu uji sekali saja di X_te memakai ambang validasi.
    """
    X_tv = pd.concat([X_tr, X_va])
    y_tv = pd.concat([y_tr, y_va])
    hasil = evaluasi_baseline(
        X_tr, X_va, X_te, y_tr, y_va, y_te,
        persist_tr=persist_tr,
        persist_va=persist_va,
        persist_te=persist_te,
    )

    cv = TimeSeriesSplit(n_splits=5)
    model_tr_terpilih = {}
    kandidat_dasar = []

    for nama, (est, grid) in kandidat(cepat=cepat).items():
        # 1. Tuning hiperparameter hanya di data train (ROC-AUC)
        gs = GridSearchCV(
            est, grid, cv=cv, scoring="roc_auc", n_jobs=-1
        ).fit(X_tr, y_tr)
        m_tr_raw = gs.best_estimator_

        # 2. Kalibrasi probabilitas kronologis (ekor 15% X_tr, pilih lewat Brier di X_va)
        proba_va_raw = m_tr_raw.predict_proba(X_va)[:, 1]
        brier_va_raw = float(brier_score_loss(y_va, np.clip(proba_va_raw, 0.0, 1.0)))

        pakai_kal = False
        m_tr_final = m_tr_raw
        proba_va = proba_va_raw

        if aktifkan_kalibrasi:
            try:
                m_tr_cal = _kalibrasi_model(m_tr_raw, X_tr, y_tr, fraksi_kal=0.15)
                proba_va_cal = m_tr_cal.predict_proba(X_va)[:, 1]
                brier_va_cal = float(brier_score_loss(y_va, np.clip(proba_va_cal, 0.0, 1.0)))
                if brier_va_cal < brier_va_raw - 0.0003:
                    pakai_kal = True
                    m_tr_final = m_tr_cal
                    proba_va = proba_va_cal
            except Exception:
                pakai_kal = False

        # 3. Optimasi ambang klasifikasi khusus pada data validasi (target F1)
        proba_tr = m_tr_final.predict_proba(X_tr)[:, 1]
        ambang_opt = cari_ambang_optimal(y_va, proba_va)

        m_train, _ = skor_dari_proba(y_tr, proba_tr, ambang=ambang_opt)
        m_val, _ = skor_dari_proba(y_va, proba_va, ambang=ambang_opt)
        m_val_05, _ = skor_dari_proba(y_va, proba_va, ambang=0.50)

        # 4. Latih ulang pada train + val, lalu evaluasi sekali saja di test
        if pakai_kal:
            m_tv = _kalibrasi_model(m_tr_raw, X_tv, y_tv, fraksi_kal=0.15)
        else:
            m_tv = clone(m_tr_raw).fit(X_tv, y_tv)

        proba_te = m_tv.predict_proba(X_te)[:, 1]
        m_test, pred_te = skor_dari_proba(y_te, proba_te, ambang=ambang_opt)
        m_test_05, _ = skor_dari_proba(y_te, proba_te, ambang=0.50)

        model_tr_terpilih[nama] = m_tr_final
        kandidat_dasar.append(nama)
        hasil[nama] = {
            "params": gs.best_params_,
            "cv_auc": float(gs.best_score_),
            "ambang": ambang_opt,
            "terkalibrasi": pakai_kal,
            "brier_va_raw": brier_va_raw,
            "train": m_train,
            "val": m_val,
            "val_05": m_val_05,
            "test": m_test,
            "test_05": m_test_05,
            "model": m_tv,
            "model_tr": m_tr_final,
            "proba_te": proba_te,
            "pred_te": pred_te,
        }

    # 5. Soft-Voting Ensemble dari 3 model dasar terbaik (berdasarkan AUC validasi)
    if aktifkan_ensemble and len(kandidat_dasar) >= 3:
        top3 = sorted(
            kandidat_dasar,
            key=lambda n: (hasil[n]["val"]["AUC"], -hasil[n]["val"]["Brier"]),
            reverse=True,
        )[:3]
        bobot = [max(hasil[n]["val"]["AUC"] - 0.5, 0.01) for n in top3]
        total_b = sum(bobot)
        bobot_norm = [round(b / total_b, 4) for b in bobot]

        ens_tr = EnsembleSoftVoting(
            [(n, model_tr_terpilih[n]) for n in top3],
            weights=bobot_norm,
        )
        proba_tr_e = ens_tr.predict_proba(X_tr)[:, 1]
        proba_va_e = ens_tr.predict_proba(X_va)[:, 1]
        ambang_e = cari_ambang_optimal(y_va, proba_va_e)

        m_train_e, _ = skor_dari_proba(y_tr, proba_tr_e, ambang=ambang_e)
        m_val_e, _ = skor_dari_proba(y_va, proba_va_e, ambang=ambang_e)
        m_val_e_05, _ = skor_dari_proba(y_va, proba_va_e, ambang=0.50)

        ens_tv = EnsembleSoftVoting(
            [(n, hasil[n]["model"]) for n in top3],
            weights=bobot_norm,
        )
        proba_te_e = ens_tv.predict_proba(X_te)[:, 1]
        m_test_e, pred_te_e = skor_dari_proba(y_te, proba_te_e, ambang=ambang_e)
        m_test_e_05, _ = skor_dari_proba(y_te, proba_te_e, ambang=0.50)

        hasil["Ensemble Soft-Voting"] = {
            "params": {"anggota": top3, "bobot": bobot_norm},
            "cv_auc": float(np.mean([hasil[n]["cv_auc"] for n in top3])),
            "ambang": ambang_e,
            "terkalibrasi": all(hasil[n]["terkalibrasi"] for n in top3),
            "train": m_train_e,
            "val": m_val_e,
            "val_05": m_val_e_05,
            "test": m_test_e,
            "test_05": m_test_e_05,
            "model": ens_tv,
            "model_tr": ens_tr,
            "proba_te": proba_te_e,
            "pred_te": pred_te_e,
        }

    # Pilih pemenang tahap murni dari validasi:
    # F1 optimal (dibulatkan ke 0.001 agar near-tie dimenangkan oleh AUC & kalibrasi Brier lebih baik)
    kandidat_nama = [n for n in hasil if n not in NAMA_BASELINE]
    terpilih = max(kandidat_nama, key=lambda n: kunci_seleksi_val(hasil[n]["val"]))
    return hasil, terpilih


def hitung_kepentingan_fitur(model, X_te, y_te, n_repeats=10):
    """Hitung permutation importance berbasis penurunan ROC-AUC pada data test."""
    imp = permutation_importance(
        model,
        X_te,
        y_te,
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=SEED,
        n_jobs=-1,
    )
    df_imp = pd.DataFrame({
        "fitur": list(X_te.columns),
        "kepentingan_mean": imp.importances_mean,
        "kepentingan_std": imp.importances_std,
    }).sort_values("kepentingan_mean", ascending=False).reset_index(drop=True)
    return df_imp


def tabel(hasil):
    """Konversi dict hasil evaluasi satu tahap menjadi DataFrame ringkas."""
    rows = []
    for nama, r in hasil.items():
        rows.append({
            "Model": nama,
            "Kalibrasi": "Ya" if r.get("terkalibrasi") else "Tidak",
            "Ambang Val": r["ambang"],
            "Akurasi Train": r["train"]["Accuracy"],
            "Akurasi Val": r["val"]["Accuracy"],
            "F1 Val": r["val"]["F1"],
            "AUC Val": r["val"]["AUC"],
            "Brier Val": r["val"]["Brier"],
            "Gap Train-Val": r["train"]["Accuracy"] - r["val"]["Accuracy"],
            "Akurasi Test": r["test"]["Accuracy"],
            "Precision Test": r["test"]["Precision"],
            "NPV Test": r["test"]["NPV"],
            "Recall Test": r["test"]["Recall"],
            "F1 Test": r["test"]["F1"],
            "F1 Test (0.5)": r["test_05"]["F1"],
            "AUC Test": r["test"]["AUC"],
            "Brier Test": r["test"]["Brier"],
        })
    return pd.DataFrame(rows).set_index("Model")
