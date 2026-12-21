import sys
import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,f1_score, roc_auc_score, confusion_matrix)


PREDICT_NEXT_DAY = False   
RAIN_MM = 1.0             
TRAIN_FRAC = 0.8         
SEED = 42


def load_and_split(path):
    df = pd.read_csv(path, skiprows=3, encoding="utf-8")    
    df.columns = ["Tanggal", "Tavg", "RH_avg", "RR"]
    df["Tanggal"] = pd.to_datetime(df["Tanggal"])
    df = df.sort_values("Tanggal").drop_duplicates("Tanggal").dropna()
    df = df[df["RH_avg"].between(0, 100) & (df["RR"] >= 0) & df["Tavg"].between(-5, 45)]
    df = df.reset_index(drop=True)

    if PREDICT_NEXT_DAY:
        rain = df["RR"].shift(-1)
        df = df.iloc[:-1].copy()                
        df["label"] = (rain.iloc[:-1] >= RAIN_MM).astype(int)
    else:
        df["label"] = (df["RR"] >= RAIN_MM).astype(int)

    X, y = df[["Tavg", "RH_avg"]], df["label"]
    cut = int(len(df) * TRAIN_FRAC)
    return X.iloc[:cut], X.iloc[cut:], y.iloc[:cut], y.iloc[cut:]


def report(name, model, X_te, y_te):
    pred = model.predict(X_te)
    print(f"\n== {name} ==")
    print("Accuracy :", round(accuracy_score(y_te, pred), 4))
    print("Precision:", round(precision_score(y_te, pred, zero_division=0), 4))
    print("Recall   :", round(recall_score(y_te, pred, zero_division=0), 4))
    print("F1       :", round(f1_score(y_te, pred, zero_division=0), 4))
    if y_te.nunique() > 1:
        print("AUC      :", round(roc_auc_score(y_te, model.predict_proba(X_te)[:, 1]), 4))
    print("Confusion matrix [[TN FP] [FN TP]]:\n", confusion_matrix(y_te, pred))


def main(path):
    X_tr, X_te, y_tr, y_te = load_and_split(path)
    mode = "hujan BESOK" if PREDICT_NEXT_DAY else "hujan HARI INI"
    print(f"Label: {mode}, ambang {RAIN_MM} mm")
    print(f"Train: {len(X_tr)} hari | Test: {len(X_te)} hari | proporsi hujan train: {y_tr.mean():.2%}")

    # 1) Naive baseline
    base = DummyClassifier(strategy="most_frequent").fit(X_tr, y_tr)
    report("Baseline (kelas mayoritas)", base, X_te, y_te)

    # 2) Logistic Regression 
    pipe = Pipeline([("scale", StandardScaler()),
                     ("clf", LogisticRegression(max_iter=1000, random_state=SEED))])
    grid = {"clf__C": [0.01, 0.1, 1, 10, 100], "clf__class_weight": [None, "balanced"]}
    gs = GridSearchCV(pipe, grid, cv=TimeSeriesSplit(n_splits=5), scoring="f1", n_jobs=-1)
    gs.fit(X_tr, y_tr)
    print("\nParameter terbaik:", gs.best_params_)
    report("Logistic Regression", gs.best_estimator_, X_te, y_te)

   
    joblib.dump(base, "model_baseline.joblib")
    joblib.dump(gs.best_estimator_, "model_logreg.joblib")
    print("\nTersimpan: model_baseline.joblib, model_logreg.joblib")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/open-meteo-6.22S106.78E15m.csv")