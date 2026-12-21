import sys
import joblib
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit

# Pakai preprocessing & split yang sama dengan logregHujan.py (nomor 1 & 2)
from logregHujan import SEED, load_and_split, report

DATA_PATH = "data/open-meteo-6.22S106.78E15m.csv"


def main(path):
    X_tr, X_te, y_tr, y_te = load_and_split(path)
    print(f"Train: {len(X_tr)} hari | Test: {len(X_te)} hari")

    grid = {
        "n_estimators": [100, 200],
        "learning_rate": [0.01, 0.05, 0.1],
        "max_depth": [2, 3],
        "subsample": [0.8, 1.0],
    }
    gs = GridSearchCV(GradientBoostingClassifier(random_state=SEED),
                      grid, cv=TimeSeriesSplit(n_splits=5), scoring="f1", n_jobs=-1)
    gs.fit(X_tr, y_tr)
    print("\nParameter terbaik:", gs.best_params_)
    report("Gradient Boosting", gs.best_estimator_, X_te, y_te)

    joblib.dump(gs.best_estimator_, "model_gb.joblib")
    print("\nTersimpan: model_gb.joblib")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DATA_PATH)
