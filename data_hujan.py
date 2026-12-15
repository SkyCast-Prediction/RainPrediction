import pandas as pd

RAIN_MM = 1.0
TRAIN_FRAC = 0.6
VAL_FRAC = 0.2   # sisanya 0.2 untuk test

# Mulai dengan dua fitur, lalu tambahkan satu per satu: "angin_maks", "cerah_jam"
FITUR = ["tavg", "rh"]


def bersihkan(path):
    df = pd.read_csv(path)
    df["tanggal"] = pd.to_datetime(df["tanggal"])
    df = df.sort_values("tanggal").drop_duplicates("tanggal")
    df = df.dropna(subset=FITUR + ["rr"])
    df = df[df["rh"].between(0, 100) & (df["rr"] >= 0) & df["tavg"].between(-5, 45)]
    df = df.reset_index(drop=True)

    # Label: apakah BESOK hujan (minimal 1 mm)
    df["label"] = (df["rr"].shift(-1) >= RAIN_MM).astype(int)
    df = df.iloc[:-1]  # hari terakhir tidak punya "besok"
    return df


def load_splits(path):
    df = bersihkan(path)
    n = len(df)
    a = int(n * TRAIN_FRAC)
    b = int(n * (TRAIN_FRAC + VAL_FRAC))
    X, y = df[FITUR], df["label"]
    return (X.iloc[:a], X.iloc[a:b], X.iloc[b:],
            y.iloc[:a], y.iloc[a:b], y.iloc[b:])