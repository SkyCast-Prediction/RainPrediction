from dataclasses import dataclass

import numpy as np
import pandas as pd

from konfig import KOLOM_DASAR, KOLOM_METEO

RAIN_MM = 1.0
TRAIN_FRAC = 0.6
VAL_FRAC = 0.2   # sisanya 0.2 untuk test

# Daftar fitur dasar dan hasil rekayasa temporal (S1-S5)
FITUR_S1 = ["tavg", "rh"]
FITUR_S2 = FITUR_S1 + ["angin_maks"]
FITUR_S3 = FITUR_S2 + ["cerah_jam"]
FITUR_S4 = FITUR_S3 + ["rr", "hujan_hari_ini"]

FITUR_TEMPORAL = [
    # Lag (ketergantungan hari-hari sebelumnya)
    "tavg_lag1", "rh_lag1", "rr_lag1", "angin_maks_lag1", "cerah_jam_lag1",
    "rh_lag2", "rr_lag2", "rr_lag3",
    # Perubahan harian (delta t - (t-1))
    "tavg_delta1", "rh_delta1", "angin_maks_delta1", "cerah_jam_delta1",
    # Statistik bergulir 3 hari (hanya melihat t-2..t)
    "tavg_roll3_mean", "rh_roll3_mean", "rr_roll3_sum",
    "hari_hujan_roll3", "cerah_roll3_mean",
    # Statistik bergulir 7 hari (hanya melihat t-6..t)
    "tavg_roll7_mean", "rh_roll7_mean", "rh_roll7_std",
    "rr_roll7_sum", "hari_hujan_roll7", "angin_roll7_mean",
    # Pola musiman siklikal (hari dalam setahun)
    "doy_sin", "doy_cos",
    # Interaksi suhu-kelembapan
    "tavg_rh_interaksi",
]

FITUR_S5 = FITUR_S4 + FITUR_TEMPORAL

# Fitur domain meteorologi baru (S6)
FITUR_METEOROLOGI = [
    # Variabel meteorologi harian baru
    "tekanan_msl", "tutupan_awan", "titik_embun", "tmax", "tmin",
    # Depresi titik embun (kedekatan dengan titik jenuh/kondensasi)
    "depresi_embun", "depresi_embun_lag1", "depresi_embun_roll3_mean",
    # Rentang suhu diurnal (tmax - tmin; sempit = mendung/lembap)
    "rentang_suhu", "rentang_suhu_roll3_mean",
    # Penurunan & anomali tekanan barometrik (24 jam, 48 jam, deviasi 7 hari)
    "tekanan_delta24", "tekanan_delta48", "tekanan_roll7_dev",
    # Durasi hari hujan / kering berturut-turut (kausal)
    "streak_hujan", "streak_kering",
    # Arah angin dominan siklikal
    "arah_angin_sin", "arah_angin_cos",
    # Dinamika tutupan awan & tren EWMA
    "tutupan_awan_delta1", "tutupan_awan_roll3_mean",
    "rh_ewma3", "rh_ewma7",
    "rr_ewma3", "rr_ewma7",
    "tekanan_ewma3", "tutupan_awan_ewma3",
]

FITUR_S6 = FITUR_S5 + FITUR_METEOROLOGI

# 6 tahap ablasi fitur progresif
TAHAP_FITUR = {
    "S1_dasar": FITUR_S1,
    "S2_angin": FITUR_S2,
    "S3_cerah": FITUR_S3,
    "S4_hujan_hari_ini": FITUR_S4,
    "S5_temporal": FITUR_S5,
    "S6_meteorologi": FITUR_S6,
}

ALIAS_TAHAP = {
    "S1": "S1_dasar",
    "S2": "S2_angin",
    "S3": "S3_cerah",
    "S4": "S4_hujan_hari_ini",
    "S5": "S5_temporal",
    "S6": "S6_meteorologi",
}

DESKRIPSI_TAHAP = {
    "S1_dasar": "Suhu & kelembapan (tavg, rh)",
    "S2_angin": "+ Kecepatan angin maks (angin_maks)",
    "S3_cerah": "+ Lama penyinaran (cerah_jam)",
    "S4_hujan_hari_ini": "+ Curah & status hujan hari ini (rr)",
    "S5_temporal": "+ Lag, rolling 3/7 hari, delta, & musiman",
    "S6_meteorologi": "+ Tekanan, awan, titik embun, rentang suhu, streak, arah angin & EWMA",
}

# Dipertahankan untuk kompatibilitas
FITUR = FITUR_S6


def normalisasi_nama_tahap(daftar_tahap):
    """Konversi alias pendek (mis. 'S1', 's6') ke nama tahap kanonis."""
    hasil = []
    for item in daftar_tahap:
        kunci = item.strip()
        atas = kunci.upper()
        if atas in ALIAS_TAHAP:
            nama = ALIAS_TAHAP[atas]
        elif kunci in TAHAP_FITUR:
            nama = kunci
        else:
            valid = ", ".join(list(ALIAS_TAHAP.keys()) + list(TAHAP_FITUR.keys()))
            raise ValueError(f"Tahap tidak dikenal: '{item}'. Pilihan: {valid}")
        if nama not in hasil:
            hasil.append(nama)
    return hasil


def _ada_kolom_meteo(df):
    return all(k in df.columns for k in KOLOM_METEO)


def _validasi_fisik(df):
    """Tandai nilai di luar batas fisik wajar sebagai NaN sebelum shift/rolling."""
    df = df.copy()
    df.loc[~df["rh"].between(0, 100), "rh"] = np.nan
    df.loc[df["rr"] < 0, "rr"] = np.nan
    df.loc[~df["tavg"].between(-5, 45), "tavg"] = np.nan
    df.loc[df["angin_maks"] < 0, "angin_maks"] = np.nan
    df.loc[~df["cerah_jam"].between(0, 24), "cerah_jam"] = np.nan

    if _ada_kolom_meteo(df):
        df.loc[~df["tekanan_msl"].between(900, 1060), "tekanan_msl"] = np.nan
        df.loc[~df["tutupan_awan"].between(0, 100), "tutupan_awan"] = np.nan
        df.loc[~df["titik_embun"].between(-10, 40), "titik_embun"] = np.nan
        df.loc[~df["tmax"].between(-5, 50), "tmax"] = np.nan
        df.loc[~df["tmin"].between(-10, 45), "tmin"] = np.nan
        df.loc[~df["arah_angin"].between(0, 360), "arah_angin"] = np.nan
    return df


def _hitung_streak(seri_hujan):
    """Hitung jumlah hari berturut-turut hujan / kering hingga hari t dari indikator biner/boolean."""
    n = len(seri_hujan)
    streak_h = np.full(n, np.nan, dtype=float)
    streak_k = np.full(n, np.nan, dtype=float)
    ch, ck = 0, 0
    for i, val in enumerate(seri_hujan):
        if pd.isna(val):
            ch, ck = 0, 0
        elif bool(val):
            ch += 1
            ck = 0
            streak_h[i] = float(ch)
            streak_k[i] = 0.0
        else:
            ck += 1
            ch = 0
            streak_h[i] = 0.0
            streak_k[i] = float(ck)
    return streak_h, streak_k


def _rekayasa_fitur(df):
    """Bangun seluruh fitur temporal & domain meteorologi tanpa kebocoran masa depan."""
    df = df.copy()
    df["hujan_hari_ini"] = (df["rr"] >= RAIN_MM).astype(float)
    df.loc[df["rr"].isna(), "hujan_hari_ini"] = np.nan

    # Fitur lag (t-1, t-2, t-3) pada kalender harian kontinu
    df["tavg_lag1"] = df["tavg"].shift(1)
    df["rh_lag1"] = df["rh"].shift(1)
    df["rr_lag1"] = df["rr"].shift(1)
    df["angin_maks_lag1"] = df["angin_maks"].shift(1)
    df["cerah_jam_lag1"] = df["cerah_jam"].shift(1)
    df["rh_lag2"] = df["rh"].shift(2)
    df["rr_lag2"] = df["rr"].shift(2)
    df["rr_lag3"] = df["rr"].shift(3)

    # Perubahan harian (delta dari kemarin ke hari ini)
    df["tavg_delta1"] = df["tavg"] - df["tavg_lag1"]
    df["rh_delta1"] = df["rh"] - df["rh_lag1"]
    df["angin_maks_delta1"] = df["angin_maks"] - df["angin_maks_lag1"]
    df["cerah_jam_delta1"] = df["cerah_jam"] - df["cerah_jam_lag1"]

    # Statistik bergulir 3 hari (window berakhir di hari t)
    df["tavg_roll3_mean"] = df["tavg"].rolling(3, min_periods=3).mean()
    df["rh_roll3_mean"] = df["rh"].rolling(3, min_periods=3).mean()
    df["rr_roll3_sum"] = df["rr"].rolling(3, min_periods=3).sum()
    df["hari_hujan_roll3"] = df["hujan_hari_ini"].rolling(3, min_periods=3).sum()
    df["cerah_roll3_mean"] = df["cerah_jam"].rolling(3, min_periods=3).mean()

    # Statistik bergulir 7 hari (window berakhir di hari t)
    df["tavg_roll7_mean"] = df["tavg"].rolling(7, min_periods=7).mean()
    df["rh_roll7_mean"] = df["rh"].rolling(7, min_periods=7).mean()
    df["rh_roll7_std"] = df["rh"].rolling(7, min_periods=7).std()
    df["rr_roll7_sum"] = df["rr"].rolling(7, min_periods=7).sum()
    df["hari_hujan_roll7"] = df["hujan_hari_ini"].rolling(7, min_periods=7).sum()
    df["angin_roll7_mean"] = df["angin_maks"].rolling(7, min_periods=7).mean()

    # Musiman siklikal (day of year)
    doy = df["tanggal"].dt.dayofyear
    df["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    df["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)

    # Interaksi suhu & kelembapan
    df["tavg_rh_interaksi"] = (df["tavg"] * df["rh"]) / 100.0

    # Fitur domain meteorologi (S6) bila kolom meteorologi tersedia
    if _ada_kolom_meteo(df):
        df["depresi_embun"] = df["tavg"] - df["titik_embun"]
        df["depresi_embun_lag1"] = df["depresi_embun"].shift(1)
        df["depresi_embun_roll3_mean"] = df["depresi_embun"].rolling(3, min_periods=3).mean()

        df["rentang_suhu"] = df["tmax"] - df["tmin"]
        df["rentang_suhu_roll3_mean"] = df["rentang_suhu"].rolling(3, min_periods=3).mean()

        df["tekanan_delta24"] = df["tekanan_msl"] - df["tekanan_msl"].shift(1)
        df["tekanan_delta48"] = df["tekanan_msl"] - df["tekanan_msl"].shift(2)
        tekanan_roll7 = df["tekanan_msl"].rolling(7, min_periods=7).mean()
        df["tekanan_roll7_dev"] = df["tekanan_msl"] - tekanan_roll7

        streak_h, streak_k = _hitung_streak(df["hujan_hari_ini"].to_numpy())
        df["streak_hujan"] = streak_h
        df["streak_kering"] = streak_k

        rad_angin = np.deg2rad(df["arah_angin"])
        df["arah_angin_sin"] = np.sin(rad_angin)
        df["arah_angin_cos"] = np.cos(rad_angin)

        df["tutupan_awan_delta1"] = df["tutupan_awan"] - df["tutupan_awan"].shift(1)
        df["tutupan_awan_roll3_mean"] = df["tutupan_awan"].rolling(3, min_periods=3).mean()

        # EWMA kausal (adjust=False hanya bergantung pada masa lalu <= t)
        df["rh_ewma3"] = df["rh"].ewm(span=3, min_periods=3, adjust=False).mean()
        df["rh_ewma7"] = df["rh"].ewm(span=7, min_periods=7, adjust=False).mean()
        df["rr_ewma3"] = df["rr"].ewm(span=3, min_periods=3, adjust=False).mean()
        df["rr_ewma7"] = df["rr"].ewm(span=7, min_periods=7, adjust=False).mean()
        df["tekanan_ewma3"] = df["tekanan_msl"].ewm(span=3, min_periods=3, adjust=False).mean()
        df["tutupan_awan_ewma3"] = df["tutupan_awan"].ewm(span=3, min_periods=3, adjust=False).mean()

    return df


def _praolah_kalender(df):
    """Parse tanggal, konversi numerik, dan reindex ke kalender harian kontinu."""
    hilang = [k for k in KOLOM_DASAR if k not in df.columns]
    if hilang:
        raise ValueError(
            f"Kolom wajib hilang: {hilang}. "
            "Pastikan file diunduh memakai format download_v2.py."
        )

    df = df.copy()
    df["tanggal"] = pd.to_datetime(df["tanggal"])
    df = df.sort_values("tanggal").drop_duplicates("tanggal")

    kolom_num = [k for k in KOLOM_DASAR[1:] + KOLOM_METEO if k in df.columns]
    for k in kolom_num:
        df[k] = pd.to_numeric(df[k], errors="coerce")

    kalender = pd.date_range(df["tanggal"].min(), df["tanggal"].max(), freq="D")
    df = df.set_index("tanggal").reindex(kalender).rename_axis("tanggal").reset_index()
    return _validasi_fisik(df)


def siapkan_fitur_inferensi(df_raw):
    """
    Siapkan fitur meteorologi & temporal untuk inferensi (offline atau --live)
    tanpa membutuhkan label hari berikutnya, sehingga baris terakhir adalah
    kondisi hari terbaru untuk memprediksi besok.
    """
    df = _praolah_kalender(df_raw)
    df = _rekayasa_fitur(df)
    df["bulan"] = df["tanggal"].dt.month
    return df


def bersihkan(path):
    """
    Baca CSV format data_v2 (v2 atau v3), susun ulang ke kalender harian kontinu,
    hitung label hujan BESOK (>= RAIN_MM) dan seluruh fitur tanpa kebocoran data,
    lalu buang baris NaN agar seluruh tahap ablasi dievaluasi pada tanggal identik.
    """
    df_raw = pd.read_csv(path)
    df = _praolah_kalender(df_raw)

    # Label: apakah BESOK hujan minimal RAIN_MM (dihitung sebelum dropna)
    rr_besok = df["rr"].shift(-1)
    df["label"] = np.where(rr_besok.notna(), (rr_besok >= RAIN_MM).astype(float), np.nan)

    df = _rekayasa_fitur(df)
    df["bulan"] = df["tanggal"].dt.month

    kolom_penuh = FITUR_S6 if _ada_kolom_meteo(df) else FITUR_S5
    df = df.dropna(subset=kolom_penuh + ["label"]).reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    df["hujan_hari_ini"] = df["hujan_hari_ini"].astype(int)
    return df


def hitung_batas_split(n):
    """Kembalikan indeks batas (a, b) untuk split kronologis 60% / 20% / 20%."""
    a = int(n * TRAIN_FRAC)
    b = int(n * (TRAIN_FRAC + VAL_FRAC))
    return a, b


def load_dataset_split(path):
    """Muat DataFrame bersih lengkap beserta indeks batas train/val/test."""
    df = bersihkan(path)
    a, b = hitung_batas_split(len(df))
    return df, a, b


@dataclass
class SplitBundle:
    """Bundel split kronologis train/val/test beserta persistensi, bulan, dan ringkasan tanggal."""

    df: pd.DataFrame
    a: int
    b: int
    tahap: str
    X_tr: pd.DataFrame
    X_va: pd.DataFrame
    X_te: pd.DataFrame
    y_tr: pd.Series
    y_va: pd.Series
    y_te: pd.Series
    persist_tr: pd.Series
    persist_va: pd.Series
    persist_te: pd.Series
    bulan_te: np.ndarray
    jumlah_data: dict
    rentang_tanggal: dict


def ambil_split_tahap(df, a, b, tahap="S6_meteorologi"):
    """Ekstrak (X_tr, X_va, X_te, y_tr, y_va, y_te) untuk satu tahap ablasi."""
    if tahap not in TAHAP_FITUR:
        raise ValueError(f"Tahap tidak dikenal: {tahap}")
    kolom = TAHAP_FITUR[tahap]
    hilang = [k for k in kolom if k not in df.columns]
    if hilang:
        raise ValueError(
            f"Tahap {tahap} membutuhkan kolom yang belum ada di dataset: {hilang}. "
            "Jalankan 'py -3.11 download_v2.py' untuk memperbarui data_v2."
        )
    X, y = df[kolom], df["label"]
    return (
        X.iloc[:a], X.iloc[a:b], X.iloc[b:],
        y.iloc[:a], y.iloc[a:b], y.iloc[b:],
    )


def ambil_split_bundle(df, a, b, tahap="S6_meteorologi"):
    """Kembalikan SplitBundle lengkap agar pemanggil tidak perlu mengiris indeks a/b manual."""
    X_tr, X_va, X_te, y_tr, y_va, y_te = ambil_split_tahap(df, a, b, tahap=tahap)
    return SplitBundle(
        df=df,
        a=a,
        b=b,
        tahap=tahap,
        X_tr=X_tr,
        X_va=X_va,
        X_te=X_te,
        y_tr=y_tr,
        y_va=y_va,
        y_te=y_te,
        persist_tr=df["hujan_hari_ini"].iloc[:a],
        persist_va=df["hujan_hari_ini"].iloc[a:b],
        persist_te=df["hujan_hari_ini"].iloc[b:],
        bulan_te=df["bulan"].iloc[b:].to_numpy(),
        jumlah_data={
            "train": int(a),
            "val": int(b - a),
            "test": int(len(df) - b),
        },
        rentang_tanggal={
            "train": [str(df["tanggal"].iloc[0].date()), str(df["tanggal"].iloc[a - 1].date())],
            "val": [str(df["tanggal"].iloc[a].date()), str(df["tanggal"].iloc[b - 1].date())],
            "test": [str(df["tanggal"].iloc[b].date()), str(df["tanggal"].iloc[-1].date())],
        },
    )


def load_split_bundle(path, tahap="S6_meteorologi"):
    """Muat dataset bersih sekaligus kembalikan SplitBundle untuk satu tahap fitur."""
    df, a, b = load_dataset_split(path)
    return ambil_split_bundle(df, a, b, tahap=tahap)


def load_splits(path, tahap="S6_meteorologi"):
    """Antarmuka kompatibel: muat split X/y untuk tahap fitur tertentu."""
    df, a, b = load_dataset_split(path)
    return ambil_split_tahap(df, a, b, tahap=tahap)
