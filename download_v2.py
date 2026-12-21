import csv
import datetime
import json
import os
import time
import urllib.error
import urllib.request

import pandas as pd

from konfig import FOLDER_DATA as FOLDER
from konfig import KOLOM_DASAR, KOLOM_METEO, KOTA

API_ARSIP = "https://archive-api.open-meteo.com/v1/archive"
API_PRAKIRAAN = "https://api.open-meteo.com/v1/forecast"
MULAI = "2000-01-01"

# Pemetaan nama API Open-Meteo -> nama kolom CSV lokal
PETA_VARIABEL = [
    ("temperature_2m_mean", "tavg"),
    ("relative_humidity_2m_mean", "rh"),
    ("precipitation_sum", "rr"),
    ("wind_speed_10m_max", "angin_maks"),
    ("sunshine_duration", "cerah_jam"),
    ("pressure_msl_mean", "tekanan_msl"),
    ("cloud_cover_mean", "tutupan_awan"),
    ("dew_point_2m_mean", "titik_embun"),
    ("temperature_2m_max", "tmax"),
    ("temperature_2m_min", "tmin"),
    ("wind_direction_10m_dominant", "arah_angin"),
]

VARIABEL = [api_k for api_k, _ in PETA_VARIABEL]
KOLOM_CSV = ["tanggal"] + [kol for _, kol in PETA_VARIABEL]
API_KE_KOLOM = dict(PETA_VARIABEL)
KOLOM_KE_API = {kol: api_k for api_k, kol in PETA_VARIABEL}


class OpenMeteoAdapter:
    """Adapter I/O eksternal (HTTP Open-Meteo, backoff 429, jam sistem) yang mudah diganti saat uji."""

    def __init__(self, user_agent="RainPrediction/3.0"):
        self.user_agent = user_agent

    def today(self):
        return datetime.date.today()

    def sleep(self, detik):
        time.sleep(detik)

    def fetch_json(self, url, timeout=90, percobaan=5):
        """Unduh JSON dengan backoff otomatis saat terkena HTTP 429 (rate limit) atau timeout."""
        for i in range(percobaan):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                if i + 1 >= percobaan:
                    raise
                if e.code == 429:
                    jeda = 35 * (i + 1)
                    print(f"    [Rate limit 429] Menunggu {jeda} detik sebelum mencoba ulang...", flush=True)
                    self.sleep(jeda)
                else:
                    self.sleep(5 * (i + 1))
            except Exception as e:
                if i + 1 >= percobaan:
                    raise
                jeda = 8 * (i + 1)
                print(f"    [Ulangi {i + 1}/{percobaan}] {e} -> jeda {jeda}d...", flush=True)
                self.sleep(jeda)


_ADAPTER_DEFAULT = OpenMeteoAdapter()


def _tanggal_kemarin(adapter=None):
    klien = adapter or _ADAPTER_DEFAULT
    return klien.today() - datetime.timedelta(days=1)


def _harian_ke_df(harian, daftar_api):
    """Konversi payload JSON 'daily' Open-Meteo untuk subset variabel menjadi DataFrame."""
    waktu = harian.get("time", [])
    data = {"tanggal": waktu}
    for api_k in daftar_api:
        kol = API_KE_KOLOM[api_k]
        nilai = harian.get(api_k, [None] * len(waktu))
        if api_k == "sunshine_duration":
            data[kol] = [round(v / 3600.0, 2) if v is not None else None for v in nilai]
        else:
            data[kol] = nilai
    return pd.DataFrame(data)


def _ambil_json(url, timeout=90, percobaan=5):
    return _ADAPTER_DEFAULT.fetch_json(url, timeout=timeout, percobaan=percobaan)


def _ambil_arsip_df(lat, lon, mulai_str, selesai_str, daftar_api=None, timeout=120, adapter=None):
    klien = adapter or _ADAPTER_DEFAULT
    if daftar_api is None:
        daftar_api = VARIABEL
    url = (
        f"{API_ARSIP}?latitude={lat}&longitude={lon}"
        f"&start_date={mulai_str}&end_date={selesai_str}"
        f"&daily={','.join(daftar_api)}&timezone=Asia%2FJakarta"
    )
    data = klien.fetch_json(url, timeout=timeout)
    return _harian_ke_df(data["daily"], daftar_api)


def unduh_terbaru(lat, lon, past_days=14, forecast_days=1, timeout=30, adapter=None):
    """
    Ambil data harian terbaru (past_days hari terakhir + hari ini) dari Open-Meteo
    Forecast API untuk inferensi cepat (--live) atau menambal jeda API Arsip (~5 hari).
    """
    klien = adapter or _ADAPTER_DEFAULT
    url = (
        f"{API_PRAKIRAAN}?latitude={lat}&longitude={lon}"
        f"&past_days={past_days}&forecast_days={forecast_days}"
        f"&daily={','.join(VARIABEL)}&timezone=Asia%2FJakarta"
    )
    data = klien.fetch_json(url, timeout=timeout, percobaan=3)
    df = _harian_ke_df(data["daily"], VARIABEL)[KOLOM_CSV]
    df = df.dropna(subset=KOLOM_CSV[1:]).reset_index(drop=True)
    return df


def unduh_rentang(lat, lon, mulai, selesai, daftar_api=None, adapter=None):
    """
    Unduh data harian pada rentang [mulai, selesai] (inklusif):
    - Data historis (hingga hari ini - 5 hari) diambil dari Archive API (ERA5) dalam 1 panggilan.
    - Sisa hari terbaru (~1-5 hari terakhir di mana Archive API belum rilis)
      ditambal otomatis dari Forecast API (past_days=14).
    """
    klien = adapter or _ADAPTER_DEFAULT
    if daftar_api is None:
        daftar_api = VARIABEL
    kolom_target = ["tanggal"] + [API_KE_KOLOM[k] for k in daftar_api]

    if isinstance(mulai, str):
        mulai = datetime.date.fromisoformat(mulai)
    if isinstance(selesai, str):
        selesai = datetime.date.fromisoformat(selesai)
    if mulai > selesai:
        return pd.DataFrame(columns=kolom_target)

    hari_ini = klien.today()
    batas_arsip = min(selesai, hari_ini - datetime.timedelta(days=5))
    bagian = []

    if mulai <= batas_arsip:
        df_a = _ambil_arsip_df(
            lat, lon, mulai.isoformat(), batas_arsip.isoformat(),
            daftar_api=daftar_api, adapter=klien,
        )
        df_a = df_a.dropna(subset=kolom_target[1:])
        bagian.append(df_a)

    perlu_terbaru = (selesai > batas_arsip) or (
        (hari_ini - mulai).days <= 14 and (not bagian or len(bagian[0]) < (selesai - mulai).days + 1)
    )
    if perlu_terbaru:
        df_baru = unduh_terbaru(lat, lon, past_days=14, forecast_days=1, adapter=klien)
        mulai_s, selesai_s = mulai.isoformat(), selesai.isoformat()
        df_baru = df_baru[(df_baru["tanggal"] >= mulai_s) & (df_baru["tanggal"] <= selesai_s)]
        bagian.append(df_baru[kolom_target])

    if not bagian:
        return pd.DataFrame(columns=kolom_target)

    df_hasil = pd.concat(bagian, ignore_index=True)
    df_hasil = df_hasil.drop_duplicates(subset=["tanggal"], keep="first")
    df_hasil = df_hasil.sort_values("tanggal").reset_index(drop=True)
    return df_hasil[kolom_target]


def unduh(nama, lat, lon, path, mulai=MULAI, selesai=None, adapter=None):
    """Unduh penuh satu kota (2000-01-01 s.d. kemarin) dan simpan ke CSV format v3."""
    klien = adapter or _ADAPTER_DEFAULT
    if selesai is None:
        selesai = _tanggal_kemarin(adapter=klien)
    df = unduh_rentang(lat, lon, mulai, selesai, adapter=klien)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    print(
        f"  Tersimpan: {path} ({len(df)} hari, {df['tanggal'].iloc[0]} s.d. {df['tanggal'].iloc[-1]})",
        flush=True,
    )
    return df


def _header_csv(path):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8", newline="") as f:
        return next(csv.reader(f), [])


def skema_lengkap(path):
    """Periksa apakah file CSV sudah memiliki seluruh 12 kolom meteorologi v3."""
    header = _header_csv(path)
    return all(k in header for k in KOLOM_CSV)


def perbarui_inkremental(nama, lat, lon, path, adapter=None):
    """
    Perbarui CSV kota secara efisien & inkremental hingga kemarin:
    - Jika file belum ada -> unduh penuh 11 variabel.
    - Jika file memiliki 5 kolom v2 -> unduh hanya 6 kolom meteorologi baru untuk
      rentang yang sudah ada, gabungkan, lalu tambahkan hari terbaru hingga kemarin.
    - Jika sudah lengkap 12 kolom -> unduh hanya (tanggal terakhir + 1) s.d. kemarin.
    Mengembalikan (jumlah_baris_baru, apakah_upgrade_skema).
    """
    klien = adapter or _ADAPTER_DEFAULT
    target_akhir = _tanggal_kemarin(adapter=klien)
    header = _header_csv(path)
    upgrade_skema = False

    if not os.path.exists(path) or not all(k in header for k in KOLOM_DASAR):
        print(f"  [{nama}] File belum ada -> mengunduh penuh 11 variabel...", flush=True)
        df = unduh(nama, lat, lon, path, mulai=MULAI, selesai=target_akhir, adapter=klien)
        return len(df), True

    df_lama = pd.read_csv(path)
    if df_lama.empty:
        df = unduh(nama, lat, lon, path, mulai=MULAI, selesai=target_akhir, adapter=klien)
        return len(df), True

    # Upgrade v2 -> v3 secara hemat kuota: ambil hanya kolom meteorologi yang belum ada
    kolom_kurang = [k for k in KOLOM_METEO if k not in df_lama.columns]
    if kolom_kurang:
        upgrade_skema = True
        mulai_ada = str(df_lama["tanggal"].min())
        akhir_ada = str(df_lama["tanggal"].max())
        api_kurang = [KOLOM_KE_API[k] for k in kolom_kurang]
        print(
            f"  [{nama}] Melengkapi {len(kolom_kurang)} variabel meteorologi baru "
            f"({mulai_ada} s.d. {akhir_ada})...",
            flush=True,
        )
        df_meteo = unduh_rentang(
            lat, lon, mulai_ada, akhir_ada, daftar_api=api_kurang, adapter=klien
        )
        df_lama = pd.merge(df_lama, df_meteo, on="tanggal", how="left")
        df_lama = df_lama[KOLOM_CSV]
        df_lama.to_csv(path, index=False, encoding="utf-8")
        print(f"  [{nama}] Upgrade kolom meteorologi tersimpan ({len(df_lama)} baris).", flush=True)
        klien.sleep(3)

    tgl_terakhir = pd.to_datetime(df_lama["tanggal"]).max().date()
    if tgl_terakhir >= target_akhir:
        print(f"  [{nama}] Sudah mutakhir hingga {tgl_terakhir} (0 hari baru).", flush=True)
        return 0, upgrade_skema

    mulai_baru = tgl_terakhir + datetime.timedelta(days=1)
    print(f"  [{nama}] Mengunduh data tambahan {mulai_baru} s.d. {target_akhir}...", flush=True)
    df_baru = unduh_rentang(lat, lon, mulai_baru, target_akhir, adapter=klien)
    if df_baru.empty:
        print(f"  [{nama}] Tidak ada baris lengkap baru yang tersedia dari API.", flush=True)
        return 0, upgrade_skema

    df_gabung = pd.concat([df_lama[KOLOM_CSV], df_baru[KOLOM_CSV]], ignore_index=True)
    df_gabung = df_gabung.drop_duplicates(subset=["tanggal"], keep="last")
    df_gabung = df_gabung.sort_values("tanggal").reset_index(drop=True)

    jumlah_baru = len(df_gabung) - len(df_lama)
    df_gabung.to_csv(path, index=False, encoding="utf-8")
    print(
        f"  [{nama}] Ditambahkan {jumlah_baru} hari baru "
        f"(total {len(df_gabung)} hari s.d. {df_gabung['tanggal'].iloc[-1]}).",
        flush=True,
    )
    return jumlah_baru, upgrade_skema


def main():
    os.makedirs(FOLDER, exist_ok=True)
    for idx, (nama, (lat, lon)) in enumerate(KOTA.items()):
        path = os.path.join(FOLDER, f"{nama.lower()}.csv")
        print(f"Memperbarui {nama}...", flush=True)
        try:
            perbarui_inkremental(nama, lat, lon, path)
        except Exception as e:
            print(f"  GAGAL {nama}: {e}", flush=True)
        if idx + 1 < len(KOTA):
            time.sleep(8)


if __name__ == "__main__":
    main()
