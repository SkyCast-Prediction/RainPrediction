import json
import os
import time
import urllib.request

import pandas as pd

from data_hujan import load_splits
from latih import latih_semua, tabel

API = "https://archive-api.open-meteo.com/v1/archive"
MULAI, SELESAI = "2000-01-01", "2025-12-31"
FOLDER_DATA = "data_v2"

# Lima kota dengan data 2000-2025
KOTA = {
    "Jakarta": (-6.2146, 106.8451),
    "Bandung": (-6.9175, 107.6191),
    "Medan": (3.5952, 98.6722),
    "Pontianak": (-0.0263, 109.3425),
    "Denpasar": (-8.6500, 115.2167),
}

# Sudah tidak dipakai, file lama di folder data/ diabaikan
PATH_KHUSUS = {}


def unduh(nama, lat, lon, path):
    url = (f"{API}?latitude={lat}&longitude={lon}"
           f"&start_date={MULAI}&end_date={SELESAI}"
           "&daily=temperature_2m_mean,relative_humidity_2m_mean,precipitation_sum"
           "&timezone=auto")
    with urllib.request.urlopen(url, timeout=60) as r:
        harian = json.load(r)["daily"]
    df = pd.DataFrame({
        "time": harian["time"],
        "temperature_2m_mean": harian["temperature_2m_mean"],
        "relative_humidity_2m_mean": harian["relative_humidity_2m_mean"],
        "precipitation_sum": harian["precipitation_sum"],
    })
    with open(path, "w", encoding="utf-8") as f:
        f.write("lokasi,latitude,longitude\n")
        f.write(f"{nama},{lat},{lon}\n\n")
        df.to_csv(f, index=False)


def main():
    os.makedirs(FOLDER_DATA, exist_ok=True)
    semua, pilihan = [], []

    for nama, (lat, lon) in KOTA.items():
        path = PATH_KHUSUS.get(nama, os.path.join(FOLDER_DATA, f"{nama.lower()}.csv"))
        print("\n" + "=" * 60)
        print(nama)
        print("=" * 60)
        try:
            if not os.path.exists(path):
                print("Mengunduh data...")
                unduh(nama, lat, lon, path)
                time.sleep(2)

            X_tr, X_va, X_te, y_tr, y_va, y_te = load_splits(path)
            print(f"Train: {len(X_tr)} | Val: {len(X_va)} | Test: {len(X_te)} hari | "
                  f"hujan (train): {y_tr.mean():.1%}")

            hasil, terpilih = latih_semua(X_tr, X_va, X_te, y_tr, y_va, y_te)
            t = tabel(hasil)
            print(t.round(4).to_string())
            print(f"\nDipilih berdasarkan validasi: {terpilih}")

            test = hasil[terpilih]["test"]
            pilihan.append({
                "Kota": nama, "Model Terpilih": terpilih,
                "Akurasi Test": round(test["Accuracy"], 4),
                "F1 Test": round(test["F1"], 4),
                "AUC Test": round(test["AUC"], 4),
            })
            t = t.reset_index()
            t.insert(0, "Kota", nama)
            semua.append(t)
        except Exception as e:
            print(f"GAGAL di {nama}: {e}")

    if not semua:
        print("Tidak ada kota yang berhasil.")
        return

    pd.concat(semua).to_csv("hasil_semua_kota.csv", index=False)
    print("\nTersimpan: hasil_semua_kota.csv")

    print("\n" + "=" * 60)
    print("RINGKASAN (model dipilih dari validasi, skor dari test)")
    print("=" * 60)
    print(pd.DataFrame(pilihan).to_string(index=False))


if __name__ == "__main__":
    main()