import csv
import json
import os
import time
import urllib.request

API = "https://archive-api.open-meteo.com/v1/archive"
MULAI, SELESAI = "2000-01-01", "2025-12-31"
FOLDER = "data_v2"

KOTA = {
    "Jakarta": (-6.2146, 106.8451),
    "Bandung": (-6.9175, 107.6191),
    "Medan": (3.5952, 98.6722),
    "Pontianak": (-0.0263, 109.3425),
    "Denpasar": (-8.6500, 115.2167),
}

VARIABEL = [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_max",
    "sunshine_duration",
]


def unduh(nama, lat, lon, path):
    url = (f"{API}?latitude={lat}&longitude={lon}"
           f"&start_date={MULAI}&end_date={SELESAI}"
           f"&daily={','.join(VARIABEL)}&timezone=Asia%2FJakarta")
    with urllib.request.urlopen(url, timeout=120) as r:
        harian = json.load(r)["daily"]

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["tanggal", "tavg", "rh", "rr", "angin_maks", "cerah_jam"])
        for i, tgl in enumerate(harian["time"]):
            sun = harian["sunshine_duration"][i]
            w.writerow([
                tgl,
                harian["temperature_2m_mean"][i],
                harian["relative_humidity_2m_mean"][i],
                harian["precipitation_sum"][i],
                harian["wind_speed_10m_max"][i],
                round(sun / 3600, 2) if sun is not None else "",
            ])
    print(f"  Tersimpan: {path} ({len(harian['time'])} hari)")


def main():
    os.makedirs(FOLDER, exist_ok=True)
    for nama, (lat, lon) in KOTA.items():
        path = os.path.join(FOLDER, f"{nama.lower()}.csv")
        print(f"Mengunduh {nama}...")
        try:
            unduh(nama, lat, lon, path)
        except Exception as e:
            print(f"  GAGAL {nama}: {e}")
        time.sleep(3)  # jeda supaya tidak membebani server


if __name__ == "__main__":
    main()