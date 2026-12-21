import argparse
import concurrent.futures
import datetime
import os
import time
from io import StringIO

import pandas as pd

from artefak import dir_model_dari_out, muat_artefak
from data_hujan import siapkan_fitur_inferensi
from download_v2 import unduh_terbaru
from konfig import FOLDER_DATA, path_data_kota, pilih_kota
from ringkasan import format_ringkasan_akurasi


def _baca_ekor_csv(path, n_baris=45):
    """Baca hanya ekor file CSV agar inferensi offline sangat cepat (< 50 ms)."""
    with open(path, "r", encoding="utf-8") as f:
        baris = f.readlines()
    if len(baris) <= 1:
        return pd.read_csv(path)
    header = baris[0]
    potongan = [header] + baris[-n_baris:]
    return pd.read_csv(StringIO("".join(potongan)))


def _prediksi_satu_kota(nama_kota, df_raw, dir_out="outputs"):
    model, meta = muat_artefak(nama_kota, dir_model_dari_out(dir_out))
    fitur_model = meta["fitur"]
    ambang = float(meta["ambang_optimal_val"])

    df_feat = siapkan_fitur_inferensi(df_raw)
    df_valid = df_feat.dropna(subset=fitur_model)
    if df_valid.empty:
        raise ValueError(
            f"Data historis terbaru untuk {nama_kota} belum cukup untuk menghitung fitur {meta['tahap_terbaik']}."
        )

    baris_terakhir = df_valid.iloc[[-1]]
    tgl_dasar = baris_terakhir["tanggal"].iloc[0].date()
    tgl_target = tgl_dasar + datetime.timedelta(days=1)

    X_terbaru = baris_terakhir[fitur_model]
    proba = float(model.predict_proba(X_terbaru)[0, 1])
    pred = int(proba >= ambang)

    return {
        "kota": nama_kota,
        "tanggal_dasar": tgl_dasar.isoformat(),
        "tanggal_target": tgl_target.isoformat(),
        "proba": proba,
        "ambang": ambang,
        "prediksi": pred,
        "metadata": meta,
    }


def jalankan_demo(
    kota_list=None,
    live=False,
    dir_out="outputs",
    simpan_file=True,
    cetak=True,
):
    """Jalankan inferensi cepat (< 1 detik) untuk 5 kota dan simpan ringkasan_akurasi.txt."""
    mulai = time.perf_counter()
    kota_map = pilih_kota(kota_list)
    data_per_kota = {}

    if live:
        # Ambil data 14 hari terakhir secara paralel untuk semua kota agar cepat (< 1 detik)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(kota_map)) as ex:
            future_map = {
                ex.submit(unduh_terbaru, lat, lon, 14, 1, 20): nama
                for nama, (lat, lon) in kota_map.items()
            }
            for fut in concurrent.futures.as_completed(future_map):
                nama = future_map[fut]
                data_per_kota[nama] = fut.result()
        mode_label = "Live (Open-Meteo Forecast API — 14 hari terakhir + hari ini)"
    else:
        for nama in kota_map:
            path = path_data_kota(nama, folder=FOLDER_DATA)
            if not os.path.exists(path):
                raise FileNotFoundError(f"File data tidak ditemukan: {path}")
            data_per_kota[nama] = _baca_ekor_csv(path, n_baris=45)
        mode_label = "Offline (data terbaru dari data_v2/<kota>.csv)"

    daftar_prediksi = []
    for nama in kota_map:
        daftar_prediksi.append(_prediksi_satu_kota(nama, data_per_kota[nama], dir_out=dir_out))

    durasi_ms = (time.perf_counter() - mulai) * 1000.0
    waktu_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    teks = format_ringkasan_akurasi(
        daftar_prediksi,
        mode_label=f"{mode_label} | Waktu inferensi: {durasi_ms:.0f} ms",
        waktu_str=waktu_str,
    )

    if simpan_file:
        os.makedirs(dir_out, exist_ok=True)
        out_txt = os.path.join(dir_out, "ringkasan_akurasi.txt")
        with open(out_txt, "w", encoding="utf-8") as f:
            f.write(teks)

    if cetak:
        print(teks)
        if simpan_file:
            print(f"Tersimpan: {os.path.abspath(os.path.join(dir_out, 'ringkasan_akurasi.txt'))}")

    return daftar_prediksi, teks


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Demo inferensi cepat (< 1 detik) & ringkasan akurasi prediksi hujan 5 kota."
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Ambil data cuaca terbaru langsung dari Open-Meteo untuk memprediksi besok.",
    )
    parser.add_argument(
        "--kota",
        nargs="+",
        default=None,
        help="Pilih kota tertentu (mis. --kota Bandung Denpasar). Default: semua 5 kota.",
    )
    parser.add_argument(
        "--output",
        default="outputs",
        help="Folder model dan ringkasan_akurasi.txt (default: outputs).",
    )
    args = parser.parse_args(argv)
    jalankan_demo(kota_list=args.kota, live=args.live, dir_out=args.output)


if __name__ == "__main__":
    main()
