import argparse
import datetime
import os
import shutil
import time

import pandas as pd

from artefak import bangun_metadata, dir_model_dari_out, simpan_artefak
from data_hujan import (
    RAIN_MM,
    TAHAP_FITUR,
    ambil_split_bundle,
    load_dataset_split,
    normalisasi_nama_tahap,
)
from demo_prediksi import jalankan_demo
from download_v2 import perbarui_inkremental
from konfig import FOLDER_DATA, path_data_kota, pilih_kota
from latih import hitung_kepentingan_fitur, kunci_seleksi_val, latih_semua, tabel
from visualisasi import (
    buat_laporan_markdown,
    plot_ablasi,
    plot_confusion_matrix_semua_kota,
    plot_kepentingan_fitur,
    plot_kesalahan_bulanan,
    plot_roc_kota,
    plot_roc_semua_kota,
)


def _buat_perbandingan_v2(df_ringkasan, path_v2):
    """Bandingkan langsung hasil v3 terbaru terhadap snapshot baseline v2 bila ada."""
    if not os.path.exists(path_v2):
        return None
    df_v2 = pd.read_csv(path_v2)
    gabung = pd.merge(
        df_ringkasan[["Kota", "Tahap Terbaik", "Model Terbaik", "Akurasi Test", "F1 Test", "AUC Test", "Brier Test"]],
        df_v2[["Kota", "Akurasi Test", "F1 Test", "AUC Test", "Brier Test"]],
        on="Kota",
        suffixes=(" (v3)", " (v2)"),
    )
    if gabung.empty:
        return None

    return pd.DataFrame({
        "Kota": gabung["Kota"],
        "Model v3": gabung["Model Terbaik"] + " (" + gabung["Tahap Terbaik"] + ")",
        "Acc v2": gabung["Akurasi Test (v2)"],
        "Acc v3": gabung["Akurasi Test (v3)"],
        "ΔAcc": gabung["Akurasi Test (v3)"] - gabung["Akurasi Test (v2)"],
        "F1 v2": gabung["F1 Test (v2)"],
        "F1 v3": gabung["F1 Test (v3)"],
        "ΔF1": gabung["F1 Test (v3)"] - gabung["F1 Test (v2)"],
        "AUC v2": gabung["AUC Test (v2)"],
        "AUC v3": gabung["AUC Test (v3)"],
        "ΔAUC": gabung["AUC Test (v3)"] - gabung["AUC Test (v2)"],
        "Brier v2": gabung["Brier Test (v2)"],
        "Brier v3": gabung["Brier Test (v3)"],
        "ΔBrier": gabung["Brier Test (v3)"] - gabung["Brier Test (v2)"],
    })


def buat_parser():
    parser = argparse.ArgumentParser(
        description="Pipeline prediksi hujan harian 5 kota Indonesia dengan ablasi fitur 6 tahap (S1–S6)."
    )
    parser.add_argument(
        "--kota",
        nargs="+",
        default=None,
        help="Pilih kota tertentu (mis. --kota Jakarta Denpasar). Default: semua 5 kota.",
    )
    parser.add_argument(
        "--tahap",
        nargs="+",
        default=None,
        help="Pilih tahap ablasi (mis. --tahap S1 S5 S6 atau nama lengkap). Default: semua 6 tahap.",
    )
    parser.add_argument(
        "--cepat",
        action="store_true",
        help="Gunakan ruang hyperparameter ringkas untuk uji cepat.",
    )
    parser.add_argument(
        "--output",
        default="outputs",
        help="Folder penyimpanan hasil CSV, grafik, model, dan laporan (default: outputs).",
    )
    parser.add_argument(
        "--lewati-unduh",
        action="store_true",
        help="Jangan unduh otomatis jika file CSV kota belum ada atau masih skema lama.",
    )
    return parser


def main(argv=None):
    mulai_ts = time.time()
    args = buat_parser().parse_args(argv)

    kota_terpilih = pilih_kota(args.kota)
    urutan_tahap = (
        normalisasi_nama_tahap(args.tahap)
        if args.tahap
        else list(TAHAP_FITUR.keys())
    )

    dir_out = args.output
    dir_model = dir_model_dari_out(dir_out)
    dir_grafik = os.path.join(dir_out, "grafik")
    os.makedirs(FOLDER_DATA, exist_ok=True)
    os.makedirs(dir_model, exist_ok=True)
    os.makedirs(dir_grafik, exist_ok=True)

    # Snapshot ringkasan v2 bila belum tersimpan
    path_ringkasan = os.path.join(dir_out, "ringkasan_model_terbaik.csv")
    path_v2 = os.path.join(dir_out, "ringkasan_sebelumnya_v2.csv")
    if os.path.exists(path_ringkasan) and not os.path.exists(path_v2):
        shutil.copy2(path_ringkasan, path_v2)

    semua_tabel = []
    ringkasan_baris = []
    detail_kota = {}

    print("=" * 72)
    print("PIPELINE PREDIKSI HUJAN 5 KOTA — ABLASI 6 TAHAP + KALIBRASI & ENSEMBLE")
    print("=" * 72)
    print(f"Kota   : {', '.join(kota_terpilih.keys())}")
    print(f"Tahap  : {', '.join(urutan_tahap)}")
    print(f"Mode   : {'Cepat (--cepat)' if args.cepat else 'Penuh'}")
    print(f"Output : {os.path.abspath(dir_out)}")

    for nama, (lat, lon) in kota_terpilih.items():
        path = path_data_kota(nama, folder=FOLDER_DATA)
        print("\n" + "=" * 72)
        print(f"KOTA: {nama} ({lat}, {lon})")
        print("=" * 72)

        try:
            if not args.lewati_unduh and not os.path.exists(path):
                perbarui_inkremental(nama, lat, lon, path)
                time.sleep(2)

            df, a, b = load_dataset_split(path)
            bundel_awal = ambil_split_bundle(df, a, b, tahap=urutan_tahap[0])

            print(
                f"Rentang : {df['tanggal'].iloc[0].date()} s.d. {df['tanggal'].iloc[-1].date()} "
                f"({len(df)} hari valid)"
            )
            print(
                f"Split   : Train={bundel_awal.jumlah_data['train']} | "
                f"Val={bundel_awal.jumlah_data['val']} | "
                f"Test={bundel_awal.jumlah_data['test']} | "
                f"Proporsi hujan (train/val/test): "
                f"{bundel_awal.y_tr.mean():.1%} / {bundel_awal.y_va.mean():.1%} / {bundel_awal.y_te.mean():.1%}"
            )

            pemenang_kota = None

            for tahap in urutan_tahap:
                bundel = ambil_split_bundle(df, a, b, tahap=tahap)
                print(f"\n--- Tahap {tahap} ({bundel.X_tr.shape[1]} fitur) ---")
                hasil, terpilih_tahap = latih_semua(
                    bundel.X_tr, bundel.X_va, bundel.X_te,
                    bundel.y_tr, bundel.y_va, bundel.y_te,
                    persist_tr=bundel.persist_tr,
                    persist_va=bundel.persist_va,
                    persist_te=bundel.persist_te,
                    cepat=args.cepat,
                )

                t = tabel(hasil)
                kolom_cetak = [
                    "Kalibrasi", "Ambang Val", "F1 Val", "AUC Val", "Brier Val",
                    "Akurasi Test", "Precision Test", "NPV Test", "Recall Test",
                    "F1 Test", "AUC Test", "Brier Test",
                ]
                print(t[kolom_cetak].round(4).to_string())
                print(f"Terpilih validasi ({tahap}): {terpilih_tahap}")

                t_simpan = t.reset_index()
                t_simpan.insert(0, "Jumlah Fitur", bundel.X_tr.shape[1])
                t_simpan.insert(0, "Tahap", tahap)
                t_simpan.insert(0, "Kota", nama)
                t_simpan["Terpilih Tahap"] = t_simpan["Model"] == terpilih_tahap
                semua_tabel.append(t_simpan)

                r_pilih = hasil[terpilih_tahap]
                kunci_val = kunci_seleksi_val(r_pilih["val"])
                if pemenang_kota is None or kunci_val > pemenang_kota["kunci_val"]:
                    pemenang_kota = {
                        "kunci_val": kunci_val,
                        "tahap": tahap,
                        "model_nama": terpilih_tahap,
                        "hasil_model": r_pilih,
                        "hasil_stage": hasil,
                        "bundel": bundel,
                    }

            tahap_best = pemenang_kota["tahap"]
            model_best_nama = pemenang_kota["model_nama"]
            r_best = pemenang_kota["hasil_model"]
            hasil_stage_best = pemenang_kota["hasil_stage"]
            bundel_best = pemenang_kota["bundel"]
            X_te_best = bundel_best.X_te
            y_te_best = bundel_best.y_te.to_numpy()

            print(
                f"\n>>> PEMENANG {nama} (berdasarkan validasi): "
                f"{model_best_nama} pada {tahap_best} "
                f"(F1 Val={r_best['val']['F1']:.4f}, Ambang={r_best['ambang']:.2f}) | "
                f"Test: Acc={r_best['test']['Accuracy']:.4f}, F1={r_best['test']['F1']:.4f}, "
                f"AUC={r_best['test']['AUC']:.4f}, Brier={r_best['test']['Brier']:.4f}"
            )

            n_rep = 5 if args.cepat else 10
            df_imp = hitung_kepentingan_fitur(
                r_best["model"], X_te_best, y_te_best, n_repeats=n_rep
            )

            slug = nama.lower()
            base_maj = hasil_stage_best["Baseline (Mayoritas)"]["test"]
            base_per = hasil_stage_best["Baseline (Persistensi)"]["test"]

            metadata_kota = bangun_metadata(
                kota=nama,
                lat=lat,
                lon=lon,
                tahap_terbaik=tahap_best,
                model_terbaik=model_best_nama,
                hasil_model=r_best,
                fitur=X_te_best.columns,
                rain_mm=RAIN_MM,
                jumlah_data=bundel_best.jumlah_data,
                rentang_tanggal=bundel_best.rentang_tanggal,
                baseline_mayoritas_test=base_maj,
                baseline_persistensi_test=base_per,
                df_imp=df_imp,
            )
            simpan_artefak(nama, r_best["model"], metadata_kota, dir_model)

            plot_roc_kota(
                nama,
                tahap_best,
                hasil_stage_best,
                y_te_best,
                os.path.join(dir_grafik, f"roc_{slug}.png"),
            )
            plot_kepentingan_fitur(
                nama,
                tahap_best,
                model_best_nama,
                df_imp,
                os.path.join(dir_grafik, f"kepentingan_fitur_{slug}.png"),
            )

            detail_kota[nama] = {
                "tahap": tahap_best,
                "model_nama": model_best_nama,
                "ambang": r_best["ambang"],
                "y_te": y_te_best,
                "proba_te": r_best["proba_te"],
                "pred_te": r_best["pred_te"],
                "bulan_te": bundel_best.bulan_te,
                "kepentingan_fitur": df_imp,
            }

            ringkasan_baris.append({
                "Kota": nama,
                "Tahap Terbaik": tahap_best,
                "Model Terbaik": model_best_nama,
                "Terkalibrasi": "Ya" if r_best.get("terkalibrasi") else "Tidak",
                "Ambang Val": r_best["ambang"],
                "F1 Val": r_best["val"]["F1"],
                "AUC Val": r_best["val"]["AUC"],
                "Brier Val": r_best["val"]["Brier"],
                "Akurasi Test": r_best["test"]["Accuracy"],
                "Precision Test": r_best["test"]["Precision"],
                "NPV Test": r_best["test"]["NPV"],
                "Recall Test": r_best["test"]["Recall"],
                "F1 Test": r_best["test"]["F1"],
                "F1 Test (0.5)": r_best["test_05"]["F1"],
                "AUC Test": r_best["test"]["AUC"],
                "Brier Test": r_best["test"]["Brier"],
                "F1 Mayoritas": base_maj["F1"],
                "F1 Persistensi": base_per["F1"],
                "Delta F1 vs Persistensi": r_best["test"]["F1"] - base_per["F1"],
            })

        except Exception as e:
            print(f"GAGAL di {nama}: {e}")
            raise

    if not semua_tabel:
        print("Tidak ada kota yang berhasil diproses.")
        return

    df_ablasi = pd.concat(semua_tabel, ignore_index=True)
    df_ringkasan = pd.DataFrame(ringkasan_baris)

    path_ablasi = os.path.join(dir_out, "hasil_ablasi_lengkap.csv")
    df_ablasi.to_csv(path_ablasi, index=False)
    df_ringkasan.to_csv(path_ringkasan, index=False)

    df_banding = _buat_perbandingan_v2(df_ringkasan, path_v2)
    if df_banding is not None:
        df_banding.to_csv(os.path.join(dir_out, "perbandingan_sebelum_sesudah.csv"), index=False)

    plot_ablasi(df_ablasi, urutan_tahap, os.path.join(dir_grafik, "ablasi_semua_kota.png"))
    plot_roc_semua_kota(detail_kota, os.path.join(dir_grafik, "roc_semua_kota.png"))
    plot_confusion_matrix_semua_kota(
        detail_kota, os.path.join(dir_grafik, "confusion_matrix_semua_kota.png")
    )
    plot_kesalahan_bulanan(detail_kota, os.path.join(dir_grafik, "kesalahan_bulanan.png"))

    durasi = time.time() - mulai_ts
    meta_eksperimen = {
        "rain_mm": RAIN_MM,
        "cepat": args.cepat,
        "durasi_detik": durasi,
        "waktu_selesai": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    path_laporan = os.path.join(dir_out, "laporan_eksperimen.md")
    buat_laporan_markdown(
        df_ablasi,
        df_ringkasan,
        detail_kota,
        urutan_tahap,
        meta_eksperimen,
        path_laporan,
        df_banding=df_banding,
    )

    # Hasilkan ringkasan_akurasi.txt secara otomatis
    jalankan_demo(
        kota_list=list(detail_kota.keys()),
        live=False,
        dir_out=dir_out,
        simpan_file=True,
        cetak=False,
    )

    print("\n" + "=" * 72)
    print("RINGKASAN AKHIR (Tahap & Model Dipilih dari Validasi, Skor dari Test)")
    print("=" * 72)
    kolom_ringkas = [
        "Kota", "Tahap Terbaik", "Model Terbaik", "Ambang Val",
        "Akurasi Test", "Precision Test", "NPV Test", "Recall Test",
        "F1 Test", "AUC Test", "Brier Test",
    ]
    print(df_ringkasan[kolom_ringkas].round(4).to_string(index=False))

    if df_banding is not None:
        print("\n" + "=" * 72)
        print("PERBANDINGAN SEBELUM (v2) vs SESUDAH (v3)")
        print("=" * 72)
        print(df_banding.round(4).to_string(index=False))

    print(f"\nSelesai dalam {durasi:.1f} detik.")
    print(f"Tersimpan di folder: {os.path.abspath(dir_out)}")


if __name__ == "__main__":
    main()
