import argparse
import datetime
import os
import time

import pandas as pd

from artefak import (
    ada_artefak,
    arsipkan_artefak,
    bangun_metadata,
    daftar_kota_siap,
    dir_model_dari_out,
    muat_artefak,
    muat_metadata,
    simpan_artefak,
)
from data_hujan import RAIN_MM, load_split_bundle
from demo_prediksi import jalankan_demo
from download_v2 import perbarui_inkremental
from konfig import FOLDER_DATA, KOTA, path_data_kota, pilih_kota
from latih import hitung_kepentingan_fitur, latih_semua, skor_dari_proba


def _cek_promosi(
    nama_kota,
    dir_model,
    fitur_baru,
    X_va,
    y_va,
    val_baru,
    base_per_val,
    paksa_promosi=False,
):
    """
    Gerbang promosi aman (safe promotion check):
    - Jika belum ada model lama -> promosikan.
    - Jika fitur lama sama dengan fitur baru -> evaluasi model lama secara langsung
      pada jendela validasi baru (apples-to-apples) bila memungkinkan, atau bandingkan
      dengan metrik validasi di metadata.
    - Promosikan hanya jika F1, AUC, dan Brier validasi membaik atau setara tanpa regresi.
    """
    if not ada_artefak(nama_kota, dir_model):
        return True, "Model awal (belum ada model sebelumnya).", None

    meta_lama = muat_metadata(nama_kota, dir_model)

    if paksa_promosi:
        return True, "Dipromosikan paksa (--paksa-promosi).", meta_lama

    fitur_lama = meta_lama.get("fitur", [])
    ref_val = dict(meta_lama.get("metrik_val", {}))

    if fitur_lama == list(fitur_baru):
        # Evaluasi langsung model lama di data validasi baru agar pembandingan adil
        try:
            model_lama, _ = muat_artefak(nama_kota, dir_model)
            ambang_lama = float(meta_lama.get("ambang_optimal_val", 0.50))
            proba_lama = model_lama.predict_proba(X_va)[:, 1]
            # Catatan: model lama mungkin dilatih mencakup sebagian data ini jika split bergeser,
            # jadi kita pakai nilai minimum antara metadata historis & evaluasi ulang untuk menghindari bias.
            m_lama_va, _ = skor_dari_proba(y_va, proba_lama, ambang=ambang_lama)
            ref_f1 = min(ref_val.get("F1", m_lama_va["F1"]), m_lama_va["F1"])
            ref_auc = min(ref_val.get("AUC", m_lama_va["AUC"]), m_lama_va["AUC"])
            ref_brier = max(ref_val.get("Brier", m_lama_va["Brier"]), m_lama_va["Brier"])
        except Exception:
            ref_f1 = float(ref_val.get("F1", 0.0))
            ref_auc = float(ref_val.get("AUC", 0.5))
            ref_brier = float(ref_val.get("Brier", 1.0))
    else:
        # Skema fitur baru (mis. upgrade v2 -> v3): pastikan menang atas persistensi & tidak regresi
        if val_baru["F1"] < base_per_val["F1"]:
            return (
                False,
                f"Ditolak: F1 Val ({val_baru['F1']:.4f}) masih di bawah Baseline Persistensi ({base_per_val['F1']:.4f}).",
                meta_lama,
            )
        ref_f1 = float(ref_val.get("F1", 0.0))
        ref_auc = float(ref_val.get("AUC", 0.5))
        ref_brier = float(ref_val.get("Brier", 1.0))

    f1_ok = val_baru["F1"] >= ref_f1 - 0.002
    auc_ok = val_baru["AUC"] >= ref_auc - 0.002
    brier_ok = val_baru["Brier"] <= ref_brier + 0.005

    ada_peningkatan = (
        val_baru["F1"] >= ref_f1 - 1e-6
        or val_baru["AUC"] >= ref_auc + 0.001
        or val_baru["Brier"] <= ref_brier - 0.001
    )

    if f1_ok and auc_ok and brier_ok and ada_peningkatan:
        alasan = (
            f"Membaik/setara di validasi: F1 {ref_f1:.4f}->{val_baru['F1']:.4f}, "
            f"AUC {ref_auc:.4f}->{val_baru['AUC']:.4f}, "
            f"Brier {ref_brier:.4f}->{val_baru['Brier']:.4f}."
        )
        return True, alasan, meta_lama

    alasan = (
        f"Dipertahankan model lama (tidak memenuhi syarat promosi): "
        f"F1 {ref_f1:.4f} vs {val_baru['F1']:.4f}, "
        f"AUC {ref_auc:.4f} vs {val_baru['AUC']:.4f}, "
        f"Brier {ref_brier:.4f} vs {val_baru['Brier']:.4f}."
    )
    return False, alasan, meta_lama


def _catat_riwayat(baris_list, path_riwayat):
    """Tambahkan catatan hasil pelatihan ke outputs/riwayat_pelatihan.csv."""
    if not baris_list:
        return
    df_baru = pd.DataFrame(baris_list)
    os.makedirs(os.path.dirname(path_riwayat) or ".", exist_ok=True)
    if os.path.exists(path_riwayat):
        df_lama = pd.read_csv(path_riwayat)
        df_gabung = pd.concat([df_lama, df_baru], ignore_index=True)
    else:
        df_gabung = df_baru
    df_gabung.to_csv(path_riwayat, index=False)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Pipeline pelatihan mandiri (auto-retraining) dengan pembaruan data inkremental & promosi aman."
    )
    parser.add_argument(
        "--kota",
        nargs="+",
        default=None,
        help="Pilih kota tertentu (mis. --kota Jakarta Bandung). Default: semua 5 kota.",
    )
    parser.add_argument(
        "--tahap",
        default="S6_meteorologi",
        help="Tahap fitur yang dilatih (default: S6_meteorologi).",
    )
    parser.add_argument(
        "--cepat",
        action="store_true",
        help="Gunakan ruang hyperparameter ringkas untuk pengujian cepat.",
    )
    parser.add_argument(
        "--paksa-latih",
        action="store_true",
        help="Tetap latih ulang meskipun tidak ada baris data cuaca baru.",
    )
    parser.add_argument(
        "--paksa-promosi",
        action="store_true",
        help="Promosikan model baru tanpa gerbang regresi (tetap mengarsipkan model lama).",
    )
    parser.add_argument(
        "--output",
        default="outputs",
        help="Folder penyimpanan model, arsip, riwayat, dan ringkasan_akurasi.txt (default: outputs).",
    )
    args = parser.parse_args(argv)

    mulai_ts = time.time()
    waktu_jalankan = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    stempel = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    kota_map = pilih_kota(args.kota)
    dir_out = args.output
    dir_model = dir_model_dari_out(dir_out)
    path_riwayat = os.path.join(dir_out, "riwayat_pelatihan.csv")
    os.makedirs(FOLDER_DATA, exist_ok=True)
    os.makedirs(dir_model, exist_ok=True)

    print("=" * 72)
    print("AUTO-RETRAINING PIPELINE — RAIN PREDICTION")
    print("=" * 72)
    print(f"Waktu : {waktu_jalankan}")
    print(f"Kota  : {', '.join(kota_map.keys())}")
    print(f"Tahap : {args.tahap} | Mode: {'Cepat' if args.cepat else 'Penuh'}")

    catatan_riwayat = []

    for nama, (lat, lon) in kota_map.items():
        path_csv = path_data_kota(nama, folder=FOLDER_DATA)

        print("\n" + "-" * 72)
        print(f"[{nama}] 1. Sinkronisasi data inkremental...")
        baris_baru, unduh_penuh = perbarui_inkremental(nama, lat, lon, path_csv)

        model_ada = ada_artefak(nama, dir_model)
        perlu_latih = (baris_baru > 0) or unduh_penuh or (not model_ada) or args.paksa_latih

        if not perlu_latih:
            print(f"[{nama}] Tidak ada data baru dan model sudah tersedia -> lewati pelatihan ulang.")
            catatan_riwayat.append({
                "waktu": waktu_jalankan,
                "kota": nama,
                "baris_baru": 0,
                "tahap": args.tahap,
                "model_kandidat": "-",
                "f1_val": float("nan"),
                "auc_val": float("nan"),
                "brier_val": float("nan"),
                "acc_test": float("nan"),
                "f1_test": float("nan"),
                "auc_test": float("nan"),
                "brier_test": float("nan"),
                "status_promosi": "DILEWATI",
                "alasan": "Data sudah mutakhir (0 baris baru).",
            })
            continue

        print(f"[{nama}] 2. Melatih ulang kandidat model pada {args.tahap}...")
        bundel = load_split_bundle(path_csv, tahap=args.tahap)

        hasil, terpilih = latih_semua(
            bundel.X_tr, bundel.X_va, bundel.X_te,
            bundel.y_tr, bundel.y_va, bundel.y_te,
            persist_tr=bundel.persist_tr,
            persist_va=bundel.persist_va,
            persist_te=bundel.persist_te,
            cepat=args.cepat,
        )
        r_best = hasil[terpilih]
        base_maj = hasil["Baseline (Mayoritas)"]["test"]
        base_per_val = hasil["Baseline (Persistensi)"]["val"]
        base_per_test = hasil["Baseline (Persistensi)"]["test"]

        print(
            f"[{nama}] Kandidat terbaik: {terpilih} (Ambang={r_best['ambang']:.2f}) | "
            f"Val: F1={r_best['val']['F1']:.4f}, AUC={r_best['val']['AUC']:.4f}, Brier={r_best['val']['Brier']:.4f} | "
            f"Test: Acc={r_best['test']['Accuracy']:.4f}, F1={r_best['test']['F1']:.4f}, AUC={r_best['test']['AUC']:.4f}"
        )

        promosi, alasan, _ = _cek_promosi(
            nama,
            dir_model,
            list(bundel.X_te.columns),
            bundel.X_va,
            bundel.y_va,
            r_best["val"],
            base_per_val,
            paksa_promosi=args.paksa_promosi,
        )

        if promosi:
            arsip_files = arsipkan_artefak(nama, dir_model, stempel)
            if arsip_files:
                print(f"[{nama}] Model lama diarsipkan ke outputs/model/arsip/")

            n_rep = 5 if args.cepat else 10
            df_imp = hitung_kepentingan_fitur(
                r_best["model"], bundel.X_te, bundel.y_te.to_numpy(), n_repeats=n_rep
            )
            metadata_baru = bangun_metadata(
                kota=nama,
                lat=lat,
                lon=lon,
                tahap_terbaik=args.tahap,
                model_terbaik=terpilih,
                hasil_model=r_best,
                fitur=bundel.X_te.columns,
                rain_mm=RAIN_MM,
                jumlah_data=bundel.jumlah_data,
                rentang_tanggal=bundel.rentang_tanggal,
                baseline_mayoritas_test=base_maj,
                baseline_persistensi_test=base_per_test,
                df_imp=df_imp,
                diperbarui_pada=waktu_jalankan,
            )
            simpan_artefak(nama, r_best["model"], metadata_baru, dir_model)

            status = "DIPROMOSIKAN"
            print(f"[{nama}] STATUS: {status} — {alasan}")
        else:
            status = "DITOLAK"
            print(f"[{nama}] STATUS: {status} — {alasan}")

        catatan_riwayat.append({
            "waktu": waktu_jalankan,
            "kota": nama,
            "baris_baru": int(baris_baru),
            "tahap": args.tahap,
            "model_kandidat": terpilih,
            "f1_val": round(r_best["val"]["F1"], 4),
            "auc_val": round(r_best["val"]["AUC"], 4),
            "brier_val": round(r_best["val"]["Brier"], 4),
            "acc_test": round(r_best["test"]["Accuracy"], 4),
            "f1_test": round(r_best["test"]["F1"], 4),
            "auc_test": round(r_best["test"]["AUC"], 4),
            "brier_test": round(r_best["test"]["Brier"], 4),
            "status_promosi": status,
            "alasan": alasan,
        })

    _catat_riwayat(catatan_riwayat, path_riwayat)
    print(f"\nRiwayat pelatihan dicatat di: {os.path.abspath(path_riwayat)}")

    # Regenerasi otomatis outputs/ringkasan_akurasi.txt untuk semua kota yang sudah punya model
    kota_siap = daftar_kota_siap(KOTA, dir_model)
    if kota_siap:
        print("\nMemperbarui outputs/ringkasan_akurasi.txt secara otomatis...")
        jalankan_demo(kota_list=kota_siap, live=False, dir_out=dir_out, simpan_file=True, cetak=False)
        print(f"Tersimpan: {os.path.abspath(os.path.join(dir_out, 'ringkasan_akurasi.txt'))}")

    print(f"\nAuto-retraining selesai dalam {time.time() - mulai_ts:.1f} detik.")


if __name__ == "__main__":
    main()
