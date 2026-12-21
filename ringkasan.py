def format_ringkasan_akurasi(daftar_prediksi, mode_label, waktu_str):
    """
    Susun teks prediksi & akurasi berbahasa Indonesia yang mudah dibaca untuk
    demo cepat dan disimpan ke outputs/ringkasan_akurasi.txt.
    """
    garis = "=" * 78
    lines = [
        garis,
        "RINGKASAN PREDIKSI HUJAN & AKURASI TERVERIFIKASI (5 KOTA INDONESIA)",
        garis,
        f"Mode       : {mode_label}",
        f"Diperbarui : {waktu_str}",
        "",
        "--- PREDIKSI HUJAN BESOK ---",
    ]

    for item in daftar_prediksi:
        kota = item["kota"]
        prob_pct = round(item["proba"] * 100)
        ambang_pct = round(item["ambang"] * 100)
        keputusan = "HUJAN" if item["prediksi"] == 1 else "TIDAK HUJAN"
        tgl_target = item["tanggal_target"]
        lines.append(
            f"{kota:<10} : {prob_pct:>3d}% kemungkinan HUJAN besok ({tgl_target}) "
            f"-> Prediksi: {keputusan:<11} (ambang {ambang_pct}%)"
        )

    lines.extend([
        "",
        "--- AKURASI TERVERIFIKASI PADA DATA TEST ---",
    ])

    for item in daftar_prediksi:
        meta = item["metadata"]
        mt = meta["metrik_test"]
        acc = mt["Accuracy"] * 100.0
        prec = mt["Precision"] * 100.0
        npv = mt.get("NPV", 0.0) * 100.0
        rec = mt["Recall"] * 100.0
        f1_v = mt["F1"]
        auc_v = mt["AUC"]
        brier_v = mt["Brier"]
        kal = "Ya" if meta.get("terkalibrasi") else "Tidak"
        rentang = meta.get("rentang_tanggal", {}).get("test", ["-", "-"])

        lines.append(
            f"[{item['kota']}] {meta['model_terbaik']} ({meta['tahap_terbaik']}) | "
            f"Kalibrasi: {kal} | Test: {rentang[0]} s.d. {rentang[1]} | "
            f"F1={f1_v:.4f} | AUC={auc_v:.4f} | Brier={brier_v:.4f}"
        )
        lines.append(
            f"  Akurasi keseluruhan: {acc:.1f}% | "
            f"Jika diprediksi HUJAN, tepat {prec:.1f}% (Precision) | "
            f"Jika diprediksi TIDAK HUJAN, tepat {npv:.1f}% (NPV) | "
            f"Menangkap {rec:.1f}% kejadian hujan (Recall)."
        )

    lines.append(garis)
    return "\n".join(lines) + "\n"
