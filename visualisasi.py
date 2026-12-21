import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, roc_curve

from data_hujan import DESKRIPSI_TAHAP
from latih import NAMA_BASELINE

LABEL_TAHAP_SINGKAT = {
    "S1_dasar": "S1\n(tavg, rh)",
    "S2_angin": "S2\n(+angin)",
    "S3_cerah": "S3\n(+cerah)",
    "S4_hujan_hari_ini": "S4\n(+rr)",
    "S5_temporal": "S5\n(+temporal)",
    "S6_meteorologi": "S6\n(+meteo)",
}

NAMA_BULAN = [
    "Jan", "Feb", "Mar", "Apr", "Mei", "Jun",
    "Jul", "Agu", "Sep", "Okt", "Nov", "Des",
]

WARNA_KOTA = {
    "Jakarta": "#1f77b4",
    "Bandung": "#ff7f0e",
    "Medan": "#2ca02c",
    "Pontianak": "#d62728",
    "Denpasar": "#9467bd",
}


def _set_gaya():
    plt.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
    })


def plot_ablasi(df_ablasi, urutan_tahap, out_path):
    """Grafik progres F1 Test dan AUC Test antar tahap ablasi untuk semua kota."""
    _set_gaya()
    df_ml = df_ablasi[~df_ablasi["Model"].isin(NAMA_BASELINE)].copy()
    if df_ml.empty:
        return

    df_terpilih = df_ml[df_ml["Terpilih Tahap"] == True].copy()
    if df_terpilih.empty:
        df_terpilih = (
            df_ml.sort_values(["F1 Val", "AUC Val"], ascending=False)
            .drop_duplicates(["Kota", "Tahap"])
        )

    df_pers = df_ablasi[df_ablasi["Model"] == "Baseline (Persistensi)"].drop_duplicates("Kota")
    pers_map = df_pers.set_index("Kota")[["F1 Test", "AUC Test"]].to_dict("index")

    kota_list = list(dict.fromkeys(df_terpilih["Kota"]))
    x_idx = np.arange(len(urutan_tahap))
    x_label = [LABEL_TAHAP_SINGKAT.get(t, t) for t in urutan_tahap]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    for ax, metrik, judul in [
        (axes[0], "F1 Test", "Progres F1 Test per Tahap Ablasi"),
        (axes[1], "AUC Test", "Progres ROC-AUC Test per Tahap Ablasi"),
    ]:
        for kota in kota_list:
            sub = df_terpilih[df_terpilih["Kota"] == kota].set_index("Tahap")
            nilai = [sub.loc[t, metrik] if t in sub.index else np.nan for t in urutan_tahap]
            warna = WARNA_KOTA.get(kota, None)
            ax.plot(x_idx, nilai, marker="o", linewidth=2, label=kota, color=warna)
            if kota in pers_map:
                ax.axhline(
                    pers_map[kota][metrik],
                    linestyle=":",
                    linewidth=1.0,
                    alpha=0.45,
                    color=warna,
                )

        ax.set_xticks(x_idx)
        ax.set_xticklabels(x_label)
        ax.set_ylabel(metrik)
        ax.set_title(judul, fontweight="bold")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        title="Kota (garis titik horizontal = Baseline Persistensi)",
        loc="lower center",
        ncol=min(5, len(labels)),
        bbox_to_anchor=(0.5, -0.10),
        frameon=True,
        fontsize=9,
    )
    fig.suptitle(
        "Ablasi Fitur Progresif (S1–S6) — Model Terpilih Validasi (Skor Data Test)",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc_kota(nama_kota, tahap_terbaik, hasil_stage, y_te, out_path):
    """Kurva ROC seluruh model ML & Ensemble pada tahap terbaik untuk satu kota."""
    if len(np.unique(y_te)) < 2:
        return

    _set_gaya()
    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    for nama, r in hasil_stage.items():
        if nama in NAMA_BASELINE:
            continue
        fpr, tpr, _ = roc_curve(y_te, r["proba_te"])
        auc_val = roc_auc_score(y_te, r["proba_te"])
        lw = 2.6 if nama == "Ensemble Soft-Voting" else 1.8
        ax.plot(fpr, tpr, linewidth=lw, label=f"{nama} (AUC = {auc_val:.4f})")

    if "Baseline (Persistensi)" in hasil_stage:
        pred_p = hasil_stage["Baseline (Persistensi)"]["pred_te"]
        tn, fp, fn, tp = confusion_matrix(y_te, pred_p, labels=[0, 1]).ravel()
        fpr_p = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        tpr_p = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        ax.scatter(
            [fpr_p], [tpr_p],
            color="black", marker="X", s=70, zorder=5,
            label=f"Baseline Persistensi (FPR={fpr_p:.2f}, TPR={tpr_p:.2f})",
        )

    ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Acak (AUC = 0.5000)")
    ax.set_xlabel("False Positive Rate (Tingkat Alarm Palsu)")
    ax.set_ylabel("True Positive Rate (Recall Hujan)")
    ax.set_title(f"Kurva ROC — {nama_kota} ({tahap_terbaik})", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc_semua_kota(detail_kota, out_path):
    """Kurva ROC gabungan untuk model terbaik tiap kota."""
    _set_gaya()
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ada_kurva = False
    for kota, info in detail_kota.items():
        y_te = info["y_te"]
        if len(np.unique(y_te)) < 2:
            continue
        proba_te = info["proba_te"]
        fpr, tpr, _ = roc_curve(y_te, proba_te)
        auc_val = roc_auc_score(y_te, proba_te)
        warna = WARNA_KOTA.get(kota, None)
        label = f"{kota} — {info['model_nama']} [{info['tahap']}] (AUC={auc_val:.4f})"
        ax.plot(fpr, tpr, linewidth=2, color=warna, label=label)
        ada_kurva = True

    if not ada_kurva:
        plt.close(fig)
        return

    ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Acak (AUC = 0.5000)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Perbandingan Kurva ROC Model Terbaik (5 Kota)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.2)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix_semua_kota(detail_kota, out_path):
    """Grid confusion matrix data test untuk model terbaik masing-masing kota."""
    n = len(detail_kota)
    if n == 0:
        return

    cols = min(3, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.2 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for ax, (kota, info) in zip(axes_flat, detail_kota.items()):
        cm = confusion_matrix(info["y_te"], info["pred_te"], labels=[0, 1])
        total_baris = cm.sum(axis=1, keepdims=True)
        persen = np.divide(
            cm, total_baris, out=np.zeros_like(cm, dtype=float), where=total_baris > 0
        )

        ax.imshow(persen, cmap="Blues", vmin=0.0, vmax=1.0)
        for i in range(2):
            for j in range(2):
                warna_teks = "white" if persen[i, j] > 0.55 else "black"
                ax.text(
                    j, i,
                    f"{cm[i, j]}\n({persen[i, j] * 100:.1f}%)",
                    ha="center", va="center", color=warna_teks, fontsize=10, fontweight="bold",
                )
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred: Tidak", "Pred: Hujan"])
        ax.set_yticklabels(["Asli: Tidak", "Asli: Hujan"])
        ax.set_title(
            f"{kota}\n{info['model_nama']} ({info['tahap']}, τ={info['ambang']:.2f})",
            fontsize=9.2,
            fontweight="bold",
        )

    for ax in axes_flat[n:]:
        ax.axis("off")

    fig.suptitle(
        "Confusion Matrix Data Test — Model Terbaik per Kota",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_kepentingan_fitur(nama_kota, tahap_terbaik, nama_model, df_imp, out_path, top_n=12):
    """Diagram batang horizontal kepentingan fitur (permutation importance ΔAUC)."""
    if df_imp is None or df_imp.empty:
        return

    _set_gaya()
    sub = df_imp.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.8, max(3.5, 0.42 * len(sub) + 1.2)))
    warna = WARNA_KOTA.get(nama_kota, "#1f77b4")
    ax.barh(
        sub["fitur"],
        sub["kepentingan_mean"],
        xerr=sub["kepentingan_std"],
        color=warna,
        alpha=0.85,
        capsize=3,
    )
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Penurunan ROC-AUC saat Fitur Diacak (Mean ± Std)")
    ax.set_title(
        f"Kepentingan Fitur — {nama_kota}\n({nama_model}, {tahap_terbaik})",
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_kesalahan_bulanan(detail_kota, out_path):
    """Analisis musiman/bulanan (Jan-Des) data test: proporsi hujan, F1, FPR, dan FNR."""
    n = len(detail_kota)
    if n == 0:
        return

    _set_gaya()
    cols = min(2, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(6.8 * cols, 4.0 * rows))
    axes_flat = np.atleast_1d(axes).ravel()
    bulan_idx = np.arange(1, 13)

    for ax, (kota, info) in zip(axes_flat, detail_kota.items()):
        df_eval = pd.DataFrame({
            "bulan": info["bulan_te"],
            "y": info["y_te"],
            "pred": info["pred_te"],
        })

        f1_bln, fnr_bln, fpr_bln, prop_hujan = [], [], [], []
        for b in bulan_idx:
            sub = df_eval[df_eval["bulan"] == b]
            if sub.empty:
                f1_bln.append(np.nan)
                fnr_bln.append(np.nan)
                fpr_bln.append(np.nan)
                prop_hujan.append(np.nan)
                continue
            y_b, p_b = sub["y"].to_numpy(), sub["pred"].to_numpy()
            prop_hujan.append(float(y_b.mean()))
            f1_bln.append(float(f1_score(y_b, p_b, zero_division=0)))
            tn, fp, fn, tp = confusion_matrix(y_b, p_b, labels=[0, 1]).ravel()
            fnr_bln.append(fn / (fn + tp) if (fn + tp) > 0 else np.nan)
            fpr_bln.append(fp / (fp + tn) if (fp + tn) > 0 else np.nan)

        ax.bar(
            bulan_idx, prop_hujan,
            color="#a6cee3", alpha=0.45, width=0.65,
            label="Proporsi Hari Hujan",
        )
        ax.plot(bulan_idx, f1_bln, marker="o", color="#1f78b4", linewidth=2, label="F1 Bulanan")
        ax.plot(bulan_idx, fnr_bln, marker="s", linestyle="--", color="#e31a1c", linewidth=1.5, label="FNR (Hujan Terlewat)")
        ax.plot(bulan_idx, fpr_bln, marker="^", linestyle=":", color="#ff7f00", linewidth=1.5, label="FPR (Alarm Palsu)")

        ax.set_ylim(-0.03, 1.06)
        ax.set_xticks(bulan_idx)
        ax.set_xticklabels(NAMA_BULAN)
        ax.set_ylabel("Skor / Proporsi")
        ax.set_title(
            f"{kota} — {info['model_nama']} ({info['tahap']})",
            fontweight="bold",
        )

    for ax in axes_flat[n:]:
        ax.axis("off")

    handles, labels = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        bbox_to_anchor=(0.5, -0.04),
        frameon=True,
        fontsize=9.5,
    )
    fig.suptitle(
        "Analisis Kinerja & Kesalahan Bulanan (Musiman) pada Data Test",
        fontsize=12,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


from ringkasan import format_ringkasan_akurasi  # re-export untuk kompatibilitas


def _df_ke_markdown(df):
    """Konversi DataFrame menjadi tabel Markdown tanpa ketergantungan tabulate."""
    kolom = list(df.columns)
    baris = [
        "| " + " | ".join(str(k) for k in kolom) + " |",
        "| " + " | ".join(["---"] * len(kolom)) + " |",
    ]
    for _, row in df.iterrows():
        sel = []
        for val in row:
            if isinstance(val, float):
                sel.append("NaN" if np.isnan(val) else f"{val:.4f}")
            else:
                sel.append(str(val))
        baris.append("| " + " | ".join(sel) + " |")
    return "\n".join(baris)


def buat_laporan_markdown(
    df_ablasi,
    df_ringkasan,
    detail_kota,
    urutan_tahap,
    meta,
    out_path,
    df_banding=None,
):
    """Tulis laporan ringkasan eksperimen lengkap dalam format Markdown berbahasa Indonesia."""
    lines = [
        "# Laporan Eksperimen Prediksi Hujan Harian (5 Kota Indonesia)",
        "",
        "## 1. Ringkasan Metodologi",
        f"- **Target**: Klasifikasi biner hujan hari berikutnya (`rr` besok `>= {meta['rain_mm']} mm`).",
        "- **Pembagian Data**: Kronologis `60%` Train / `20%` Validasi / `20%` Test tanpa pengacakan.",
        "- **Pencegahan Kebocoran Data & Kalibrasi**:",
        "  - Reindex kalender harian penuh sebelum pergeseran label (`shift(-1)`) dan perhitungan fitur lag/rolling/EWMA/streak.",
        "  - Seluruh tahap ablasi (`S1`–`S6`) dievaluasi pada himpunan tanggal yang identik.",
        "  - Hiperparameter dicari hanya pada data Train (`TimeSeriesSplit` 5 fold, metrik **ROC-AUC**).",
        "  - Kalibrasi probabilitas (Platt sigmoid via `TimeSeriesSplit`) dan **Ensemble Soft-Voting** (top-3 model validasi) divalidasi ketat di `X_val`.",
        "  - Ambang probabilitas (`τ`) dioptimasi khusus di data Validasi (target **F1**), lalu model terbaik dilatih ulang pada `Train + Val` dan diuji sekali di data Test.",
        f"- **Mode Tuning**: `{'Cepat (--cepat)' if meta['cepat'] else 'Penuh'}`.",
        f"- **Waktu Eksekusi**: {meta['waktu_selesai']} (durasi {meta['durasi_detik']:.1f} detik).",
        "",
        "### Tahap Ablasi Fitur",
    ]
    for t in urutan_tahap:
        lines.append(f"- **{t}**: {DESKRIPSI_TAHAP.get(t, t)}")

    lines.extend([
        "",
        "## 2. Ringkasan Model Terbaik per Kota (Data Test)",
        "Pemilihan tahap dan model dilakukan murni berdasarkan skor **Validasi** (`F1 Val`, lalu `AUC Val`, lalu `Brier Val`).",
        "",
        _df_ke_markdown(df_ringkasan),
        "",
    ])

    if df_banding is not None and not df_banding.empty:
        lines.extend([
            "## 3. Perbandingan Sebelum vs. Sesudah (Baseline v2 → Upgrade v3)",
            "Nilai positif pada `ΔAkurasi`, `ΔF1`, `ΔAUC` dan nilai negatif pada `ΔBrier` menunjukkan peningkatan kinerja.",
            "",
            _df_ke_markdown(df_banding),
            "",
        ])

    df_ml = df_ablasi[df_ablasi["Terpilih Tahap"] == True].copy()
    if not df_ml.empty:
        lines.extend([
            "## 4. Progres Ablasi Fitur (S1 → S6) pada Data Test",
            "",
        ])
        pivot_rows = []
        for kota in detail_kota.keys():
            sub = df_ml[df_ml["Kota"] == kota].set_index("Tahap")
            row = {"Kota": kota}
            for t in urutan_tahap:
                if t in sub.index:
                    f1_v = sub.loc[t, "F1 Test"]
                    auc_v = sub.loc[t, "AUC Test"]
                    row[f"{t} (F1 / AUC)"] = f"{f1_v:.4f} / {auc_v:.4f}"
                else:
                    row[f"{t} (F1 / AUC)"] = "-"
            pivot_rows.append(row)
        lines.append(_df_ke_markdown(pd.DataFrame(pivot_rows)))
        lines.append("")

    lines.extend([
        "## 5. Top-5 Fitur Terpenting per Kota (Permutation Importance ΔAUC)",
        "",
    ])
    for kota, info in detail_kota.items():
        df_imp = info.get("kepentingan_fitur")
        lines.append(f"### {kota} — {info['model_nama']} ({info['tahap']})")
        if df_imp is not None and not df_imp.empty:
            top5 = df_imp.head(5).copy()
            top5.columns = ["Fitur", "ΔAUC Mean", "ΔAUC Std"]
            lines.append(_df_ke_markdown(top5))
        else:
            lines.append("_Kepentingan fitur tidak tersedia._")
        lines.append("")

    lines.extend([
        "## 6. Grafik & Artefak Tersimpan",
        "- `hasil_ablasi_lengkap.csv` — Seluruh metrik kota × tahap × model.",
        "- `ringkasan_model_terbaik.csv` — Ringkasan model pemenang validasi (termasuk NPV & Brier).",
        "- `perbandingan_sebelum_sesudah.csv` — Perbandingan langsung terhadap baseline v2.",
        "- `ringkasan_akurasi.txt` — Ringkasan prediksi besok & akurasi dalam bahasa alami.",
        "- `model/<kota>_terbaik.joblib` & `model/<kota>_metadata.json` — Model final terkalibrasi dan metadata.",
        "- `grafik/ablasi_semua_kota.png` — Progres F1 & AUC lintas tahap ablasi (`S1`–`S6`).",
        "- `grafik/roc_semua_kota.png` & `grafik/roc_<kota>.png` — Kurva ROC data test.",
        "- `grafik/confusion_matrix_semua_kota.png` — Confusion matrix 5 kota.",
        "- `grafik/kepentingan_fitur_<kota>.png` — Permutation importance per kota.",
        "- `grafik/kesalahan_bulanan.png` — Analisis kinerja & kesalahan musiman (Jan–Des).",
        "",
    ])

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
