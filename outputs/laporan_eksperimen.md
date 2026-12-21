# Laporan Eksperimen Prediksi Hujan Harian (5 Kota Indonesia)

## 1. Ringkasan Metodologi
- **Target**: Klasifikasi biner hujan hari berikutnya (`rr` besok `>= 1.0 mm`).
- **Pembagian Data**: Kronologis `60%` Train / `20%` Validasi / `20%` Test tanpa pengacakan.
- **Pencegahan Kebocoran Data & Kalibrasi**:
  - Reindex kalender harian penuh sebelum pergeseran label (`shift(-1)`) dan perhitungan fitur lag/rolling/EWMA/streak.
  - Seluruh tahap ablasi (`S1`–`S6`) dievaluasi pada himpunan tanggal yang identik.
  - Hiperparameter dicari hanya pada data Train (`TimeSeriesSplit` 5 fold, metrik **ROC-AUC**).
  - Kalibrasi probabilitas (Platt sigmoid via `TimeSeriesSplit`) dan **Ensemble Soft-Voting** (top-3 model validasi) divalidasi ketat di `X_val`.
  - Ambang probabilitas (`τ`) dioptimasi khusus di data Validasi (target **F1**), lalu model terbaik dilatih ulang pada `Train + Val` dan diuji sekali di data Test.
- **Mode Tuning**: `Penuh`.
- **Waktu Eksekusi**: 2026-12-21 18:36:14 (durasi 674.9 detik).

### Tahap Ablasi Fitur
- **S1_dasar**: Suhu & kelembapan (tavg, rh)
- **S2_angin**: + Kecepatan angin maks (angin_maks)
- **S3_cerah**: + Lama penyinaran (cerah_jam)
- **S4_hujan_hari_ini**: + Curah & status hujan hari ini (rr)
- **S5_temporal**: + Lag, rolling 3/7 hari, delta, & musiman
- **S6_meteorologi**: + Tekanan, awan, titik embun, rentang suhu, streak, arah angin & EWMA

## 2. Ringkasan Model Terbaik per Kota (Data Test)
Pemilihan tahap dan model dilakukan murni berdasarkan skor **Validasi** (`F1 Val`, lalu `AUC Val`, lalu `Brier Val`).

| Kota | Tahap Terbaik | Model Terbaik | Terkalibrasi | Ambang Val | F1 Val | AUC Val | Brier Val | Akurasi Test | Precision Test | NPV Test | Recall Test | F1 Test | F1 Test (0.5) | AUC Test | Brier Test | F1 Mayoritas | F1 Persistensi | Delta F1 vs Persistensi |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Jakarta | S6_meteorologi | Ensemble Soft-Voting | Tidak | 0.3700 | 0.8920 | 0.8734 | 0.1195 | 0.8217 | 0.8422 | 0.7034 | 0.9427 | 0.8896 | 0.8753 | 0.8149 | 0.1357 | 0.8648 | 0.8556 | 0.0340 |
| Bandung | S6_meteorologi | XGBoost | Tidak | 0.4900 | 0.8596 | 0.8631 | 0.1418 | 0.7537 | 0.7776 | 0.6981 | 0.8567 | 0.8152 | 0.8150 | 0.8013 | 0.1717 | 0.7763 | 0.7889 | 0.0263 |
| Medan | S6_meteorologi | Ensemble Soft-Voting | Tidak | 0.5000 | 0.9425 | 0.7781 | 0.0889 | 0.9187 | 0.9220 | 0.6190 | 0.9956 | 0.9574 | 0.9574 | 0.7324 | 0.0739 | 0.9563 | 0.9374 | 0.0200 |
| Pontianak | S6_meteorologi | XGBoost | Tidak | 0.4800 | 0.9036 | 0.8233 | 0.1212 | 0.8131 | 0.8248 | 0.7122 | 0.9610 | 0.8877 | 0.8875 | 0.8026 | 0.1350 | 0.8694 | 0.8550 | 0.0328 |
| Denpasar | S5_temporal | Gradient Boosting | Tidak | 0.3300 | 0.8691 | 0.7969 | 0.1520 | 0.7603 | 0.7577 | 0.7898 | 0.9765 | 0.8533 | 0.8528 | 0.8074 | 0.1527 | 0.8332 | 0.8272 | 0.0262 |

## 3. Perbandingan Sebelum vs. Sesudah (Baseline v2 → Upgrade v3)
Nilai positif pada `ΔAkurasi`, `ΔF1`, `ΔAUC` dan nilai negatif pada `ΔBrier` menunjukkan peningkatan kinerja.

| Kota | Model v3 | Acc v2 | Acc v3 | ΔAcc | F1 v2 | F1 v3 | ΔF1 | AUC v2 | AUC v3 | ΔAUC | Brier v2 | Brier v3 | ΔBrier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Jakarta | Ensemble Soft-Voting (S6_meteorologi) | 0.8404 | 0.8217 | -0.0186 | 0.9046 | 0.8896 | -0.0150 | 0.8090 | 0.8149 | 0.0060 | 0.1272 | 0.1357 | 0.0085 |
| Bandung | XGBoost (S6_meteorologi) | 0.7466 | 0.7537 | 0.0071 | 0.8234 | 0.8152 | -0.0081 | 0.7975 | 0.8013 | 0.0038 | 0.1686 | 0.1717 | 0.0031 |
| Medan | Ensemble Soft-Voting (S6_meteorologi) | 0.9136 | 0.9187 | 0.0051 | 0.9545 | 0.9574 | 0.0028 | 0.7457 | 0.7324 | -0.0132 | 0.0740 | 0.0739 | -0.0001 |
| Pontianak | XGBoost (S6_meteorologi) | 0.8024 | 0.8131 | 0.0107 | 0.8816 | 0.8877 | 0.0061 | 0.7650 | 0.8026 | 0.0376 | 0.1410 | 0.1350 | -0.0059 |
| Denpasar | Gradient Boosting (S5_temporal) | 0.7545 | 0.7603 | 0.0058 | 0.8539 | 0.8533 | -0.0006 | 0.7889 | 0.8074 | 0.0184 | 0.1548 | 0.1527 | -0.0021 |

## 4. Progres Ablasi Fitur (S1 → S6) pada Data Test

| Kota | S1_dasar (F1 / AUC) | S2_angin (F1 / AUC) | S3_cerah (F1 / AUC) | S4_hujan_hari_ini (F1 / AUC) | S5_temporal (F1 / AUC) | S6_meteorologi (F1 / AUC) |
| --- | --- | --- | --- | --- | --- | --- |
| Jakarta | 0.8738 / 0.7760 | 0.8771 / 0.7826 | 0.8670 / 0.7863 | 0.8866 / 0.7964 | 0.8797 / 0.8106 | 0.8896 / 0.8149 |
| Bandung | 0.7980 / 0.7496 | 0.8023 / 0.7514 | 0.7995 / 0.7723 | 0.8097 / 0.7954 | 0.8177 / 0.8026 | 0.8152 / 0.8013 |
| Medan | 0.9484 / 0.6770 | 0.9554 / 0.6781 | 0.9560 / 0.6790 | 0.9567 / 0.7175 | 0.9564 / 0.7351 | 0.9574 / 0.7324 |
| Pontianak | 0.8799 / 0.7404 | 0.8667 / 0.7332 | 0.8703 / 0.7502 | 0.8865 / 0.7661 | 0.8877 / 0.7942 | 0.8877 / 0.8026 |
| Denpasar | 0.8332 / 0.7596 | 0.8362 / 0.7524 | 0.8338 / 0.7536 | 0.8504 / 0.8011 | 0.8533 / 0.8074 | 0.8514 / 0.8099 |

## 5. Top-5 Fitur Terpenting per Kota (Permutation Importance ΔAUC)

### Jakarta — Ensemble Soft-Voting (S6_meteorologi)
| Fitur | ΔAUC Mean | ΔAUC Std |
| --- | --- | --- |
| doy_cos | 0.0123 | 0.0033 |
| rr | 0.0113 | 0.0022 |
| tavg_rh_interaksi | 0.0050 | 0.0028 |
| titik_embun | 0.0037 | 0.0014 |
| rh_delta1 | 0.0021 | 0.0009 |

### Bandung — XGBoost (S6_meteorologi)
| Fitur | ΔAUC Mean | ΔAUC Std |
| --- | --- | --- |
| rr | 0.0537 | 0.0064 |
| doy_cos | 0.0096 | 0.0007 |
| titik_embun | 0.0063 | 0.0019 |
| tavg_rh_interaksi | 0.0040 | 0.0014 |
| cerah_jam | 0.0024 | 0.0012 |

### Medan — Ensemble Soft-Voting (S6_meteorologi)
| Fitur | ΔAUC Mean | ΔAUC Std |
| --- | --- | --- |
| rr | 0.0175 | 0.0046 |
| rr_ewma3 | 0.0069 | 0.0041 |
| doy_cos | 0.0055 | 0.0018 |
| depresi_embun | 0.0028 | 0.0049 |
| tekanan_roll7_dev | 0.0023 | 0.0019 |

### Pontianak — XGBoost (S6_meteorologi)
| Fitur | ΔAUC Mean | ΔAUC Std |
| --- | --- | --- |
| rr | 0.0736 | 0.0082 |
| doy_cos | 0.0257 | 0.0043 |
| arah_angin_sin | 0.0090 | 0.0021 |
| arah_angin_cos | 0.0059 | 0.0014 |
| tekanan_roll7_dev | 0.0048 | 0.0015 |

### Denpasar — Gradient Boosting (S5_temporal)
| Fitur | ΔAUC Mean | ΔAUC Std |
| --- | --- | --- |
| rr | 0.1626 | 0.0142 |
| tavg_rh_interaksi | 0.0099 | 0.0017 |
| tavg_delta1 | 0.0034 | 0.0006 |
| rr_roll7_sum | 0.0023 | 0.0020 |
| doy_cos | 0.0023 | 0.0021 |

## 6. Grafik & Artefak Tersimpan
- `hasil_ablasi_lengkap.csv` — Seluruh metrik kota × tahap × model.
- `ringkasan_model_terbaik.csv` — Ringkasan model pemenang validasi (termasuk NPV & Brier).
- `perbandingan_sebelum_sesudah.csv` — Perbandingan langsung terhadap baseline v2.
- `ringkasan_akurasi.txt` — Ringkasan prediksi besok & akurasi dalam bahasa alami.
- `model/<kota>_terbaik.joblib` & `model/<kota>_metadata.json` — Model final terkalibrasi dan metadata.
- `grafik/ablasi_semua_kota.png` — Progres F1 & AUC lintas tahap ablasi (`S1`–`S6`).
- `grafik/roc_semua_kota.png` & `grafik/roc_<kota>.png` — Kurva ROC data test.
- `grafik/confusion_matrix_semua_kota.png` — Confusion matrix 5 kota.
- `grafik/kepentingan_fitur_<kota>.png` — Permutation importance per kota.
- `grafik/kesalahan_bulanan.png` — Analisis kinerja & kesalahan musiman (Jan–Des).
