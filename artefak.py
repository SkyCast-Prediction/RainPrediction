import datetime
import json
import os
import shutil

import joblib


def dir_model_dari_out(dir_out="outputs"):
    """Kembalikan direktori penyimpanan artefak model dari folder output utama."""
    return os.path.join(dir_out, "model")


def path_artefak(nama_kota, dir_model):
    """Kembalikan pasangan (model_path, meta_path) untuk satu kota."""
    slug = nama_kota.lower()
    return (
        os.path.join(dir_model, f"{slug}_terbaik.joblib"),
        os.path.join(dir_model, f"{slug}_metadata.json"),
    )


def ada_artefak(nama_kota, dir_model):
    """Periksa apakah pasangan file model dan metadata kota tersedia lengkap."""
    model_path, meta_path = path_artefak(nama_kota, dir_model)
    return os.path.exists(model_path) and os.path.exists(meta_path)


def daftar_kota_siap(daftar_kota, dir_model):
    """Saring daftar kota yang sudah memiliki artefak model & metadata lengkap."""
    return [nama for nama in daftar_kota if ada_artefak(nama, dir_model)]


def normalisasi_params(params):
    """Pastikan seluruh nilai hyperparameter dapat diserialisasi ke JSON."""
    bersih = {}
    for k, v in params.items():
        if hasattr(v, "item"):
            bersih[k] = v.item()
        elif isinstance(v, list):
            bersih[k] = [x.item() if hasattr(x, "item") else x for x in v]
        else:
            bersih[k] = v
    return bersih


def bangun_metadata(
    *,
    kota,
    lat,
    lon,
    tahap_terbaik,
    model_terbaik,
    hasil_model,
    fitur,
    rain_mm,
    jumlah_data,
    rentang_tanggal,
    baseline_mayoritas_test,
    baseline_persistensi_test,
    df_imp,
    diperbarui_pada=None,
):
    """Bangun skema metadata kanonis untuk satu model kota."""
    if diperbarui_pada is None:
        diperbarui_pada = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return {
        "kota": kota,
        "koordinat": {"latitude": lat, "longitude": lon},
        "tahap_terbaik": tahap_terbaik,
        "model_terbaik": model_terbaik,
        "terkalibrasi": bool(hasil_model.get("terkalibrasi", False)),
        "fitur": list(fitur),
        "hyperparameter": normalisasi_params(hasil_model["params"]),
        "ambang_optimal_val": hasil_model["ambang"],
        "ambang_hujan_mm": rain_mm,
        "diperbarui_pada": diperbarui_pada,
        "jumlah_data": dict(jumlah_data),
        "rentang_tanggal": dict(rentang_tanggal),
        "metrik_val": hasil_model["val"],
        "metrik_test": hasil_model["test"],
        "metrik_test_ambang_05": hasil_model["test_05"],
        "baseline_mayoritas_test": baseline_mayoritas_test,
        "baseline_persistensi_test": baseline_persistensi_test,
        "top_5_fitur": df_imp.head(5).to_dict(orient="records"),
    }


def simpan_artefak(nama_kota, model, metadata, dir_model):
    """Simpan model joblib dan metadata JSON secara konsisten ke dir_model."""
    os.makedirs(dir_model, exist_ok=True)
    model_path, meta_path = path_artefak(nama_kota, dir_model)
    joblib.dump(model, model_path)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    return model_path, meta_path


def muat_metadata(nama_kota, dir_model):
    """Muat hanya metadata JSON untuk satu kota."""
    _, meta_path = path_artefak(nama_kota, dir_model)
    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"Metadata untuk {nama_kota} belum ditemukan di {dir_model}/. "
            "Jalankan 'py -3.11 main.py' terlebih dahulu."
        )
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def muat_artefak(nama_kota, dir_model):
    """Muat pasangan (model, metadata) untuk satu kota."""
    model_path, meta_path = path_artefak(nama_kota, dir_model)
    if not os.path.exists(model_path) or not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"Model atau metadata untuk {nama_kota} belum ditemukan di {dir_model}/. "
            "Jalankan 'py -3.11 main.py' terlebih dahulu."
        )
    model = joblib.load(model_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


def arsipkan_artefak(nama_kota, dir_model, stempel):
    """Cadangkan artefak model & metadata lama ke <dir_model>/arsip/ sebelum diganti."""
    slug = nama_kota.lower()
    model_path, meta_path = path_artefak(nama_kota, dir_model)
    dir_arsip = os.path.join(dir_model, "arsip")
    os.makedirs(dir_arsip, exist_ok=True)

    diarsipkan = []
    if os.path.exists(model_path):
        tujuan = os.path.join(dir_arsip, f"{slug}_{stempel}.joblib")
        shutil.copy2(model_path, tujuan)
        diarsipkan.append(tujuan)
    if os.path.exists(meta_path):
        tujuan = os.path.join(dir_arsip, f"{slug}_{stempel}.json")
        shutil.copy2(meta_path, tujuan)
        diarsipkan.append(tujuan)
    return diarsipkan
