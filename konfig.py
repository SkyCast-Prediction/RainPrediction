import os

FOLDER_DATA = "data_v2"

KOTA = {
    "Jakarta": (-6.2146, 106.8451),
    "Bandung": (-6.9175, 107.6191),
    "Medan": (3.5952, 98.6722),
    "Pontianak": (-0.0263, 109.3425),
    "Denpasar": (-8.6500, 115.2167),
}

KOLOM_DASAR = ["tanggal", "tavg", "rh", "rr", "angin_maks", "cerah_jam"]
KOLOM_METEO = [
    "tekanan_msl",
    "tutupan_awan",
    "titik_embun",
    "tmax",
    "tmin",
    "arah_angin",
]


def pilih_kota(daftar_arg=None):
    """Pilih subset kota secara case-insensitive, atau semua kota bila kosong."""
    if not daftar_arg:
        return dict(KOTA)
    peta = {nama.lower(): nama for nama in KOTA}
    hasil = {}
    for item in daftar_arg:
        kunci = item.strip().lower()
        if kunci not in peta:
            valid = ", ".join(KOTA.keys())
            raise ValueError(f"Kota tidak dikenal: '{item}'. Pilihan: {valid}")
        nama_asli = peta[kunci]
        hasil[nama_asli] = KOTA[nama_asli]
    return hasil


def path_data_kota(nama_kota, folder=FOLDER_DATA):
    """Kembalikan path file CSV harian untuk satu kota."""
    return os.path.join(folder, f"{nama_kota.lower()}.csv")
