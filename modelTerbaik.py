import sys

import joblib

from logregHujan import load_and_split
from perbandingan_model import DATA_PATH, load_models, tabel_perbandingan


def main(path):
    _, X_te, _, y_te = load_and_split(path)
    models = load_models()

    hasil = tabel_perbandingan(models, X_te, y_te).drop(index="Baseline")
    urut = hasil.sort_values(["F1", "AUC"], ascending=False)
    print("Peringkat (F1, lalu AUC):")
    print(urut.round(4).to_string())

    best = urut.index[0]
    print(f"\nModel terbaik: {best}")
    print(f"  F1 = {urut.loc[best, 'F1']:.4f} | Recall = {urut.loc[best, 'Recall']:.4f} "
          f"| AUC = {urut.loc[best, 'AUC']:.4f} | Accuracy = {urut.loc[best, 'Accuracy']:.4f}")

    terbaik_akurasi = hasil["Accuracy"].idxmax()
    if terbaik_akurasi != best:
        print(f"Catatan: berdasarkan akurasi saja, yang tertinggi adalah {terbaik_akurasi}.")

    joblib.dump(models[best], "model_best.joblib")
    print("Tersimpan: model_best.joblib")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DATA_PATH)
