import json
import os
import urllib.parse
import urllib.request
from datetime import datetime
from zoneinfo import ZoneInfo

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="SkyCast", layout="centered")

MODEL_PATH = "model_logreg.joblib"
KOTA = {
    "Jakarta": (-6.2146, 106.8451),
    "Bandung": (-6.9175, 107.6191),
    "Medan": (3.5952, 98.6722),
    "Pontianak": (-0.0263, 109.3425),
    "Denpasar": (-8.65, 115.2167),
}
HARI = ["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"]

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;600;800&display=swap');
html, body, [class*="css"] { font-family: 'Poppins', sans-serif; }
.stApp { background: linear-gradient(165deg, #062C83, #0753C9 55%, #1685EE); color: white; }
header[data-testid="stHeader"] { background: transparent; }
.stApp p, .stApp label, .stApp h1, .stApp h3 { color: white; }
.stApp [data-baseweb="select"] * { color: #173A78; }
.stButton > button, .stDownloadButton > button { background: #FFD65A; border: none; border-radius: 30px; }
.stButton > button p, .stDownloadButton > button p { color: #173A78; font-weight: 600; }
.hero { text-align: center; padding: 20px 0; }
.temp { font-size: 96px; font-weight: 800; line-height: 1.1; }
.cond { font-size: 20px; }
.rain { margin-top: 14px; font-size: 26px; font-weight: 600; color: #FFD65A; }
.row { display: flex; gap: 8px; overflow-x: auto; }
.cell { flex: 1; min-width: 82px; text-align: center; padding: 12px 6px;
        border-radius: 14px; background: rgba(255,255,255,.12); }
.awan { position: fixed; left: 0; width: 180px; height: 55px; border-radius: 60px;
        background: white; opacity: .16; pointer-events: none; animation: jalan 90s linear infinite; }
.awan::before, .awan::after { content: ""; position: absolute; background: white; border-radius: 50%; }
.awan::before { width: 85px; height: 85px; left: 28px; top: -40px; }
.awan::after { width: 60px; height: 60px; right: 25px; top: -25px; }
.a1 { top: 14%; }
.a2 { top: 45%; scale: .7; animation-duration: 130s; animation-delay: -60s; }
.a3 { top: 75%; scale: 1.3; animation-duration: 110s; animation-delay: -25s; }
@keyframes jalan { from { transform: translateX(-300px); } to { transform: translateX(130vw); } }
</style>
<div class="awan a1"></div><div class="awan a2"></div><div class="awan a3"></div>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None


@st.cache_data(ttl=600, show_spinner="Mengambil data cuaca...")
def ambil_cuaca(lat, lon):
    params = urllib.parse.urlencode({
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,relative_humidity_2m,weather_code",
        "daily": "temperature_2m_mean,relative_humidity_2m_mean,"
                 "temperature_2m_max,temperature_2m_min",
        "timezone": "auto",
        "forecast_days": 7,
    })
    url = f"https://api.open-meteo.com/v1/forecast?{params}"
    with urllib.request.urlopen(url, timeout=10) as res:
        return json.load(res)


def peluang_hujan(suhu, lembap):
    X = pd.DataFrame({"Tavg": suhu, "RH_avg": lembap})
    return model.predict_proba(X)[:, list(model.classes_).index(1)]


def kondisi(kode):
    if kode <= 1:
        return "☀️ Cerah"
    if kode <= 3:
        return "⛅ Berawan"
    if kode in (45, 48):
        return "🌫️ Berkabut"
    if kode >= 95:
        return "⛈️ Badai petir"
    return "🌧️ Hujan"


model = load_model()
if model is None:
    st.error(f"{MODEL_PATH} tidak ditemukan. Taruh di folder yang sama dengan app.py.")
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []

st.title("SkyCast")
cuaca_tab, manual_tab = st.tabs(["Cuaca hari ini", "Cek saat ini"])

with cuaca_tab:
    kota = st.selectbox("Kota", list(KOTA))
    if st.button("Ambil cuaca hari ini", use_container_width=True):
        ambil_cuaca.clear()
        st.session_state.kota = kota

    if st.session_state.get("kota") != kota:
        st.info("Tekan tombol di atas untuk melihat cuaca hari ini.")
    else:
        try:
            data = ambil_cuaca(*KOTA[kota])
            now, d = data["current"], data["daily"]
            suhu = d["temperature_2m_mean"]
            lembap = d["relative_humidity_2m_mean"]
            peluang = peluang_hujan(suhu, lembap)
        except Exception as e:
            st.error(f"Gagal mengambil data cuaca. Cek internet lalu coba lagi. ({e})")
        else:
            saran = "Bawa payung" if peluang[0] >= 0.5 else "Kemungkinan tidak hujan"
            st.markdown(f"""
<div class="hero">
<div class="cond">{kota}</div>
<div class="temp">{now['temperature_2m']:.0f}°</div>
<div class="cond">{kondisi(now['weather_code'])}</div>
<div>Tertinggi {d['temperature_2m_max'][0]:.0f}°, terendah {d['temperature_2m_min'][0]:.0f}°</div>
<div>Kelembapan sekarang {now['relative_humidity_2m']}%</div>
<div class="rain">Peluang hujan hari ini {peluang[0]:.0%}</div>
<div>{saran}</div>
</div>""", unsafe_allow_html=True)

            st.subheader("7 hari ke depan")
            cells = ""
            for tgl, hi, p in zip(d["time"], d["temperature_2m_max"], peluang):
                nama = HARI[pd.Timestamp(tgl).weekday()]
                cells += f'<div class="cell">{nama}<br><b>{hi:.0f}°</b><br>💧 {p:.0%}</div>'
            st.markdown(f'<div class="row">{cells}</div>', unsafe_allow_html=True)

            st.caption(
                f"Model memakai rata-rata harian: {suhu[0]:.1f}°C dan {lembap[0]:.0f}%. "
                f"Data diambil {now['time'].replace('T', ' ')} waktu setempat dari Open-Meteo.com."
            )
            if kota != "Jakarta":
                st.caption("Model dilatih dengan data Jakarta, jadi hasil kota ini belum teruji.")

with manual_tab:
    st.write("Mau jemur baju atau berangkat sekarang? Masukkan kondisi saat ini.")
    kota_m = st.radio("Kota", list(KOTA), horizontal=True, key="kota_manual")
    suhu_m = st.slider("Suhu udara (°C)", 15, 40, 28)
    lembap_m = st.slider("Kelembapan udara (%)", 20, 100, 85)
    if not 24 <= suhu_m <= 30:
        st.caption("Suhu ini di luar data latih (24–30°C), jadi hasilnya kurang bisa dipercaya.")

    if st.button("Prediksi sekarang", use_container_width=True):
        p = float(peluang_hujan([suhu_m], [lembap_m])[0])
        hasil = "Hujan" if p >= 0.5 else "Tidak hujan"
        st.session_state.history.insert(0, {
            "Waktu": datetime.now(ZoneInfo("Asia/Jakarta")).strftime("%H:%M:%S"),
            "Kota": kota_m,
            "Suhu": f"{suhu_m}°C",
            "Kelembapan": f"{lembap_m}%",
            "Hasil": hasil,
            "Probabilitas": f"{p:.1%}",
        })
        st.subheader(f"{hasil}, peluang hujan {p:.0%}")
        st.progress(p)

    st.subheader("Riwayat prediksi")
    if st.session_state.history:
        df = pd.DataFrame(st.session_state.history)
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button("Unduh CSV", df.to_csv(index=False).encode("utf-8"),
                           "riwayat_prediksi_skycast.csv", "text/csv")
        st.button("Hapus riwayat", on_click=st.session_state.history.clear)
    else:
        st.info("Belum ada riwayat prediksi.")

with st.expander("Tentang model dan keterbatasannya"):
    st.markdown("""
- Memprediksi hujan **hari yang sama** (minimal 1 mm) dari suhu dan kelembapan rata-rata harian.
- Model: Logistic Regression, dilatih dengan data Jakarta. Kota lain belum diuji.
- Akurasi pada data uji Jakarta: 85,5%.
- Informasi pendukung, bukan pengganti prakiraan resmi BMKG.
- Mendukung SDG 11: kota dan permukiman berkelanjutan.
- Data cuaca: [Open-Meteo.com](https://open-meteo.com/), lisensi CC BY 4.0.
""")
