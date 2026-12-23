import json
import os
import random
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
.hero { text-shadow: 0 1px 8px rgba(0,0,0,.25); }
.temp { font-weight: 200 !important; font-size: 110px !important; }
.kartu { background: rgba(20,32,58,.55); backdrop-filter: blur(14px); border-radius: 18px; padding: 14px 16px; margin-bottom: 14px; }
.judul { font-size: 12px; opacity: .7; border-bottom: 1px solid rgba(255,255,255,.2); padding-bottom: 8px; }
.persen { color: #7FD4FF; font-size: 12px; font-weight: 600; min-height: 18px; }
.hari { display: grid; grid-template-columns: 62px 48px 34px 1fr 34px; gap: 10px; align-items: center;
        text-align: center; padding: 8px 0; border-bottom: 1px solid rgba(255,255,255,.15); }
.bar { height: 5px; border-radius: 5px; background: rgba(0,0,0,.25); position: relative; }
.bar span { position: absolute; top: 0; bottom: 0; border-radius: 5px; background: linear-gradient(90deg,#FFC14D,#FF8A3D); }
.kartu, .hero, [role="tabpanel"]:not(:has(.kartu)), [data-testid="stExpander"] details {
  background: linear-gradient(135deg, rgba(255,255,255,.16), rgba(255,255,255,.06));
  backdrop-filter: blur(18px) saturate(140%); -webkit-backdrop-filter: blur(18px) saturate(140%);
  border: 1px solid rgba(255,255,255,.25); border-radius: 22px;
  box-shadow: 0 8px 32px rgba(0,10,40,.22); }
.hero { padding: 24px 16px; margin: 12px 0 16px; }
[role="tabpanel"]:not(:has(.kartu)) { padding: 18px !important; margin-top: 10px; }
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary:hover { background: transparent !important; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None


@st.cache_data(ttl=600, show_spinner="Mengambil data cuaca...")
def ambil_cuaca(lat, lon):
    params = urllib.parse.urlencode({
        "latitude": lat,
        "longitude": lon,
        "current": "temperature_2m,relative_humidity_2m,weather_code,is_day",
        "daily": "temperature_2m_mean,relative_humidity_2m_mean,"
                 "temperature_2m_max,temperature_2m_min",
        "timezone": "auto",
        "forecast_days": 7,
    })
    url = f"https://api.open-meteo.com/v1/forecast?{params}"
    with urllib.request.urlopen(url, timeout=10) as res:
        return json.load(res)


def kartu_hari(d, peluang):
    lo, hi = min(d["temperature_2m_min"]), max(d["temperature_2m_max"])
    lebar = max(hi - lo, 1)
    baris = ""
    for i, (tgl, a, b, p) in enumerate(zip(d["time"], d["temperature_2m_min"], d["temperature_2m_max"], peluang)):
        nama = "Hari ini" if i == 0 else HARI[pd.Timestamp(tgl).weekday()]
        baris += (f'<div class="hari"><div>{nama}</div><div>{"🌧️" if p >= 0.5 else "⛅"}<div class="persen">{p:.0%}</div></div>'
                  f'<div>{a:.0f}°</div><div class="bar"><span style="left:{(a - lo) / lebar * 100:.0f}%;'
                  f'right:{(hi - b) / lebar * 100:.0f}%"></span></div><div>{b:.0f}°</div></div>')
    return f'<div class="kartu"><div class="judul">📅 PRAKIRAAN 7 HARI · peluang hujan dari model SkyCast</div>{baris}</div>'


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


LANGIT = {"cerah": ("#0A5BB8", "#2F8FE0"), "malam": ("#07132F", "#1B2F63"),
          "awan": ("#2E4A73", "#5A7499"), "hujan": ("#48586F", "#6C7C91"),
          "badai": ("#0D1424", "#2B3550"), "kabut": ("#4A5A6E", "#7C8998")}
CSS_LANGIT = """.fx{position:fixed;inset:0;pointer-events:none;overflow:hidden;z-index:-1}
.fx i{position:absolute;display:block}
.stApp{isolation:isolate}
.stApp p,.stApp h1,.stApp h3,.hero,.kartu{text-shadow:0 1px 4px rgba(0,0,0,.55)}
.stButton p,.stDownloadButton p{text-shadow:none!important}
.awan{opacity:.65}
.matahari{top:-110px;right:-60px;width:420px;height:420px;border-radius:50%;background:radial-gradient(circle,#fff 0,#FFF3C4 9%,rgba(255,214,90,.55) 18%,rgba(255,190,80,.18) 42%,transparent 70%);animation:pijar 7s ease-in-out infinite}
.bulan{top:80px;right:9%;width:64px;height:64px;border-radius:50%;background:radial-gradient(circle at 35% 35%,#fff,#D9DDE8 60%,#AEB6CC);box-shadow:0 0 45px 14px rgba(200,215,255,.25)}
.awan{left:0;right:0;background-repeat:repeat-x;background-size:900px 100%;animation:geser linear infinite}
.atas{top:0;height:380px;-webkit-mask-image:linear-gradient(#000 35%,transparent);mask-image:linear-gradient(#000 35%,transparent)}
.bawah{bottom:0;height:260px;-webkit-mask-image:linear-gradient(transparent,#000 75%);mask-image:linear-gradient(transparent,#000 75%)}
.hujan{inset:0;background-size:400px 600px;animation:jatuh linear infinite}
.bintang{inset:0 0 40% 0;background-image:radial-gradient(1.5px 1.5px at 30px 40px,#fff,transparent),radial-gradient(1px 1px at 140px 110px,#fff,transparent),radial-gradient(1px 1px at 230px 30px,#fff,transparent);background-size:270px 190px;animation:kedip 4s ease-in-out infinite alternate}
.kilat{inset:0;background:radial-gradient(ellipse at 70% 0,#fff,transparent 65%);opacity:0;animation:kilat 8s infinite}
@keyframes pijar{50%{transform:scale(1.08)}}
@keyframes geser{to{background-position-x:900px}}
@keyframes jatuh{to{background-position:-400px 2400px}}
@keyframes kedip{to{opacity:.35}}
@keyframes kilat{0%,90%,94%,100%{opacity:0}91%{opacity:.7}93%{opacity:.15}95%{opacity:.5}}
@media (prefers-reduced-motion:reduce){.fx i{animation:none}.kilat,.hujan{display:none}}"""


def gambar(isi, w, h):
    svg = f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}'>{isi}</svg>"
    return f'url("data:image/svg+xml,{urllib.parse.quote(svg)}")'


def tekstur_awan(seed, warna, tebal):
    r, g, b = warna
    return gambar(
        f"<filter id='f' x='0' y='0' width='100%' height='100%' color-interpolation-filters='sRGB'>"
        f"<feTurbulence type='fractalNoise' baseFrequency='0.005 0.011' numOctaves='5' seed='{seed}' stitchTiles='stitch'/>"
        f"<feColorMatrix values='0 0 0 0 {r} 0 0 0 0 {g} 0 0 0 0 {b} {tebal} 0 0 0 {-tebal * 0.46:.2f}'/></filter>"
        f"<rect width='900' height='400' filter='url(#f)'/>", 900, 400)


def tekstur_hujan(seed, jumlah, panjang, alpha):
    acak = random.Random(seed)
    garis = ""
    for _ in range(jumlah):
        x, y = acak.randint(20, 390), acak.randint(0, 600 - panjang)
        garis += f"<path d='M{x} {y}l{-panjang / 6:.1f} {panjang}' stroke='#D6E8FF' stroke-opacity='{alpha}' stroke-width='1.2'/>"
    return gambar(garis, 400, 600)


def animasi(mode):
    atas, bawah = LANGIT[mode]
    isi = ""
    if mode == "cerah":
        isi += '<i class="matahari"></i>'
    if mode == "malam":
        isi += '<i class="bintang"></i><i class="bulan"></i>'
    warna = (.55, .6, .68) if mode in ("hujan", "badai") else (1, 1, 1)
    tebal = {"cerah": 2.2, "malam": 1.6, "awan": 3.5, "hujan": 3.8, "badai": 4.2, "kabut": 3}[mode]
    for kelas, seed, durasi in [("atas", 3, 120), ("atas", 11, 70), ("bawah", 7, 90)]:
        isi += (f"<i class='awan {kelas}' style='background-image:{tekstur_awan(seed, warna, tebal)};"
                f"animation-duration:{durasi}s'></i>")
    if mode in ("hujan", "badai"):
        for seed, jumlah, panjang, alpha, durasi in [(1, 70, 14, .25, 1.3), (2, 45, 24, .4, .9), (3, 20, 40, .55, .6)]:
            isi += (f"<i class='hujan' style='background-image:{tekstur_hujan(seed, jumlah, panjang, alpha)};"
                    f"animation-duration:{durasi * 4:.1f}s'></i>")
    if mode == "badai":
        isi += '<i class="kilat"></i>'
    return (f"<style>{CSS_LANGIT}.stApp{{background:linear-gradient(180deg,{atas},{bawah})}}</style>"
            f'<div class="fx">{isi}</div>')


def mode_cuaca(kode, siang):
    if kode >= 95:
        return "badai"
    if kode >= 51:
        return "hujan"
    if kode in (45, 48):
        return "kabut"
    if kode >= 2:
        return "awan"
    return "cerah" if siang else "malam"


model = load_model()
if model is None:
    st.error(f"{MODEL_PATH} tidak ditemukan. Taruh di folder yang sama dengan app.py.")
    st.stop()

if "history" not in st.session_state:
    st.session_state.history = []

langit = st.empty()
mode = "awan"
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
            mode = mode_cuaca(now["weather_code"], now.get("is_day", 1))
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

            st.markdown(kartu_hari(d, peluang), unsafe_allow_html=True)
            st.caption("Peluang hujan dihitung oleh model SkyCast.")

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
        mode = "hujan" if p >= 0.5 else "cerah"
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
- Model: Logistic Regression.
- Informasi pendukung, bukan pengganti prakiraan resmi BMKG.
- Mendukung SDG 11: kota dan permukiman berkelanjutan.
- Data cuaca: [Open-Meteo.com](https://open-meteo.com/), lisensi CC BY 4.0.
""")

langit.markdown(animasi(mode), unsafe_allow_html=True)
