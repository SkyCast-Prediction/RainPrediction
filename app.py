
import streamlit as st
import pandas as pd
import joblib
import os
from datetime import datetime

# ==========================================
# 1. CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="SkyCast - Weather Prediction",
    page_icon="🌧️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

MODEL_PATH = "model_best.joblib"

KOTA = [
    "Jakarta",
    "Bandung",
    "Medan",
    "Pontianak",
    "Denpasar"
]

# ==========================================
# 2. LOAD MODEL
# ==========================================

@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH)
    return None

model = load_model()

# ==========================================
# 3. SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []

if "result" not in st.session_state:
    st.session_state.result = None

# ==========================================
# 4. CUSTOM CSS
# ==========================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif;
}

.stApp {
    background:
    radial-gradient(circle at 15% 10%, #164DBB 0%, transparent 35%),
    linear-gradient(135deg, #062C83 0%, #0753C9 55%, #1685EE 100%);
    color: white;
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1150px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

#MainMenu, footer {
    visibility: hidden;
}

/* HEADER */

.sky-header {
    margin-bottom: 25px;
}

.logo {
    display: inline-block;
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.2);
    padding: 6px 15px;
    border-radius: 30px;
    font-size: 12px;
    color: white;
    margin-bottom: 15px;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: white;
    margin-bottom: 5px;
    line-height: 1.2;
}

.subtitle {
    color: #D5E6FF;
    font-size: 13px;
    line-height: 1.7;
}

/* INPUT CARD */

.st-key-input_card {
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.22);
    border-radius: 20px;
    padding: 25px;
    box-shadow: 0 10px 35px rgba(0,20,80,0.12);
    min-height: 340px;
}

.card-title {
    font-size: 17px;
    font-weight: 700;
    color: white;
    margin-bottom: 18px;
}

.section-label {
    font-size: 12px;
    color: #D5E6FF;
    font-weight: 500;
    margin-bottom: 8px;
}

/* CITY SELECTOR */

.st-key-input_card div[data-testid="stRadio"] > div[role="radiogroup"] {
    display: flex;
    flex-direction: row;
    flex-wrap: wrap;
    gap: 8px;
}

.st-key-input_card div[data-testid="stRadio"] label {
    background: rgba(255,255,255,0.15);
    border: 1px solid rgba(255,255,255,0.2);
    border-radius: 30px;
    padding: 6px 13px;
    cursor: pointer;
    transition: 0.2s;
}

.st-key-input_card div[data-testid="stRadio"] label:has(input:checked) {
    background: white;
    border-color: white;
}

.st-key-input_card div[data-testid="stRadio"] label:has(input:checked) p {
    color: #0753A8 !important;
    font-weight: 700;
}

.st-key-input_card div[data-testid="stRadio"] label p {
    color: white !important;
    font-size: 12px;
    margin: 0;
}

.st-key-input_card div[data-testid="stRadio"] label:hover {
    background: rgba(255,255,255,0.28);
}

/* HIDE RADIO CIRCLE */

.st-key-input_card div[data-testid="stRadio"] label > div:first-child {
    display: none;
}

/* SLIDER */

.st-key-input_card div[data-testid="stSlider"] p {
    color: white;
}

.weather-number {
    font-size: 40px;
    font-weight: 700;
    color: white;
    line-height: 1.3;
}

.weather-unit {
    font-size: 16px;
    color: #D5E6FF;
}

/* RESULT CARD */

.result-card {
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.22);
    border-radius: 20px;
    padding: 25px;
    box-shadow: 0 10px 35px rgba(0,20,80,0.12);
    min-height: 340px;
}

.result-title {
    font-size: 30px;
    font-weight: 800;
    color: white;
    margin-top: 10px;
}

.result-description {
    font-size: 12px;
    color: #D5E6FF;
    line-height: 1.7;
}

.prob-label {
    color: #E1ECFF;
    font-size: 11px;
    margin-top: 14px;
}

/* BUTTON */

div.stButton > button {
    background: linear-gradient(135deg, #FFD65A, #FFAE32);
    color: #173A78;
    border: none;
    border-radius: 30px;
    font-weight: 700;
    padding: 10px 20px;
    transition: 0.2s;
}

div.stButton > button:hover {
    background: #FFE18A;
    color: #173A78;
    border: none;
    transform: translateY(-2px);
}

/* PROGRESS */

div[data-testid="stProgress"] > div > div {
    background-color: #38C8F0;
}

/* HISTORY */

.history-card {
    background: rgba(255,255,255,0.12);
    border: 1px solid rgba(255,255,255,0.2);
    border-radius: 20px;
    padding: 22px;
    margin-top: 22px;
}

/* FOOTER */

.footer-text {
    color: #C8DCFF;
    font-size: 10px;
    text-align: center;
    margin-top: 30px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 5. HEADER
# ==========================================

st.html("""
<div class="sky-header">
    <div class="logo">☁ SkyCast</div>

    <div class="main-title">
        Bakal hujan nggak, nih?
    </div>

    <div class="subtitle">
        Geser suhu dan kelembapan, nanti AI kasih
        tebakan hari ini hujan atau enggak.
    </div>
</div>
""")



# ==========================================
# 6. INPUT CUACA
# ==========================================

left, right = st.columns([1, 1], gap="medium")

with left:

    with st.container(key="input_card"):

        st.html("""
        <div class="card-title">
            🌤️ Input Kondisi Cuaca
        </div>
        <div class="section-label">
            1. Kota
        </div>
        """)

        kota = st.radio(
            "Pilih kota",
            ["Jakarta", "Bandung", "Medan",
             "Pontianak", "Denpasar"],
            index=0,
            horizontal=True,
            label_visibility="collapsed"
        )

        st.html("""
        <div class="section-label">
            2. Suhu udara
        </div>
        """)

        suhu = st.slider(
            "Suhu",
            min_value=15,
            max_value=40,
            value=28,
            step=1,
            format="%d °C",
            label_visibility="collapsed"
        )

        st.html(f"""
        <div class="weather-number">
            {suhu}<span class="weather-unit"> °C</span>
        </div>
        """)

        st.html("""
        <div class="section-label">
            3. Kelembapan udara
        </div>
        """)

        kelembapan = st.slider(
            "Kelembapan",
            min_value=20,
            max_value=100,
            value=85,
            step=1,
            format="%d %%",
            label_visibility="collapsed"
        )

        st.html(f"""
        <div class="weather-number">
            {kelembapan}<span class="weather-unit"> %</span>
        </div>
        """)

        st.caption(
            f"Input yang dikirim ke AI: {kota} • {suhu}°C • {kelembapan}%"
        )

        prediksi_button = st.button(
            "🌧️ Prediksi Sekarang",
            use_container_width=True
        )

# ==========================================
# 7. PROSES PREDIKSI
# ==========================================

if prediksi_button:

    if model is None:

        st.error(
            "File model_best.joblib tidak ditemukan. "
            "Pastikan file berada di folder yang sama dengan app.py."
        )

    else:

        try:

            data_input = pd.DataFrame(
                [[suhu, kelembapan]],
                columns=["Tavg", "RH_avg"]
            )

            prediction = int(model.predict(data_input)[0])

            probabilities = model.predict_proba(data_input)[0]

            classes = list(model.classes_)

            rain_index = classes.index(1)

            rain_probability = float(
                probabilities[rain_index]
            )

            no_rain_probability = 1 - rain_probability

            st.session_state.result = {
                "prediction": prediction,
                "rain_probability": rain_probability,
                "no_rain_probability": no_rain_probability,
                "kota": kota
            }

            st.session_state.history.insert(0, {
                "Waktu": datetime.now().strftime("%H:%M:%S"),
                "Kota": kota,
                "Suhu": f"{suhu}°C",
                "Kelembapan": f"{kelembapan}%",
                "Hasil": "Hujan" if prediction == 1 else "Tidak hujan",
                "Probabilitas": f"{rain_probability:.1%}"
            })

        except Exception as e:

            st.error(f"Prediksi gagal: {e}")

# ==========================================
# 8. HASIL PREDIKSI
# ==========================================

with right:

    result = st.session_state.result

    if result is None:

        st.html("""
        <div class="result-card">
            <div class="card-title">
                Hasil prediksi · Jakarta
            </div>

            <div style="text-align:center; padding-top:40px;">

                <div style="font-size:65px;">
                    🌤️
                </div>

                <div style="font-size:22px; font-weight:700; color:white;">
                    Siap memprediksi!
                </div>

                <div class="result-description">
                    Masukkan suhu dan kelembapan,<br>
                    lalu tekan tombol Prediksi.
                </div>

            </div>
        </div>
        """)

    else:

        rain = result["rain_probability"]
        no_rain = result["no_rain_probability"]
        kota_hasil = result["kota"]

        if result["prediction"] == 1:

            icon = "🌧️"
            status = "HUJAN"

            description = (
                "Bawa payung, ya. Kondisi ini diprediksi "
                "berpotensi hujan."
            )

        else:

            icon = "☀️"
            status = "TIDAK HUJAN"

            description = (
                "Cuaca diprediksi tidak hujan. "
                "Tetap perhatikan kondisi sekitar."
            )

        result_html = f"""
        <div class="result-card">

            <div class="card-title">
                Hasil prediksi · {kota_hasil}
            </div>

            <div style="text-align:center; padding:10px 0;">

                <div style="
                    width:125px;
                    height:125px;
                    border-radius:50%;
                    border:7px solid #FFD34E;
                    margin:auto;
                    display:flex;
                    flex-direction:column;
                    align-items:center;
                    justify-content:center;
                    box-shadow:0 0 20px rgba(255,211,78,0.2);
                ">

                    <div style="
                        font-size:28px;
                        font-weight:800;
                        color:white;
                    ">
                        {rain:.0%}
                    </div>

                    <div style="
                        font-size:10px;
                        color:#D5E6FF;
                    ">
                        kemungkinan hujan
                    </div>

                </div>

                <div style="font-size:34px; margin-top:10px;">
                    {icon}
                </div>

                <div class="result-title">
                    {status}
                </div>

                <div class="result-description">
                    {description}
                </div>

            </div>

        </div>
        """

        # Gunakan st.html agar HTML dirender,
        # bukan ditampilkan sebagai teks kode.

        st.html(result_html)

        st.markdown(
            f'<div class="prob-label">Probabilitas hujan — {rain:.1%}</div>',
            unsafe_allow_html=True
        )

        st.progress(rain)

        st.markdown(
            f'<div class="prob-label">Probabilitas tidak hujan — {no_rain:.1%}</div>',
            unsafe_allow_html=True
        )

        st.progress(no_rain)


# ==========================================
# 9. RIWAYAT PREDIKSI
# ==========================================

st.html("""
<div class="history-card">

    <div style="
        font-size:19px;
        font-weight:700;
        color:white;
    ">
        📋 Riwayat prediksi
    </div>

    <div style="
        font-size:11px;
        color:#D5E6FF;
    ">
        Daftar hasil prediksi yang sudah dilakukan.
    </div>

</div>
""")

if st.session_state.history:

    df_history = pd.DataFrame(st.session_state.history)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.download_button(
            "⬇ Unduh CSV",
            data=df_history.to_csv(index=False).encode("utf-8"),
            file_name="riwayat_prediksi_skycast.csv",
            mime="text/csv"
        )

    with col2:
        if st.button("🗑 Hapus riwayat"):
            st.session_state.history = []
            st.rerun()

    st.dataframe(
        df_history,
        use_container_width=True,
        hide_index=True
    )

else:
    st.info("Belum ada riwayat prediksi. Coba lakukan prediksi pertama!")

# ==========================================
# 10. FOOTER
# ==========================================

st.html("""
<div class="footer-text">

    SKYCAST · WEATHER PREDICTION SYSTEM

    <br><br>

    Model Machine Learning berbasis data cuaca Jakarta 2015–2024.

    <br><br>

    Hasil prediksi merupakan informasi pendukung,
    bukan pengganti prakiraan resmi BMKG.

</div>
""")
