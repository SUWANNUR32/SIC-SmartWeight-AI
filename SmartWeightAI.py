import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from groq import Groq  


# TEMPEL API KEY GROQ ANDA DI SINI (gsk_...)
MY_GROQ_KEY = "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"


# 1. KONFIGURASI HALAMAN
st.set_page_config(
    page_title="SmartWeight AI",
    page_icon="⚡",
    layout="wide"
)

st.markdown("""
    <style>
    .stApp { background-color: #FFFFFF; color: #333333; }
    section[data-testid="stSidebar"] { background-color: #F8F9FA; }
    h1, h2, h3 { color: #FF4B4B !important; }
    div.stButton > button:first-child { background-color: #FF4B4B; color: white; border-radius: 8px; }
    </style>
    """, unsafe_allow_html=True)


# 2. LOGIKA BACKEND (Sama seperti sebelumnya)
@st.cache_resource
def train_model():
    np.random.seed(42)
    n_samples = 1000
    berat_awal = np.random.uniform(60, 120, n_samples)
    berat_target = berat_awal - np.random.uniform(5, 30, n_samples)
    defisit = np.random.uniform(300, 1000, n_samples)
    
    kg_to_lose = berat_awal - berat_target
    days_needed = (kg_to_lose * 7700) / defisit
    days_needed_noise = days_needed * np.random.uniform(0.9, 1.1, n_samples)

    X = pd.DataFrame({'berat_awal': berat_awal, 'berat_target': berat_target, 'defisit': defisit})
    y = days_needed_noise
    model = LinearRegression()
    model.fit(X, y)
    return model

model_prediksi = train_model()

class SmartWeightAI:
    def __init__(self, nama, usia, gender, berat, tinggi, aktivitas, target_berat):
        self.nama = nama
        self.usia = usia
        self.gender = gender
        self.berat = berat
        self.tinggi = tinggi
        self.aktivitas = aktivitas
        self.target = target_berat
        self.bmi = 0
        self.tdee = 0
        self.daily_calories = 0
        self.status_text = ""

    def analisis_kesehatan(self):
        tinggi_m = self.tinggi / 100
        self.bmi = self.berat / (tinggi_m ** 2)
        if self.bmi < 18.5: return "Kurus", "⚠️"
        elif 18.5 <= self.bmi < 24.9: return "Normal", "✅"
        elif 25 <= self.bmi < 29.9: return "Gemuk", "⚠️"
        else: return "Obesitas", "🚨"

    def hitung_kalori(self):
        # Rumus Mifflin-St Jeor
        if self.gender == 'Laki-laki':
            bmr = (10 * self.berat) + (6.25 * self.tinggi) - (5 * self.usia) + 5
        else:
            bmr = (10 * self.berat) + (6.25 * self.tinggi) - (5 * self.usia) - 161

        multipliers = {1: 1.2, 2: 1.375, 3: 1.55, 4: 1.725, 5: 1.9}
        self.tdee = bmr * multipliers.get(self.aktivitas, 1.2)
        self.daily_calories = int(self.tdee - 500)
        if self.daily_calories < 1200: self.daily_calories = 1200

    def prediksi_waktu(self, model):
        input_data = pd.DataFrame({
            'berat_awal': [self.berat],
            'berat_target': [self.target],
            'defisit': [self.tdee - self.daily_calories]
        })
        return int(model.predict(input_data)[0])


# 3. FUNGSI AI BARU (MENGGUNAKAN GROQ)
def tanya_groq(api_key, user_obj, user_question, estimasi_hari):
    try:
        # Inisialisasi Client Groq
        client = Groq(api_key=api_key)
        
        prompt_system = f"""
        Kamu adalah Dokter Nutrisi & Pelatih Pribadi bernama 'SmartCoach'.
        Bicaralah dalam BAHASA INDONESIA yang gaul tapi sopan dan memotivasi.
        
        Data Pasien:
        - Nama: {user_obj.nama} ({user_obj.gender}, {user_obj.usia} th)
        - Kondisi: {user_obj.berat}kg -> Target {user_obj.target}kg
        - BMI: {user_obj.bmi:.2f} ({user_obj.status_text})
        - Kalori Harian: {user_obj.daily_calories} kkal
        - Estimasi Capai: {estimasi_hari} hari
        
        Tugas: Jawab pertanyaan user berdasarkan data di atas. Jangan bertele-tele.
        """
        
        chat_completion = client.chat.completions.create(
            messages=[
                {"role": "system", "content": prompt_system},
                {"role": "user", "content": user_question}
            ],
            # ⚠️ PERUBAHAN PENTING DI SINI:
            # Kita ganti ke model terbaru "Llama 3.3" yang lebih pintar & stabil
            model="llama-3.3-70b-versatile", 
            temperature=0.7,
        )
        
        return chat_completion.choices[0].message.content
    except Exception as e:
        # Menampilkan pesan error yang lebih jelas
        return f"⚠️ Error Koneksi Groq: {str(e)}"


# 4. USER INTERFACE
with st.sidebar:
    st.title("⚙️ Pengaturan")
    st.info("Powered by Groq Llama 3 🦙")
    nama = st.text_input("Nama", "User")
    gender = st.selectbox("Gender", ["Perempuan", "Laki-laki"])
    usia = st.number_input("Usia", 10, 90, 25)
    tinggi = st.number_input("Tinggi (cm)", 100, 250, 160)
    berat = st.number_input("Berat (kg)", 30, 200, 75)
    target = st.number_input("Target (kg)", 30, 200, 65)
    
    akt_map = {"Rebahan":1, "Jarang Olahraga":2, "Olahraga Ringan":3, "Aktif":4, "Atlet":5}
    akt_label = st.select_slider("Aktivitas", options=list(akt_map.keys()), value="Jarang Olahraga")
    aktivitas = akt_map[akt_label]
    
    tombol_analisis = st.button("🚀 Mulai Program")

# --- HALAMAN UTAMA ---
st.title("SmartWeight AI⚡")

if tombol_analisis:
    user = SmartWeightAI(nama, usia, gender, berat, tinggi, aktivitas, target)
    status_text, icon = user.analisis_kesehatan()
    user.status_text = status_text # Simpan status text ke objek
    user.hitung_kalori()
    hari = user.prediksi_waktu(model_prediksi)
    
    st.session_state['user_data'] = user
    st.session_state['estimasi_hari'] = hari
    st.session_state['analisis_done'] = True
else:
    if 'analisis_done' not in st.session_state:
        st.warning("👈 Silakan isi data di sebelah kiri dan klik tombol Mulai.")
        st.stop()
    else:
        user = st.session_state['user_data']
        hari = st.session_state['estimasi_hari']
        status_text, icon = user.analisis_kesehatan()

# DASHBOARD METRICS
minggu = round(hari/7, 1)
c1, c2, c3 = st.columns(3)
c1.metric("BMI Status", f"{user.bmi:.1f}", f"{status_text} {icon}")
c2.metric("Jatah Makan", f"{user.daily_calories} kkal", "Defisit -500")
c3.metric("Estimasi Sampai", f"{minggu} Minggu", f"~{hari} Hari")

st.markdown("---")
tab1, tab2 = st.tabs(["📈 Grafik Perjalanan", "💬 Chat Dokter AI"])

with tab1:
    weeks_data = int(minggu) + 2
    x = list(range(weeks_data))
    y = np.linspace(berat, target, weeks_data)
    
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(x, y, marker='o', color='#FF4B4B', linewidth=2)
    ax.axhline(y=target, color='green', linestyle='--', label='Target')
    ax.set_xlabel("Minggu ke-")
    ax.set_ylabel("Berat (kg)")
    ax.set_title(f"Rencana Penurunan: {berat}kg ➝ {target}kg")
    ax.grid(True, alpha=0.3)
    ax.legend()
    st.pyplot(fig)

with tab2:
    st.subheader("Konsultasi Instan dengan Llama 3")
    
    # History Chat
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Input Chat
    if prompt := st.chat_input("Contoh: Buatkan menu makan siang murah 500 kalori..."):
        # Tampilkan pesan user
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        # Proses AI
        with st.chat_message("assistant"):
            if "gsk_" not in MY_GROQ_KEY:
                st.error("⚠️ API Key belum dimasukkan! Edit kode bagian 'MY_GROQ_KEY'.")
            else:
                with st.spinner("Llama 3 sedang mengetik..."):
                    response_text = tanya_groq(MY_GROQ_KEY, user, prompt, hari)
                    st.markdown(response_text)
                
                # Simpan pesan AI

                st.session_state.messages.append({"role": "assistant", "content": response_text})
