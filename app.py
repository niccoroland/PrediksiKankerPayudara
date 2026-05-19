import streamlit as st
import pandas as pd
import pickle

# Setup Halaman
st.set_page_config(page_title="Prediksi Kanker Payudara", layout="wide", page_icon="🎗️")

st.title("🎗️ Sistem Prediksi Kanker Payudara")
st.write("""
Aplikasi ini memprediksi apakah tumor pada payudara bersifat jinak (Benign) atau ganas (Malignant) 
berdasarkan fitur klinis menggunakan model Support Vector Machine (SVM).
""")

# Load Model dan Scaler
@st.cache_resource
def load_model():
    with open('model_svm.pkl', 'rb') as file:
        model = pickle.load(file)
    with open('scaler.pkl', 'rb') as file:
        scaler = pickle.load(file)
    return model, scaler

try:
    model, scaler = load_model()
except FileNotFoundError:
    st.error("Model atau Scaler tidak ditemukan. Harap jalankan `train_model.py` terlebih dahulu.")
    st.stop()

# Layout untuk Input Form
st.header("Masukkan Data Pasien")
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Umur (Age)", min_value=1, max_value=120, value=40, step=1)
    menopause = st.selectbox("Status Menopause", options=["Belum Menopause (0)", "Sudah Menopause (1)"])
    tumor_size = st.number_input("Ukuran Tumor / Tumor Size (cm)", min_value=0.1, max_value=20.0, value=2.0, step=0.1)
    inv_nodes = st.number_input("Inv-Nodes (Kelenjar Getah Bening yang Terlibat)", min_value=0, max_value=50, value=0, step=1)

with col2:
    breast = st.selectbox("Lokasi Payudara (Breast)", options=["Kiri (Left)", "Kanan (Right)"])
    metastasis = st.selectbox("Metastasis (Penyebaran)", options=["Tidak (0)", "Ya (1)"])
    breast_quadrant = st.selectbox("Kuadran Payudara (Breast Quadrant)", 
                                   options=["Lower inner", "Lower outer", "Upper inner", "Upper outer"])
    history = st.selectbox("Riwayat Keluarga (History)", options=["Tidak Ada (0)", "Ada (1)"])

# Dictionary untuk pemetaan nilai kategori (sesuai LabelEncoder saat training)
breast_map = {"Kiri (Left)": 0, "Kanan (Right)": 1}
quadrant_map = {"Lower inner": 0, "Lower outer": 1, "Upper inner": 2, "Upper outer": 3}

# Memproses Input menjadi DataFrame
data_input = {
    'Age': [age],
    'Menopause': [1 if "1" in menopause else 0],
    'Tumor Size (cm)': [tumor_size],
    'Inv-Nodes': [float(inv_nodes)],
    'Breast': [breast_map[breast]],
    'Metastasis': [1.0 if "1" in metastasis else 0.0],
    'Breast Quadrant': [quadrant_map[breast_quadrant]],
    'History': [1.0 if "1" in history else 0.0]
}

df_input = pd.DataFrame(data_input)

# Tombol Prediksi
if st.button("Lakukan Prediksi", type="primary"):
    with st.spinner("Menganalisis data..."):
        # Normalisasi (Scaling) input pengguna
        input_scaled = scaler.transform(df_input)
        
        # Prediksi menggunakan model SVM
        prediksi = model.predict(input_scaled)
        
        # Tampilkan Hasil
        st.markdown("---")
        st.subheader("Hasil Diagnosis:")
        
        # Mapping hasil prediksi (0 = Benign, 1 = Malignant)
        if prediksi[0] == 1:
            st.error("🚨 **Malignant (Ganas)**: Tumor diprediksi bersifat ganas. Sangat disarankan untuk segera berkonsultasi dengan dokter untuk evaluasi lebih lanjut.")
        else:
            st.success("✅ **Benign (Jinak)**: Tumor diprediksi bersifat jinak. Tetap jaga kesehatan dan lakukan pemeriksaan rutin.")
            
        # Tampilkan ringkasan data yang diinput
        with st.expander("Lihat Detail Data yang Dimasukkan"):
            st.dataframe(df_input)
