import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
df = pd.read_csv('/content/drive/MyDrive/Colab Notebooks/diagnosis diabetes/breast-cancer-dataset.csv')
df.head()
df.info()
#MENGIDENTIFIKASI ADANYA NOISE ATAU MISSING VALUE YANG TIDAK TERDETEKSI SEBAGAI NULL
print(df['Inv-Nodes'].value_counts())
print(df['Breast Quadrant'].value_counts())
print(df['Breast Quadrant'].unique().tolist())
df.duplicated().sum()
# Hapus kolom S/N
df_clean = df.drop(columns=['S/N','Year'])
# Ubah '#' menjadi NaN
df_clean = df_clean.replace('#', np.nan)
# Bersihkan spasi berlebih di kolom string
df_clean['Breast Quadrant'] = df_clean['Breast Quadrant'].str.strip()
# Ubah tipe data ke numerik (yang gagal jadi angka akan jadi NaN)
cols_to_fix = ['Tumor Size (cm)', 'Inv-Nodes', 'Metastasis', 'History']
for col in cols_to_fix:
    df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
df_clean.info()
# Memeriksa missing value pada data yang sudah dibersihkan
df_clean.isnull().sum()
# Mencari Modus/Nilai Yang Paling sering muncul untuk mengisi kolom breast
modus_breast = df_clean['Breast'].mode()[0]

# Mengisi data kosong di kolom Breast dengan nilai modus tersebut
df_clean['Breast'] = df_clean['Breast'].fillna(modus_breast)

print(f"Kolom Breast diisi dengan nilai: {modus_breast}")
# Menghapus baris yang masih mengandung missing values di kolom manapun
df_final = df_clean.dropna()

# Verifikasi akhir
print("Jumlah Missing Values setelah pembersihan:")
print(df_final.isnull().sum())
print(f"\nTotal data akhir yang siap digunakan: {len(df_final)} baris")
df_final.info()
from sklearn.preprocessing import LabelEncoder

# Inisialisasi LabelEncoder
le = LabelEncoder()

# Daftar kolom yang ingin diubah menjadi angka
kolom_kategori = ['Breast', 'Metastasis', 'Breast Quadrant', 'History', 'Diagnosis Result']

# Proses perubahan (Encoding)
for col in kolom_kategori:
    # Pastikan data diubah menjadi string dulu untuk menghindari error, lalu di-encode
    df_final[col] = le.fit_transform(df_final[col].astype(str))

df_final.head()
df_final.describe()
df_final[['Age', 'Tumor Size (cm)']].hist(bins=20, figsize=(10,5))
plt.show()
plt.figure(figsize=(6, 4))
sns.histplot(data=df, x='Age', bins=10, kde=True, color='#2100')
plt.title('Age Distribution')
plt.xlabel('Age')
plt.ylabel('frekuensi')
plt.show()
sns.set_palette('pastel')
df['Diagnosis Result'].value_counts().plot(kind='pie', autopct='%1.1f%%')
plt.title('Presentase Tumor Jinak vs Tumor Ganas  ')
plt.show()
plt.figure(figsize=(6, 4))
sns.countplot(data=df, x='Diagnosis Result', palette='rocket')

plt.title('Distribusi Hasil Diagnosis')
plt.xlabel('Diagnosis Result / Label')
plt.ylabel('Frekuensi')
plt.show()
df_final.corr()
plt.figure(figsize=(6, 4))
sns.heatmap(df_final.corr(), annot=True)
# Mengambil 4 fitur dengan korelasi tertinggi terhadap Diagnosis Result
features_to_plot = ['Inv-Nodes', 'Metastasis', 'Tumor Size (cm)', 'Age']

plt.figure(figsize=(12, 10))

for i, col in enumerate(features_to_plot):
    plt.subplot(2, 2, i+1)

    # Perbaikan: Tambahkan hue dan legend=False
    sns.boxplot(
        x='Diagnosis Result',
        y=col,
        data=df_final,
        hue='Diagnosis Result',
        palette='Set2',
        legend=False
    )

    plt.title(f'Distribusi {col} berdasarkan Diagnosis', fontsize=12)
    plt.grid(axis='y', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.show()
df_model = df_final.copy()
# 1. Pisahkan Fitur (X) dan Target (y)
# Kita hapus 'Diagnosis Result' dari X karena itu adalah jawaban yang mau ditebak
X = df_model.drop(columns=['Diagnosis Result'])
y = df_model['Diagnosis Result']

# 2. Bagi data (80% Latih, 20% Uji)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Inisialisasi dan Terpakan StandardScaler
scaler = StandardScaler()

# Hitung rata-rata & std deviasi HANYA dari data training, lalu ubah keduanya
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Split data dan Scaling selesai!")
print(f"Jumlah data latih: {len(X_train_scaled)}")
print(f"Jumlah data uji: {len(X_test_scaled)}")
# 1. Inisialisasi Model SVM
model_svm = SVC(kernel='linear', C=1.0, random_state=42)

# 2. Melatih Model (Training)
# menggunakan data yang sudah di-SCALED
model_svm.fit(X_train_scaled, y_train)

# 3. Melakukan Prediksi
# Model mencoba menebak data uji (X_test_scaled)
y_pred = model_svm.predict(X_test_scaled)

print("Model SVM berhasil dilatih dan prediksi telah dilakukan!")
# 4. Menghitung Akurasi
akurasi = accuracy_score(y_test, y_pred)

print(f"Hasil Akurasi Model: {akurasi * 100:.2f}%")
print("-" * 30)

# 5. Laporan Klasifikasi Lengkap
print("Laporan Klasifikasi:")
print(classification_report(y_test, y_pred))
fitur_names = ['Age', 'Menopause', 'Tumor Size (cm)', 'Inv-Nodes',
               'Breast', 'Metastasis', 'Breast Quadrant', 'History']

data_pasien_baru = [[20, 0, 2.3, 0.0, 0, 0, 3, 0]]
df_baru = pd.DataFrame(data_pasien_baru, columns=fitur_names)

data_baru_scaled = scaler.transform(df_baru)

prediksi = model_svm.predict(data_baru_scaled)

print(f"Hasil Prediksi: {'Malignant' if prediksi[0] == 1 else 'Benign'}")
data_benign = {
    'Age': [28],              # Usia muda cenderung lebih aman
    'Menopause': [0],         # Belum menopause
    'Tumor Size (cm)': [2.1], # Ukuran kecil (di bawah median 3cm untuk Benign)
    'Inv-Nodes': [0.0],       # Tidak ada penyebaran (Sesuai koreksi kamu, pakai 0)
    'Breast': [0],            # 0 untuk Left
    'Metastasis': [0.0],      # Tidak ada metastasis
    'Breast Quadrant': [1],   # Contoh lokasi
    'History': [0]            # Tidak ada riwayat keluarga
}


new_data_benign = pd.DataFrame(data_benign)

# 3. Scaling (Wajib agar skala sama dengan data training)
scaled_benign = scaler.transform(new_data_benign)

# 4. Prediksi
hasil_prediksi = model_svm.predict(scaled_benign)

# 5. Cetak Hasil
print("Diagnosis Data Baru:", hasil_prediksi)
print("Interpretasi:", "Malignant" if hasil_prediksi[0] == 1 else "Benign")
from sklearn.metrics import confusion_matrix

# 1. Menghitung jumlah tebakan benar vs salah
# y_test = data asli, y_pred = hasil tebakan model kamu tadi
cm = confusion_matrix(y_test, y_pred)

# 2. Membuat grafik heatmap agar mudah dibaca
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Benign (0)', 'Malignant (1)'],
            yticklabels=['Benign (0)', 'Malignant (1)'])

plt.xlabel('Tebakan Model (Predicted)')
plt.ylabel('Kenyataan (Actual)')
plt.title('Confusion Matrix - Evaluasi Model SVM')
plt.show()

# Kotak Kiri Atas True Negatif (TN): Jumlah pasien jinak yang berhasil ditebak dengan benar.
# Kotak Kanan Bawah True Positif (TP): Jumlah pasien ganas yang berhasil ditebak dengan benar.
# Kotak Kanan Atas False Positif (FP): Pasien sehat yang "dituduh" sakit.
# Kotak Kiri Bawah False Negatif (FN): Pasien sakit yang "dibilang" sehat.