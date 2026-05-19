import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
import os

def train_and_save_model():
    # Load dataset
    df = pd.read_csv('breast-cancer-dataset.csv')
    
    # 1. Menghapus kolom S/N dan Year
    df_clean = df.drop(columns=['S/N','Year'])
    
    # 2. Mengubah '#' menjadi NaN
    df_clean = df_clean.replace('#', np.nan)
    
    # 3. Membersihkan spasi berlebih di kolom string
    df_clean['Breast Quadrant'] = df_clean['Breast Quadrant'].str.strip()
    
    # 4. Mengubah tipe data ke numerik untuk kolom tertentu
    cols_to_fix = ['Tumor Size (cm)', 'Inv-Nodes', 'Metastasis', 'History']
    for col in cols_to_fix:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
        
    # 5. Mengisi data kosong di kolom Breast dengan modus
    modus_breast = df_clean['Breast'].mode()[0]
    df_clean['Breast'] = df_clean['Breast'].fillna(modus_breast)
    
    # 6. Menghapus baris yang mengandung missing values
    df_final = df_clean.dropna().copy()
    
    # 7. Encoding data kategorikal
    le = LabelEncoder()
    kolom_kategori = ['Breast', 'Metastasis', 'Breast Quadrant', 'History', 'Diagnosis Result']
    
    for col in kolom_kategori:
        df_final[col] = le.fit_transform(df_final[col].astype(str))
        
    # 8. Pisahkan Fitur (X) dan Target (y)
    X = df_final.drop(columns=['Diagnosis Result'])
    y = df_final['Diagnosis Result']
    
    # 9. Bagi data (80% Latih, 20% Uji)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 10. StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    # 11. Inisialisasi Model SVM dan Pelatihan
    model_svm = SVC(kernel='linear', C=1.0, random_state=42)
    model_svm.fit(X_train_scaled, y_train)
    
    # Simpan model dan scaler menggunakan pickle
    with open('model_svm.pkl', 'wb') as f:
        pickle.dump(model_svm, f)
        
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
        
    print("Model SVM dan Scaler berhasil disimpan sebagai 'model_svm.pkl' dan 'scaler.pkl'")

if __name__ == '__main__':
    train_and_save_model()
