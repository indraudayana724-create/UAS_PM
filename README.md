# Klasifikasi Risiko Gagal Jantung Menggunakan Logistic Regression (UAS Pembelajaran Mesin)

- **Nama:** I Made Indra Udayana
- **NIM:** 2413231025
- **Kelas:** Informatika (Semester V)
- **Dosen Pengampu:** I Made Anom Mahartha Dinata, S.Kom., M.Kom.
- **Institusi:** Program Studi Informatika, Fakultas Sains dan Teknologi, UHN I Gusti Bagus Sugriwa Denpasar

## Struktur Repositori
```text
├── config.json                              # Konfigurasi seed, split, parameter CV, path
├── requirements.txt                         # Dependensi Python
├── train_uas.py                             # Skrip utama training, CV, evaluasi & simpan model (scikit-learn)
├── predict_baru.py                          # Contoh inferensi data pasien baru
├── data/
│   ├── dataset_jantung_mentah.csv           # Dataset mentah hasil rekonstruksi UTS (203 baris)
│   └── dataset_jantung_siap_UAS.csv         # Dataset bersih tanpa duplikat sebelum split (200 baris)
├── models/
│   └── model_gagal_jantung_logreg.pkl       # Bundel model Logistic Regression + parameter preprocessing
└── README.md
```

## Cara Menjalankan
1. Instal dependensi:
   ```bash
   pip install -r requirements.txt
   ```
2. Jalankan pelatihan, validasi silang 5-fold, evaluasi test set, dan simpan pipeline model:
   ```bash
   python train_uas.py
   ```
3. Jalankan contoh prediksi pasien baru:
   ```bash
   python predict_baru.py
   ```

## Tautan Data & Sumber
- Sumber data saat UTS: dataset simulasi medis klinis (`np.random.seed(42)`, 200 baris unik + 3 duplikat). Untuk implementasi klinis nyata, ganti path pada `config.json` dengan dataset publik terverifikasi seperti UCI/Kaggle Heart Disease.
- Penggunaan AI: Asisten AI digunakan untuk membantu penyusunan ulang pipeline bebas *data leakage*, pembuatan visualisasi evaluasi, serta draf laporan dan slide presentasi; seluruh kode, hasil metrik, dan interpretasi tetap ditinjau dan harus dipahami oleh mahasiswa.
