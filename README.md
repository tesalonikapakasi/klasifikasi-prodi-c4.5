# 🎓 Sistem Klasifikasi Program Studi Berdasarkan Minat dan Skill

Aplikasi ini merupakan sistem klasifikasi Program Studi (Prodi) berbasis data minat, kemampuan (skill), pengalaman, dan faktor pendukung lainnya menggunakan pendekatan Data Mining menggunakan algoritma C4.5. Sistem ini dibangun menggunakan Python dan Streamlit sebagai antarmuka interaktif.

---

## 📖 Deskripsi

Sistem ini membantu dalam merekomendasikan Program Studi yang sesuai berdasarkan:

- Nilai Rata-Rata
- Minat (Logika, Teknologi, Industri, Kelistrikan, Sipil, Bisnis, dll)
- Skill (Logika, Komputer, Numerik, Komunikasi, dll)
- Pengalaman (Organisasi, Lomba, Sosial)
- Faktor psikologis dan lingkungan

Dataset diproses untuk menghasilkan label target (Program Studi) menggunakan metode:

- Rule-Based
- Hybrid (Minat + Skill

Aplikasi menampilkan:
- Statistik dataset
- Jumlah Program Studi
- Distribusi data
- Hasil klasifikasi

---

## 🛠 Teknologi yang Digunakan

- Python 3.10+
- Pandas
- NumPy
- Scikit-Learn
- Streamlit

---

## 📂 Struktur Project
KLASIFIKASI-PRODI/
│
├── models/               # Folder penyimpanan model hasil training
│
├── src/
│   ├── classifier.py     # Proses training & klasifikasi model
│   └── app.py            # Aplikasi utama Streamlit
│
├── sample_data.csv       # Dataset contoh
├── requirements.txt      # Daftar dependency
└── README.md             # Dokumentasi project



---

## 🚀 Cara Menjalankan Aplikasi

### 1️⃣ Install Dependencies

```bash
pip install streamlit pandas numpy scikit-learn
2️⃣ Jalankan Streamlit
streamlit run app.py
Aplikasi akan berjalan di browser secara otomatis.

📊 Metodologi
Data Cleaning dan Preprocessing

Pembuatan Target (Rule-Based / Hybrid / Clustering)

Split Data Training & Testing

Training Model

Evaluasi Model

Implementasi pada Streamlit

🎯 Tujuan Sistem
Membantu siswa menentukan Program Studi yang sesuai

Mengurangi kesalahan pemilihan jurusan

Memberikan rekomendasi berbasis data

👤 Author
Nama: Tesalonika Pakasi
Project: Klasifikasi Program Studi
Tahun: 2025

📌 Catatan
Pastikan file dataset tersedia sebelum menjalankan aplikasi.
Jika terjadi error terkait kolom, periksa kembali nama kolom pada dataset.

