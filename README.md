# 🌿 PlantCare Vision

**Pengembangan Sistem Cerdas untuk Mendeteksi Penyakit Daun Tanaman Tomat Berbasis Kamera**

PlantCare Vision adalah aplikasi web bertema *Modern Agriculture Technology* untuk membantu mendeteksi dan mengidentifikasi kondisi daun tanaman tomat menggunakan dua metode:
1. **Kamera laptop secara langsung (*real-time*)** melalui OpenCV.
2. **Mengunggah gambar daun** dari komputer.

---

## 🎯 Kategori Kondisi Daun Tomat
1. **Daun Sehat** (*Healthy*)
2. **Penyakit Bercak Daun Awal** (*Early Blight*)
3. **Penyakit Busuk Daun** (*Late Blight*)
4. **Penyakit Bercak Bakteri** (*Bacterial Spot*)

---

## 🛠️ Teknologi yang Digunakan
- **Python 3.10**
- **Streamlit** (antarmuka web dan dashboard interaktif)
- **TensorFlow / Keras** dengan **CNN Transfer Learning MobileNetV2**
- **OpenCV & Pillow** (akses kamera dan pemrosesan citra)
- **SQLite** (penyimpanan riwayat hasil deteksi)
- **Pandas, Matplotlib, Scikit-Learn** (pengolahan data, grafik, dan evaluasi model)

---

## 📁 Struktur Proyek
```text
sistem pendeteksi penyakit daun/
├── .streamlit/config.toml        # Tema warna hijau tua, hijau daun, putih
├── assets/images/                # Gambar/ilustrasi referensi 4 kondisi daun
├── data/
│   ├── dataset/                  # Dataset latih per folder kelas
│   └── uploads/                  # Foto daun hasil pemeriksaan
├── database/plantcare.db         # Database SQLite riwayat deteksi
├── models/                       # Model terlatih (.keras), grafik evaluasi, & metadata
├── src/
│   ├── pages/                    # 5 halaman utama aplikasi Streamlit
│   ├── camera.py                 # Modul kamera OpenCV & olah gambar
│   ├── config.py                 # Pengaturan path & informasi 4 kondisi daun
│   ├── database.py               # Operasi simpan & baca riwayat SQLite
│   ├── model.py                  # Arsitektur MobileNetV2 & fungsi prediksi
│   └── ui.py                     # Komponen desain Modern Agriculture Technology
├── tests/                        # Pengujian otomatis (unittest)
├── app.py                        # File utama aplikasi Streamlit
├── requirements.txt              # Daftar kebutuhan library
└── train_model.py                # Skrip pelatihan & evaluasi model AI
```

---

## 🚀 Cara Menjalankan Aplikasi

1. **Instal kebutuhan library** (menggunakan Python 3.10):
   ```powershell
   python -m pip install -r requirements.txt
   ```

2. **Siapkan Dataset & Latih Model AI** *(diperlukan agar fitur deteksi aktif)*:
   Masukkan gambar daun tomat ke masing-masing folder berikut (misalnya dari dataset PlantVillage):
   - `data/dataset/Healthy/`
   - `data/dataset/Early Blight/`
   - `data/dataset/Late Blight/`
   - `data/dataset/Bacterial Spot/`

   Lalu jalankan skrip pelatihan:
   ```powershell
   python train_model.py --epochs 15 --batch-size 32
   ```
   Setelah selesai, model terlatih akan tersimpan di `models/plantcare_mobilenetv2.keras` beserta grafik evaluasi dan metrik pengujian di `models/model_metadata.json`.

3. **Jalankan Aplikasi Web**:
   ```powershell
   python -m streamlit run app.py
   ```

---

## 🧪 Menjalankan Pengujian Otomatis
```powershell
python -m unittest discover -s tests -v
```
