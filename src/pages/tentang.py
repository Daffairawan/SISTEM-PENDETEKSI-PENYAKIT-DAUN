"""
Halaman E: Tentang Sistem PlantCare Vision.
Menjelaskan tujuan aplikasi, teknologi, arsitektur model kecerdasan buatan, dan informasi dataset.
"""

import pandas as pd
import streamlit as st

from src.config import (
    DATASET_DIR,
    DISEASE_INFO,
    IMAGE_SIZE,
    MODEL_PATH,
    MODELS_DIR,
)
from src.model import muat_metadata_model
from src.ui import render_header
from train_model import periksa_dataset


def render_halaman_tentang() -> None:
    """Merender halaman Tentang Sistem secara transparan sesuai kondisi model dan dataset aktual."""
    render_header(
        "ℹ️ Tentang Sistem PlantCare Vision",
        "Informasi tujuan aplikasi, teknologi inti, model kecerdasan buatan, dan dataset.",
    )

    st.subheader("🎯 Tujuan Aplikasi")
    st.markdown(
        """
        <div class="kartu-konten">
            <strong>PlantCare Vision</strong> adalah aplikasi berbasis web untuk membantu mendeteksi dan
            mengidentifikasi kondisi penyakit pada daun tanaman tomat secara cepat melalui dua metode:
            <ul>
                <li><strong>Kamera Laptop Langsung (Real-Time):</strong> menangkap citra daun secara langsung menggunakan OpenCV.</li>
                <li><strong>Unggah Gambar:</strong> menganalisis foto daun tomat yang tersimpan di komputer.</li>
            </ul>
            Setiap hasil pemeriksaan disimpan ke dalam database SQLite agar riwayat kesehatan tanaman dapat dipantau kembali.
        </div>
        """,
        unsafe_allow_html=True,
    )

    kolom_tek, kolom_ai = st.columns(2)

    with kolom_tek:
        st.subheader("🛠️ Teknologi yang Digunakan")
        teknologi = [
            {"Komponen": "Bahasa Pemrograman", "Teknologi": "Python 3.10"},
            {"Komponen": "Antarmuka Web", "Teknologi": "Streamlit"},
            {"Komponen": "Kecerdasan Buatan", "Teknologi": "TensorFlow / Keras"},
            {"Komponen": "Arsitektur Model", "Teknologi": "CNN Transfer Learning MobileNetV2"},
            {"Komponen": "Kamera & Olah Citra", "Teknologi": "OpenCV & Pillow"},
            {"Komponen": "Penyimpanan Riwayat", "Teknologi": "SQLite"},
        ]
        st.dataframe(pd.DataFrame(teknologi), width="stretch", hide_index=True)

    with kolom_ai:
        st.subheader("🧠 Informasi Model Kecerdasan Buatan")
        metadata = muat_metadata_model()
        st.write("**Arsitektur:** CNN dengan Transfer Learning **MobileNetV2**")
        st.write(f"**Ukuran Input Citra:** {IMAGE_SIZE[0]} x {IMAGE_SIZE[1]} piksel (RGB)")
        st.write("**Jumlah Kelas Target:** 4 kategori kondisi daun tomat")

        if metadata is None or not MODEL_PATH.exists():
            st.warning(
                "Model belum dilatih atau belum dievaluasi pada dataset. "
                "Oleh karena itu, belum ada angka akurasi pengujian yang ditampilkan."
            )
        else:
            st.success("Model terlatih tersedia dan telah dievaluasi pada data uji.")
            st.write(f"**Akurasi Data Uji:** {metadata.get('akurasi_uji', '-')}%")
            st.write(f"**Loss Data Uji:** {metadata.get('loss_uji', '-')}")
            st.write(f"**Waktu Pelatihan Terakhir:** {metadata.get('waktu_pelatihan', '-')}")

    grafik_latih = MODELS_DIR / "training_history.png"
    grafik_cm = MODELS_DIR / "confusion_matrix.png"
    if grafik_latih.exists() or grafik_cm.exists():
        st.subheader("📉 Grafik Evaluasi Pelatihan Model")
        col_g1, col_g2 = st.columns(2)
        with col_g1:
            if grafik_latih.exists():
                st.image(str(grafik_latih), caption="Grafik Akurasi & Loss Pelatihan", width="stretch")
        with col_g2:
            if grafik_cm.exists():
                st.image(str(grafik_cm), caption="Confusion Matrix Data Uji", width="stretch")

    st.subheader("🗂️ Informasi Dataset")
    jumlah_dataset = periksa_dataset(DATASET_DIR)
    baris_dataset = [
        {
            "Nama Kelas (Folder)": kode,
            "Nama Indonesia": info["nama_indonesia"],
            "Jumlah Gambar Saat Ini": jumlah_dataset.get(kode, 0),
        }
        for kode, info in DISEASE_INFO.items()
    ]
    st.dataframe(pd.DataFrame(baris_dataset), width="stretch", hide_index=True)
    st.caption(f"Lokasi folder dataset: `{DATASET_DIR}`")
