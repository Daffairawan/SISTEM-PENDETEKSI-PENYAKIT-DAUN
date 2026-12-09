"""
PlantCare Vision - Aplikasi Utama
Sistem Cerdas untuk Mendeteksi Penyakit Daun Tanaman Tomat Berbasis Kamera.
"""

import streamlit as st

from src.config import MODEL_PATH, pastikan_direktori
from src.database import init_db
from src.pages.dashboard import render_halaman_dashboard
from src.pages.deteksi import render_halaman_deteksi
from src.pages.informasi import render_halaman_informasi
from src.pages.riwayat import render_halaman_riwayat
from src.pages.tentang import render_halaman_tentang
from src.ui import terapkan_gaya_modern


st.set_page_config(
    page_title="PlantCare Vision",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)


HALAMAN_NAVIGASI = {
    "📊 Dashboard": render_halaman_dashboard,
    "📷 Deteksi Penyakit": render_halaman_deteksi,
    "🗂️ Riwayat Deteksi": render_halaman_riwayat,
    "🌱 Informasi Penyakit": render_halaman_informasi,
    "ℹ️ Tentang Sistem": render_halaman_tentang,
}


def main() -> None:
    """Menginisialisasi aplikasi dan merender halaman yang dipilih dari sidebar."""
    pastikan_direktori()
    init_db()
    terapkan_gaya_modern()

    with st.sidebar:
        st.markdown("## 🌿 PlantCare Vision")
        st.caption("Modern Agriculture Technology")
        st.divider()

        pilihan_halaman = st.radio(
            "Navigasi Aplikasi",
            options=list(HALAMAN_NAVIGASI.keys()),
        )

        st.divider()
        if MODEL_PATH.exists():
            st.success("Model AI: Siap Digunakan")
        else:
            st.warning("Model AI: Belum Dilatih")
        st.caption("Deteksi Penyakit Daun Tomat")

    HALAMAN_NAVIGASI[pilihan_halaman]()


if __name__ == "__main__":
    main()
