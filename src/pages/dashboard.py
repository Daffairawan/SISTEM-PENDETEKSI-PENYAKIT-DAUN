"""
Halaman A: Dashboard PlantCare Vision.
Menampilkan ringkasan metrik pemeriksaan, grafik hasil deteksi, dan riwayat terbaru.
"""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.database import ambil_semua_riwayat, ambil_statistik
from src.ui import render_header, render_kartu_metrik


def render_halaman_dashboard() -> None:
    """Merender halaman Dashboard berdasarkan data nyata di SQLite."""
    render_header(
        "📊 Dashboard Pemantauan Tanaman",
        "Ringkasan pemeriksaan kondisi daun tomat berbasis data SQLite secara langsung.",
    )

    statistik = ambil_statistik()
    riwayat_terbaru = ambil_semua_riwayat(limit=5)

    col1, col2, col3 = st.columns(3)
    with col1:
        render_kartu_metrik("🧪", "Total Pemeriksaan", statistik["total_pemeriksaan"], "#1B4332")
    with col2:
        render_kartu_metrik("🌱", "Daun Sehat", statistik["jumlah_sehat"], "#2D6A4F")
    with col3:
        render_kartu_metrik("⚠️", "Terindikasi Penyakit", statistik["jumlah_penyakit"], "#C94A4A")

    st.divider()

    kolom_grafik, kolom_ringkas = st.columns([1.2, 1])

    with kolom_grafik:
        st.subheader("📈 Grafik Hasil Deteksi")
        distribusi = statistik["distribusi_penyakit"]
        if not distribusi:
            st.info(
                "Belum ada data pemeriksaan tersimpan. "
                "Silakan lakukan deteksi pada menu **Deteksi Penyakit** untuk melihat grafik."
            )
        else:
            label_kelas = list(distribusi.keys())
            nilai_jumlah = list(distribusi.values())
            warna_batang = [
                "#2D6A4F" if nama == "Daun Sehat" else "#52B788"
                for nama in label_kelas
            ]

            fig, ax = plt.subplots(figsize=(6.5, 4))
            bars = ax.barh(label_kelas, nilai_jumlah, color=warna_batang, edgecolor="#1B4332")
            ax.invert_yaxis()
            ax.set_xlabel("Jumlah Pemeriksaan")
            ax.set_title("Distribusi Hasil Deteksi Daun Tomat")
            ax.grid(axis="x", alpha=0.25)

            for bar in bars:
                lebar = bar.get_width()
                ax.text(
                    lebar + 0.1,
                    bar.get_y() + bar.get_height() / 2,
                    f"{int(lebar)}",
                    va="center",
                    color="#1B4332",
                    fontweight="bold",
                )

            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

    with kolom_ringkas:
        st.subheader("🕒 Riwayat Pemeriksaan Terbaru")
        if not riwayat_terbaru:
            st.info("Belum ada riwayat pemeriksaan terbaru.")
        else:
            df = pd.DataFrame(riwayat_terbaru)[
                ["tanggal_waktu", "nama_penyakit", "tingkat_keyakinan", "metode_input"]
            ]
            df.columns = ["Waktu", "Hasil Deteksi", "Keyakinan (%)", "Metode"]
            st.dataframe(df, width="stretch", hide_index=True)
