"""
Halaman C: Riwayat Deteksi.
Menampilkan daftar hasil pemeriksaan yang tersimpan di database SQLite lengkap dengan foto daun.
"""

from pathlib import Path

import streamlit as st

from src.config import BASE_DIR, DISEASE_INFO, STATUS_SEHAT
from src.database import ambil_semua_riwayat, hapus_riwayat
from src.ui import render_header


def render_halaman_riwayat() -> None:
    """Merender halaman Riwayat Deteksi dengan filter kategori dan tampilan kartu foto."""
    render_header(
        "🗂️ Riwayat Deteksi Penyakit",
        "Arsip hasil pemeriksaan daun tomat yang tersimpan di database SQLite.",
    )

    opsi_filter = {"Semua": "Semua"}
    for kode, info in DISEASE_INFO.items():
        opsi_filter[info["nama_indonesia"]] = kode

    pilihan_label = st.selectbox("Filter Kategori Kondisi Daun", options=list(opsi_filter.keys()))
    kode_filter = opsi_filter[pilihan_label]

    daftar_riwayat = ambil_semua_riwayat(filter_kelas=kode_filter)

    if not daftar_riwayat:
        st.info("Belum ada data riwayat deteksi yang sesuai dengan filter saat ini.")
        return

    st.caption(f"Menampilkan {len(daftar_riwayat)} catatan pemeriksaan (urutan terbaru di atas).")

    for item in daftar_riwayat:
        badge_class = "badge-sehat" if item["status_daun"] == STATUS_SEHAT else "badge-sakit"
        with st.container(border=True):
            kolom_foto, kolom_detail, kolom_aksi = st.columns([1, 2.2, 0.7])

            with kolom_foto:
                path_gbr = Path(item["path_gambar"])
                if not path_gbr.is_absolute():
                    path_gbr = BASE_DIR / path_gbr
                if path_gbr.exists():
                    st.image(str(path_gbr), width="stretch")
                else:
                    st.caption("Foto daun tidak ditemukan di penyimpanan.")

            with kolom_detail:
                st.markdown(f'<span class="{badge_class}">{item["status_daun"]}</span>', unsafe_allow_html=True)
                st.markdown(f"#### {item['nama_penyakit']}")
                st.write(f"**Tanggal & Waktu:** {item['tanggal_waktu']}")
                st.write(f"**Tingkat Keyakinan Model:** {item['tingkat_keyakinan']:.2f}%")
                st.write(f"**Metode Pemeriksaan:** {item['metode_input']}")

            with kolom_aksi:
                if st.button("🗑️ Hapus", key=f"hapus_{item['id']}", width="stretch"):
                    hapus_riwayat(item["id"])
                    st.rerun()
