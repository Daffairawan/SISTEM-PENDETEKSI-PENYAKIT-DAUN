"""
Halaman D: Informasi Penyakit Daun Tomat.
Menampilkan 4 kategori kondisi daun beserta gambar referensi, penyebab, ciri-ciri, dan saran penanganan.
"""

import streamlit as st

from src.config import DISEASE_INFO, STATUS_SEHAT
from src.ui import ambil_path_gambar_penyakit, render_header


def render_halaman_informasi() -> None:
    """Merender halaman Informasi Penyakit untuk keempat kategori kondisi daun tomat."""
    render_header(
        "🌱 Informasi Penyakit Daun Tomat",
        "Panduan pengenalan ciri-ciri, penyebab, dan saran penanganan umum untuk 4 kondisi daun tomat.",
    )

    st.caption(
        "Catatan: Jika foto asli belum ditambahkan ke folder `assets/images/`, "
        "sistem menampilkan ilustrasi visual gejala sebagai panduan awal."
    )

    daftar_kelas = list(DISEASE_INFO.items())
    for idx in range(0, len(daftar_kelas), 2):
        kolom_baris = st.columns(2)
        for col, (kode_kelas, info) in zip(kolom_baris, daftar_kelas[idx : idx + 2]):
            with col:
                with st.container(border=True):
                    path_gambar = ambil_path_gambar_penyakit(kode_kelas)
                    st.image(str(path_gambar), width="stretch")

                    badge_class = "badge-sehat" if info["status"] == STATUS_SEHAT else "badge-sakit"
                    st.markdown(
                        f'<span class="{badge_class}">{info["status"]}</span>',
                        unsafe_allow_html=True,
                    )
                    st.subheader(f"{info['nama_indonesia']} ({info['nama_inggris']})")
                    st.write(f"**Penyebab:** {info['penyebab']}")

                    st.write("**Ciri-ciri:**")
                    for ciri in info["ciri_ciri"]:
                        st.write(f"- {ciri}")

                    st.write("**Saran Penanganan Umum:**")
                    for saran in info["penanganan"]:
                        st.write(f"- {saran}")
