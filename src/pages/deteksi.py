"""
Halaman B: Deteksi Penyakit Daun Tomat.
Mendukung dua metode input: Kamera laptop secara langsung (real-time) dan Unggah gambar.
"""

import time

import streamlit as st

from src.camera import (
    baca_frame_rgb,
    buka_kamera,
    konversi_file_ke_rgb,
    simpan_gambar_deteksi,
    tingkatkan_tampilan_frame,
)
from src.config import DISEASE_INFO, MODEL_PATH, STATUS_SEHAT
from src.database import simpan_riwayat
from src.model import muat_model, prediksi_daun
from src.ui import render_header


@st.cache_resource
def _muat_model_cached(model_path_str: str, waktu_modifikasi: float):
    """Memuat model terlatih sekali dan menyimpannya di cache Streamlit."""
    del waktu_modifikasi  # Digunakan sebagai kunci cache saat file model diperbarui
    return muat_model(model_path_str)


def _tampilkan_hasil_prediksi(hasil: dict, metode_input: str, gambar_rgb, simpan_otomatis: bool = True) -> None:
    """Menampilkan hasil klasifikasi penyakit, keyakinan model, saran penanganan, dan menyimpan ke SQLite."""
    info = DISEASE_INFO[hasil["kode_kelas"]]
    badge_class = "badge-sehat" if hasil["status_daun"] == STATUS_SEHAT else "badge-sakit"

    st.markdown("### 🔬 Hasil Identifikasi Penyakit")
    st.markdown(
        f"""
        <div class="kartu-konten">
            <span class="{badge_class}">{hasil['status_daun']}</span>
            <h3 style="margin: 0.5rem 0 0.2rem 0; color: #1B4332;">
                {hasil['nama_penyakit']} <small style="color: #2D6A4F;">({hasil['nama_inggris']})</small>
            </h3>
            <p style="margin: 0.25rem 0 0 0;">
                <strong>Tingkat Keyakinan Model:</strong> {hasil['tingkat_keyakinan']:.2f}%
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.progress(min(1.0, max(0.0, hasil["tingkat_keyakinan"] / 100.0)))

    with st.expander("📊 Rincian Probabilitas Seluruh Kategori", expanded=False):
        for nama_kat, nilai_persen in hasil["rincian_probabilitas"].items():
            st.write(f"- **{nama_kat}:** {nilai_persen:.2f}%")

    with st.expander("🩺 Ciri-ciri & Saran Penanganan Umum", expanded=True):
        st.write(f"**Penyebab:** {info['penyebab']}")
        st.write("**Ciri-ciri Utama:**")
        for ciri in info["ciri_ciri"]:
            st.write(f"- {ciri}")
        st.write("**Saran Penanganan Umum:**")
        for saran in info["penanganan"]:
            st.write(f"- {saran}")

    if simpan_otomatis:
        prefix = "kamera" if metode_input == "Kamera" else "unggah"
        path_tersimpan = simpan_gambar_deteksi(gambar_rgb, prefix=prefix)
        simpan_riwayat(
            kode_kelas=hasil["kode_kelas"],
            tingkat_keyakinan=hasil["tingkat_keyakinan"],
            metode_input=metode_input,
            path_gambar=path_tersimpan,
        )
        st.success(f"Hasil pemeriksaan berhasil disimpan ke database riwayat (`{path_tersimpan}`).")


def _kelola_input_unggah(model):
    """Menangani alur deteksi melalui unggah file gambar dari komputer."""
    file_gambar = st.file_uploader(
        "Pilih foto daun tomat dari komputer",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        help="Gunakan foto daun tomat yang jelas dan cukup cahaya agar hasil lebih akurat.",
    )

    if file_gambar is None:
        st.info("Silakan unggah gambar daun tomat untuk melihat pratinjau dan memulai deteksi.")
        return

    gambar_rgb = konversi_file_ke_rgb(file_gambar)
    kolom_preview, kolom_aksi = st.columns([1.2, 1])

    with kolom_preview:
        st.image(
            tingkatkan_tampilan_frame(gambar_rgb),
            caption="Pratinjau Gambar Daun",
            width="stretch",
        )

    with kolom_aksi:
        st.markdown(
            """
            <div class="kartu-konten">
                <strong>Siap Dianalisis</strong><br>
                Klik tombol di bawah untuk menjalankan klasifikasi menggunakan model CNN MobileNetV2.
            </div>
            """,
            unsafe_allow_html=True,
        )
        mulai = st.button("🔍 Mulai Deteksi", key="btn_deteksi_unggah", width="stretch")

    if mulai:
        if model is None:
            st.error("Model AI belum tersedia. Latih model terlebih dahulu melalui `train_model.py`.")
            return
        with st.spinner("Sedang menganalisis gambar daun..."):
            hasil = prediksi_daun(model, gambar_rgb)
        _tampilkan_hasil_prediksi(hasil, metode_input="Unggah Gambar", gambar_rgb=gambar_rgb)


def _kelola_input_kamera(model):
    """Menangani alur deteksi menggunakan kamera laptop secara langsung (real-time OpenCV)."""
    if "kamera_aktif" not in st.session_state:
        st.session_state["kamera_aktif"] = False
    if "frame_kamera_terakhir" not in st.session_state:
        st.session_state["frame_kamera_terakhir"] = None

    indeks_kamera = st.number_input("Indeks Perangkat Kamera", min_value=0, max_value=5, value=0, step=1)

    kolom_btn1, kolom_btn2, kolom_btn3 = st.columns(3)
    with kolom_btn1:
        if st.button("▶️ Nyalakan Kamera Live", width="stretch"):
            st.session_state["kamera_aktif"] = True
    with kolom_btn2:
        if st.button("⏹️ Matikan Kamera", width="stretch"):
            st.session_state["kamera_aktif"] = False
    with kolom_btn3:
        tombol_deteksi_frame = st.button("🔍 Mulai Deteksi", key="btn_deteksi_kamera", width="stretch")

    deteksi_realtime = st.checkbox(
        "Tampilkan prediksi real-time pada feed kamera (tanpa menyimpan otomatis ke database)",
        value=False,
        disabled=(model is None),
    )

    area_kamera = st.empty()
    area_status_realtime = st.empty()

    if tombol_deteksi_frame:
        st.session_state["kamera_aktif"] = False
        frame = st.session_state.get("frame_kamera_terakhir")
        if frame is None:
            # Coba tangkap satu frame langsung jika kamera belum sempat dinyalakan
            cap = buka_kamera(int(indeks_kamera))
            try:
                frame = baca_frame_rgb(cap)
            finally:
                cap.release()

        if frame is None:
            st.error(
                "Tidak dapat mengambil gambar dari kamera laptop. "
                "Pastikan webcam terhubung dan tidak sedang dipakai aplikasi lain."
            )
        else:
            st.session_state["frame_kamera_terakhir"] = frame
            area_kamera.image(tingkatkan_tampilan_frame(frame), caption="Frame Daun Tertangkap", width="stretch")
            if model is None:
                st.error("Model AI belum tersedia. Latih model terlebih dahulu melalui `train_model.py`.")
            else:
                with st.spinner("Menganalisis tangkapan kamera..."):
                    hasil = prediksi_daun(model, frame)
                _tampilkan_hasil_prediksi(hasil, metode_input="Kamera", gambar_rgb=frame)
        return

    if st.session_state["kamera_aktif"]:
        cap = buka_kamera(int(indeks_kamera))
        if not cap.isOpened():
            cap.release()
            st.session_state["kamera_aktif"] = False
            st.error(
                "Kamera laptop tidak terdeteksi oleh OpenCV. "
                "Periksa izin kamera Windows atau coba gunakan opsi kamera browser di bawah."
            )
        else:
            try:
                while st.session_state["kamera_aktif"]:
                    frame_rgb = baca_frame_rgb(cap)
                    if frame_rgb is None:
                        st.warning("Gagal membaca frame dari kamera.")
                        break
                    st.session_state["frame_kamera_terakhir"] = frame_rgb
                    area_kamera.image(
                        tingkatkan_tampilan_frame(frame_rgb),
                        caption="Pratinjau Kamera Langsung (OpenCV) — Klik 'Mulai Deteksi' untuk menganalisis & menyimpan",
                        width="stretch",
                    )
                    if deteksi_realtime and model is not None:
                        hasil_rt = prediksi_daun(model, frame_rgb)
                        area_status_realtime.info(
                            f"Prediksi Langsung: **{hasil_rt['nama_penyakit']}** "
                            f"({hasil_rt['tingkat_keyakinan']:.2f}%)"
                        )
                    time.sleep(0.08)
            finally:
                cap.release()
    elif st.session_state.get("frame_kamera_terakhir") is not None:
        area_kamera.image(
            tingkatkan_tampilan_frame(st.session_state["frame_kamera_terakhir"]),
            caption="Frame Kamera Terakhir",
            width="stretch",
        )
    else:
        st.info("Klik **Nyalakan Kamera Live** untuk membuka pratinjau kamera laptop secara langsung.")

    with st.expander("📸 Alternatif: Ambil Foto Lewat Kamera Browser", expanded=False):
        foto_browser = st.camera_input("Ambil foto daun menggunakan kamera browser")
        if foto_browser is not None:
            gambar_browser = konversi_file_ke_rgb(foto_browser)
            if st.button("🔍 Mulai Deteksi Foto Browser", width="stretch"):
                if model is None:
                    st.error("Model AI belum tersedia. Latih model terlebih dahulu melalui `train_model.py`.")
                else:
                    hasil_b = prediksi_daun(model, gambar_browser)
                    _tampilkan_hasil_prediksi(hasil_b, metode_input="Kamera", gambar_rgb=gambar_browser)


def render_halaman_deteksi() -> None:
    """Merender halaman Deteksi Penyakit (Kamera & Unggah Gambar)."""
    render_header(
        "📷 Deteksi Penyakit Daun Tomat",
        "Identifikasi kondisi daun tomat menggunakan kamera laptop secara langsung atau unggah gambar.",
    )

    model = None
    if MODEL_PATH.exists():
        model = _muat_model_cached(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
    else:
        st.warning(
            "Model AI terlatih (`models/plantcare_mobilenetv2.keras`) belum tersedia. "
            "Anda tetap dapat melihat pratinjau kamera/gambar, namun proses deteksi baru dapat berjalan "
            "setelah model dilatih menggunakan `train_model.py`."
        )

    metode = st.radio(
        "Pilih Metode Input Gambar",
        options=["📁 Unggah Gambar dari Komputer", "📷 Kamera Laptop (Real-Time)"],
        horizontal=True,
    )
    st.divider()

    if metode.startswith("📁"):
        _kelola_input_unggah(model)
    else:
        _kelola_input_kamera(model)
