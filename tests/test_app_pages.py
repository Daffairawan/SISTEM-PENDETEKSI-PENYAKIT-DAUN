"""
Pengujian terpadu untuk modul kamera, ilustrasi UI, dan seluruh 5 halaman Streamlit (Tahap 4).
"""

import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

from src.camera import (
    konversi_file_ke_rgb,
    simpan_gambar_deteksi,
    tingkatkan_tampilan_frame,
)
from src.config import DISEASE_INFO
from src.ui import ambil_path_gambar_penyakit


class TestKameraUIHalaman(unittest.TestCase):
    """Menguji utilitas kamera/gambar, ilustrasi penyakit, dan navigasi 5 halaman aplikasi."""

    def test_kamera_konversi_resize_dan_simpan(self) -> None:
        """Memastikan gambar dapat dikonversi ke RGB, di-resize proporsional, dan disimpan."""
        buf = io.BytesIO()
        Image.new("RGBA", (1200, 600), color=(34, 139, 34, 255)).save(buf, format="PNG")
        buf.seek(0)

        rgb = konversi_file_ke_rgb(buf)
        self.assertEqual(rgb.shape, (600, 1200, 3))

        resized = tingkatkan_tampilan_frame(rgb, lebar_maks=600)
        self.assertEqual(resized.shape, (300, 600, 3))

        with tempfile.TemporaryDirectory() as tmp_dir:
            path_hasil = simpan_gambar_deteksi(resized, prefix="uji", uploads_dir=Path(tmp_dir))
            self.assertTrue(Path(path_hasil).exists())

    def test_ilustrasi_penyakit_semua_kelas(self) -> None:
        """Memastikan gambar referensi tersedia/dibuat untuk keempat kondisi daun."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            for kode in DISEASE_INFO:
                path_gbr = ambil_path_gambar_penyakit(kode, assets_dir=Path(tmp_dir))
                self.assertTrue(path_gbr.exists())

    def test_navigasi_lima_halaman_streamlit(self) -> None:
        """Memastikan kelima halaman aplikasi Streamlit berjalan tanpa error."""
        at = AppTest.from_file("app.py", default_timeout=60)
        at.run()
        self.assertFalse(at.exception)

        opsi_halaman = list(at.sidebar.radio[0].options)
        self.assertEqual(len(opsi_halaman), 5)

        for nama_halaman in opsi_halaman:
            at.sidebar.radio[0].set_value(nama_halaman)
            at.run()
            self.assertFalse(at.exception, f"Error pada halaman {nama_halaman}: {at.exception}")

            if nama_halaman == "📷 Deteksi Penyakit":
                # Uji perpindahan ke opsi Kamera Laptop (Real-Time)
                at.radio[0].set_value("📷 Kamera Laptop (Real-Time)")
                at.run()
                self.assertFalse(at.exception, f"Error saat memilih mode kamera: {at.exception}")


if __name__ == "__main__":
    unittest.main()
