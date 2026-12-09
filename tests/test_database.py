"""
Pengujian unit untuk modul konfigurasi dan database SQLite (Tahap 2).
Menggunakan database sementara agar database utama proyek tetap bersih.
"""

from pathlib import Path
import tempfile
import unittest

from src.config import CLASS_NAMES, DISEASE_INFO
from src.database import (
    ambil_semua_riwayat,
    ambil_statistik,
    hapus_riwayat,
    init_db,
    simpan_riwayat,
)


class TestKonfigurasiDanDatabase(unittest.TestCase):
    """Menguji konsistensi konfigurasi kelas dan operasi CRUD database SQLite."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "test_plantcare.db"
        init_db(self.db_path)

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_konsistensi_kategori_penyakit(self) -> None:
        """Memastikan keempat kategori daun tomat terdefinisi lengkap."""
        self.assertEqual(len(CLASS_NAMES), 4)
        self.assertEqual(set(CLASS_NAMES), set(DISEASE_INFO.keys()))

    def test_simpan_dan_ambil_riwayat_serta_statistik(self) -> None:
        """Memastikan data pemeriksaan dapat disimpan, difilter, dan dihitung statistiknya."""
        id_1 = simpan_riwayat(
            kode_kelas="Healthy",
            tingkat_keyakinan=94.5,
            metode_input="Unggah Gambar",
            path_gambar="data/uploads/uji_1.jpg",
            tanggal_waktu="2026-12-09 10:00:00",
            db_path=self.db_path,
        )
        id_2 = simpan_riwayat(
            kode_kelas="Early Blight",
            tingkat_keyakinan=88.25,
            metode_input="Kamera",
            path_gambar="data/uploads/uji_2.jpg",
            tanggal_waktu="2026-12-09 10:05:00",
            db_path=self.db_path,
        )

        self.assertGreater(id_2, id_1)

        semua = ambil_semua_riwayat(db_path=self.db_path)
        self.assertEqual(len(semua), 2)
        self.assertEqual(semua[0]["kode_kelas"], "Early Blight")
        self.assertEqual(semua[1]["nama_penyakit"], "Daun Sehat")

        terfilter = ambil_semua_riwayat(filter_kelas="Healthy", db_path=self.db_path)
        self.assertEqual(len(terfilter), 1)
        self.assertEqual(terfilter[0]["id"], id_1)

        stats = ambil_statistik(db_path=self.db_path)
        self.assertEqual(stats["total_pemeriksaan"], 2)
        self.assertEqual(stats["jumlah_sehat"], 1)
        self.assertEqual(stats["jumlah_penyakit"], 1)
        self.assertEqual(stats["distribusi_penyakit"]["Daun Sehat"], 1)
        self.assertEqual(stats["distribusi_penyakit"]["Penyakit Bercak Daun Awal"], 1)

    def test_validasi_input_dan_hapus(self) -> None:
        """Memastikan input tidak valid ditolak dan fungsi hapus bekerja benar."""
        with self.assertRaises(ValueError):
            simpan_riwayat("Unknown Class", 80.0, "Kamera", "a.jpg", db_path=self.db_path)

        with self.assertRaises(ValueError):
            simpan_riwayat("Healthy", 120.0, "Kamera", "a.jpg", db_path=self.db_path)

        row_id = simpan_riwayat("Late Blight", 75.0, "Kamera", "a.jpg", db_path=self.db_path)
        self.assertTrue(hapus_riwayat(row_id, db_path=self.db_path))
        self.assertFalse(hapus_riwayat(row_id, db_path=self.db_path))
        self.assertEqual(len(ambil_semua_riwayat(db_path=self.db_path)), 0)


if __name__ == "__main__":
    unittest.main()
