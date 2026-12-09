"""
Pengujian alur end-to-end (Tahap 5):
Pelatihan model -> Simpan & Muat model -> Prediksi -> Simpan gambar & riwayat SQLite -> Statistik.
Seluruh proses berjalan di folder sementara agar database dan folder model utama tetap bersih.
"""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from src.camera import simpan_gambar_deteksi
from src.config import CLASS_NAMES
from src.database import ambil_semua_riwayat, ambil_statistik, init_db, simpan_riwayat
from src.model import muat_metadata_model, muat_model, prediksi_daun
from train_model import jalankan_pelatihan


class TestAlurEndToEnd(unittest.TestCase):
    """Menguji seluruh rantai proses dari pelatihan hingga penyimpanan riwayat deteksi."""

    def test_alur_pelatihan_prediksi_dan_riwayat_lengkap(self) -> None:
        """Memastikan train_model -> prediksi_daun -> simpan_riwayat berjalan terpadu."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            dataset_dir = root / "dataset"
            models_dir = root / "models"
            model_path = models_dir / "uji_e2e.keras"
            meta_path = models_dir / "uji_meta.json"
            uploads_dir = root / "uploads"
            db_path = root / "plantcare_e2e.db"

            # Buat dataset sintetis sementara (8 gambar per kelas = 32 gambar)
            warna_kelas = {
                "Bacterial Spot": (80, 60, 40),
                "Early Blight": (150, 110, 40),
                "Healthy": (40, 160, 60),
                "Late Blight": (70, 80, 70),
            }
            for kelas in CLASS_NAMES:
                folder = dataset_dir / kelas
                folder.mkdir(parents=True, exist_ok=True)
                for idx in range(8):
                    arr = np.full((64, 64, 3), warna_kelas[kelas], dtype=np.uint8)
                    Image.fromarray(arr).save(folder / f"sample_{idx}.jpg")

            # 1. Jalankan pelatihan dan evaluasi pada folder sementara
            metadata = jalankan_pelatihan(
                dataset_dir=dataset_dir,
                epochs=1,
                batch_size=8,
                weights=None,
                models_dir=models_dir,
                model_path=model_path,
                metadata_path=meta_path,
            )
            self.assertIsNotNone(metadata)
            self.assertTrue(model_path.exists())
            self.assertTrue(meta_path.exists())
            self.assertTrue((models_dir / "training_history.png").exists())
            self.assertTrue((models_dir / "confusion_matrix.png").exists())
            self.assertEqual(muat_metadata_model(meta_path)["total_gambar_dataset"], 32)

            # 2. Muat model lalu lakukan prediksi
            model = muat_model(model_path)
            contoh_daun = np.full((240, 240, 3), (40, 160, 60), dtype=np.uint8)
            hasil = prediksi_daun(model, contoh_daun)
            self.assertIn(hasil["kode_kelas"], CLASS_NAMES)

            # 3. Simpan gambar & hasil deteksi ke database SQLite sementara
            init_db(db_path)
            path_gbr = simpan_gambar_deteksi(contoh_daun, prefix="uji", uploads_dir=uploads_dir)
            self.assertTrue(Path(path_gbr).exists())

            row_id = simpan_riwayat(
                kode_kelas=hasil["kode_kelas"],
                tingkat_keyakinan=hasil["tingkat_keyakinan"],
                metode_input="Unggah Gambar",
                path_gambar=path_gbr,
                db_path=db_path,
            )
            self.assertGreater(row_id, 0)

            stats = ambil_statistik(db_path=db_path)
            riwayat = ambil_semua_riwayat(db_path=db_path)
            self.assertEqual(stats["total_pemeriksaan"], 1)
            self.assertEqual(len(riwayat), 1)
            self.assertEqual(riwayat[0]["nama_penyakit"], hasil["nama_penyakit"])


if __name__ == "__main__":
    unittest.main()
