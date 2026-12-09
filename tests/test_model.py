"""
Pengujian unit untuk modul model AI MobileNetV2 dan utilitas dataset (Tahap 3).
"""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from src.config import CLASS_NAMES
from src.model import (
    bangun_model_mobilenetv2,
    muat_metadata_model,
    muat_model,
    prediksi_daun,
    siapkan_gambar_untuk_prediksi,
    simpan_metadata_model,
)
from train_model import periksa_dataset


class TestModelDanDataset(unittest.TestCase):
    """Menguji arsitektur model, simpan/muat, praproses gambar, dan cek dataset."""

    def test_praproses_gambar_berbagai_channel(self) -> None:
        """Memastikan gambar grayscale, RGB, dan RGBA diproses menjadi (1, 224, 224, 3)."""
        gray = np.zeros((100, 120), dtype=np.uint8)
        rgb = np.zeros((300, 250, 3), dtype=np.uint8)
        rgba = np.zeros((150, 150, 4), dtype=np.uint8)

        for img in (gray, rgb, rgba):
            batch = siapkan_gambar_untuk_prediksi(img)
            self.assertEqual(batch.shape, (1, 224, 224, 3))
            self.assertEqual(batch.dtype, np.float32)

    def test_bangun_simpan_muat_dan_prediksi(self) -> None:
        """Memastikan model MobileNetV2 dapat dibangun, disimpan, dimuat ulang, dan memprediksi."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_file = Path(tmp_dir) / "uji_model.keras"
            meta_file = Path(tmp_dir) / "uji_meta.json"

            model = bangun_model_mobilenetv2(weights=None)
            model.save(str(model_file))

            model_dimuat = muat_model(model_file)
            gambar_dummy = np.full((240, 240, 3), 128, dtype=np.uint8)
            hasil = prediksi_daun(model_dimuat, gambar_dummy)

            self.assertIn(hasil["kode_kelas"], CLASS_NAMES)
            self.assertGreaterEqual(hasil["tingkat_keyakinan"], 0.0)
            self.assertLessEqual(hasil["tingkat_keyakinan"], 100.0)
            total_prob = sum(hasil["rincian_probabilitas"].values())
            self.assertAlmostEqual(total_prob, 100.0, delta=0.5)

            simpan_metadata_model({"akurasi_uji": 0.0}, meta_file)
            self.assertEqual(muat_metadata_model(meta_file)["akurasi_uji"], 0.0)

    def test_muat_model_tidak_ada(self) -> None:
        """Memastikan muat_model memunculkan FileNotFoundError jika file belum ada."""
        with self.assertRaises(FileNotFoundError):
            muat_model(Path("models/tidak_ada_sama_sekali.keras"))

    def test_periksa_dataset(self) -> None:
        """Memastikan periksa_dataset menghitung file gambar valid per kelas."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            for kelas in CLASS_NAMES:
                (root / kelas).mkdir(parents=True, exist_ok=True)

            Image.new("RGB", (32, 32), color=(0, 128, 0)).save(root / "Healthy" / "daun1.jpg")
            Image.new("RGB", (32, 32), color=(0, 128, 0)).save(root / "Healthy" / "daun2.png")
            (root / "Healthy" / "catatan.txt").write_text("bukan gambar", encoding="utf-8")

            hitungan = periksa_dataset(root)
            self.assertEqual(hitungan["Healthy"], 2)
            self.assertEqual(hitungan["Early Blight"], 0)
            self.assertEqual(hitungan["Late Blight"], 0)
            self.assertEqual(hitungan["Bacterial Spot"], 0)


if __name__ == "__main__":
    unittest.main()
