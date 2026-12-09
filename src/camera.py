"""
Modul akses kamera dan pemrosesan gambar berbasis OpenCV & Pillow untuk PlantCare Vision.
"""

from datetime import datetime
from pathlib import Path
import platform
from typing import Any
import uuid

import cv2
import numpy as np
from PIL import Image

from src.config import BASE_DIR, UPLOADS_DIR


def buka_kamera(indeks_kamera: int = 0) -> cv2.VideoCapture:
    """
    Membuka perangkat kamera laptop menggunakan OpenCV.
    Di Windows menggunakan backend DirectShow terlebih dahulu agar akses kamera lebih cepat.
    """
    if platform.system() == "Windows":
        cap = cv2.VideoCapture(indeks_kamera, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(indeks_kamera)


def baca_frame_rgb(cap: cv2.VideoCapture) -> np.ndarray | None:
    """Membaca satu frame dari kamera OpenCV lalu mengonversinya dari BGR ke RGB."""
    if cap is None or not cap.isOpened():
        return None
    berhasil, frame_bgr = cap.read()
    if not berhasil or frame_bgr is None:
        return None
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


def konversi_file_ke_rgb(file_obj: Any) -> np.ndarray:
    """
    Membaca file gambar yang diunggah pengguna dan mengonversinya menjadi array RGB (uint8).
    """
    gambar_pil = Image.open(file_obj).convert("RGB")
    return np.array(gambar_pil, dtype=np.uint8)


def tingkatkan_tampilan_frame(image_rgb: np.ndarray, lebar_maks: int = 800) -> np.ndarray:
    """
    Mengubah ukuran gambar secara proporsional menggunakan OpenCV agar pratinjau ringan dan rapi.
    """
    if image_rgb is None or image_rgb.size == 0:
        raise ValueError("Gambar pratinjau kosong.")
    tinggi, lebar = image_rgb.shape[:2]
    if lebar <= lebar_maks:
        return image_rgb
    skala = lebar_maks / float(lebar)
    dimensi_baru = (lebar_maks, max(1, int(tinggi * skala)))
    return cv2.resize(image_rgb, dimensi_baru, interpolation=cv2.INTER_AREA)


def simpan_gambar_deteksi(
    image_rgb: np.ndarray,
    prefix: str = "daun",
    uploads_dir: Path = UPLOADS_DIR,
) -> str:
    """
    Menyimpan gambar hasil pemeriksaan ke folder data/uploads dan mengembalikan path relatifnya.
    """
    target_dir = Path(uploads_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    kode_unik = uuid.uuid4().hex[:6]
    nama_file = f"{prefix}_{timestamp}_{kode_unik}.jpg"
    path_penuh = target_dir / nama_file

    Image.fromarray(image_rgb).convert("RGB").save(path_penuh, format="JPEG", quality=92)
    try:
        return str(path_penuh.relative_to(BASE_DIR)).replace("\\", "/")
    except ValueError:
        return str(path_penuh).replace("\\", "/")
