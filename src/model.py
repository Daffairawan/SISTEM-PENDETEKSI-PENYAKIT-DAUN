"""
Modul kecerdasan buatan (CNN Transfer Learning MobileNetV2) untuk PlantCare Vision.
Menangani pembangunan arsitektur model, praproses gambar, pemuatan model, dan prediksi.
"""

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import tensorflow as tf

from src.config import (
    CLASS_NAMES,
    DISEASE_INFO,
    IMAGE_SIZE,
    MODEL_METADATA_PATH,
    MODEL_PATH,
)


def bangun_model_mobilenetv2(
    num_classes: int = len(CLASS_NAMES),
    learning_rate: float = 1e-4,
    weights: str | None = "imagenet",
    fine_tune_at: int | None = None,
) -> tf.keras.Model:
    """
    Membangun model klasifikasi citra daun menggunakan Transfer Learning MobileNetV2.

    Lapisan Rescaling di dalam model mengonversi nilai piksel [0, 255] menjadi [-1, 1]
    sesuai standar MobileNetV2.
    """
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
        include_top=False,
        weights=weights,
    )

    if fine_tune_at is None:
        base_model.trainable = False
    else:
        base_model.trainable = True
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False

    inputs = tf.keras.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3), name="input_gambar")
    x = tf.keras.layers.Rescaling(scale=1.0 / 127.5, offset=-1.0, name="normalisasi_mobilenetv2")(inputs)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = tf.keras.layers.Dropout(0.3, name="dropout")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax", name="output_kelas")(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="PlantCare_MobileNetV2")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def siapkan_gambar_untuk_prediksi(image_rgb: np.ndarray) -> np.ndarray:
    """
    Mengubah gambar RGB (NumPy array) ke ukuran dan tipe input MobileNetV2: (1, 224, 224, 3).
    """
    if image_rgb is None or image_rgb.size == 0:
        raise ValueError("Gambar input kosong atau tidak valid.")

    if image_rgb.ndim == 2:
        image_rgb = cv2.cvtColor(image_rgb, cv2.COLOR_GRAY2RGB)
    elif image_rgb.shape[2] == 4:
        image_rgb = cv2.cvtColor(image_rgb, cv2.COLOR_RGBA2RGB)

    resized = cv2.resize(image_rgb, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
    batch = np.expand_dims(resized.astype(np.float32), axis=0)
    return batch


def muat_model(model_path: Path = MODEL_PATH) -> tf.keras.Model:
    """Memuat model MobileNetV2 terlatih dari file .keras untuk keperluan prediksi."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"File model belum tersedia di '{path}'. "
            "Jalankan pelatihan model (train_model.py) terlebih dahulu."
        )
    return tf.keras.models.load_model(str(path), compile=False)


def prediksi_daun(
    model: tf.keras.Model,
    image_rgb: np.ndarray,
    class_names: list[str] = CLASS_NAMES,
) -> dict[str, Any]:
    """
    Melakukan klasifikasi penyakit daun dari gambar RGB dan mengembalikan hasil terstruktur.
    """
    batch = siapkan_gambar_untuk_prediksi(image_rgb)
    probabilitas = model.predict(batch, verbose=0)[0]

    indeks_tertinggi = int(np.argmax(probabilitas))
    kode_kelas = class_names[indeks_tertinggi]
    info = DISEASE_INFO[kode_kelas]
    tingkat_keyakinan = float(probabilitas[indeks_tertinggi] * 100.0)

    rincian_probabilitas = {
        DISEASE_INFO[nama]["nama_indonesia"]: round(float(probabilitas[i] * 100.0), 2)
        for i, nama in enumerate(class_names)
    }

    return {
        "kode_kelas": kode_kelas,
        "nama_penyakit": info["nama_indonesia"],
        "nama_inggris": info["nama_inggris"],
        "status_daun": info["status"],
        "tingkat_keyakinan": round(tingkat_keyakinan, 2),
        "rincian_probabilitas": rincian_probabilitas,
    }


def simpan_metadata_model(metadata: dict[str, Any], path: Path = MODEL_METADATA_PATH) -> None:
    """Menyimpan metadata dan hasil evaluasi nyata model ke file JSON."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2, ensure_ascii=False)


def muat_metadata_model(path: Path = MODEL_METADATA_PATH) -> dict[str, Any] | None:
    """Membaca metadata model jika tersedia; mengembalikan None jika model belum dilatih."""
    file_path = Path(path)
    if not file_path.exists():
        return None
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)
