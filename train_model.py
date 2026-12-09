"""
Skrip pelatihan dan evaluasi model CNN MobileNetV2 untuk PlantCare Vision.
Jalankan skrip ini setelah dataset gambar daun tomat dimasukkan ke folder data/dataset/.
"""

import argparse
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf

from src.config import (
    CLASS_NAMES,
    DATASET_DIR,
    IMAGE_SIZE,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    MODELS_DIR,
)
from src.model import (
    bangun_model_mobilenetv2,
    simpan_metadata_model,
)

EKSTENSI_GAMBAR = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def periksa_dataset(
    dataset_dir: Path = DATASET_DIR,
    class_names: list[str] = CLASS_NAMES,
) -> dict[str, int]:
    """Menghitung jumlah gambar valid pada setiap folder kelas dataset."""
    jumlah_per_kelas: dict[str, int] = {}
    for kelas in class_names:
        folder_kelas = Path(dataset_dir) / kelas
        if not folder_kelas.exists():
            jumlah_per_kelas[kelas] = 0
            continue
        jumlah = sum(
            1
            for file in folder_kelas.iterdir()
            if file.is_file() and file.suffix.lower() in EKSTENSI_GAMBAR
        )
        jumlah_per_kelas[kelas] = jumlah
    return jumlah_per_kelas


def muat_dataset(
    dataset_dir: Path,
    batch_size: int,
    seed: int = 42,
) -> tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """Memuat dataset dari folder lalu membaginya menjadi data latih, validasi, dan uji."""
    train_ds = tf.keras.utils.image_dataset_from_directory(
        str(dataset_dir),
        class_names=CLASS_NAMES,
        label_mode="categorical",
        validation_split=0.2,
        subset="training",
        seed=seed,
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
    )

    val_full_ds = tf.keras.utils.image_dataset_from_directory(
        str(dataset_dir),
        class_names=CLASS_NAMES,
        label_mode="categorical",
        validation_split=0.2,
        subset="validation",
        seed=seed,
        image_size=IMAGE_SIZE,
        batch_size=batch_size,
    )

    jumlah_batch_val = tf.data.experimental.cardinality(val_full_ds).numpy()
    if jumlah_batch_val >= 2:
        setengah = jumlah_batch_val // 2
        val_ds = val_full_ds.take(setengah)
        test_ds = val_full_ds.skip(setengah)
    else:
        val_ds = val_full_ds
        test_ds = val_full_ds

    augmentasi = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.1),
            tf.keras.layers.RandomZoom(0.1),
        ],
        name="augmentasi_daun",
    )

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.map(
        lambda x, y: (augmentasi(x, training=True), y),
        num_parallel_calls=autotune,
    ).prefetch(autotune)
    val_ds = val_ds.prefetch(autotune)
    test_ds = test_ds.prefetch(autotune)
    return train_ds, val_ds, test_ds


def simpan_grafik_pelatihan(history: tf.keras.callbacks.History, output_path: Path) -> None:
    """Menyimpan grafik akurasi dan loss selama pelatihan."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(history.history.get("accuracy", []), label="Akurasi Latih", color="#2D6A4F")
    axes[0].plot(history.history.get("val_accuracy", []), label="Akurasi Validasi", color="#1B4332", linestyle="--")
    axes[0].set_title("Akurasi Pelatihan Model")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Akurasi")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(history.history.get("loss", []), label="Loss Latih", color="#2D6A4F")
    axes[1].plot(history.history.get("val_loss", []), label="Loss Validasi", color="#D9534F", linestyle="--")
    axes[1].set_title("Loss Pelatihan Model")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def simpan_confusion_matrix(cm: np.ndarray, output_path: Path) -> None:
    """Menyimpan visualisasi confusion matrix hasil pengujian model."""
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Greens)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(CLASS_NAMES)),
        yticks=np.arange(len(CLASS_NAMES)),
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES,
        title="Confusion Matrix Pengujian Model",
        ylabel="Label Sebenarnya",
        xlabel="Label Prediksi",
    )
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")

    ambang = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > ambang else "black",
            )

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def jalankan_pelatihan(
    dataset_dir: Path = DATASET_DIR,
    epochs: int = 15,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    weights: str | None = "imagenet",
    models_dir: Path = MODELS_DIR,
    model_path: Path = MODEL_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
) -> dict[str, object] | None:
    """Menjalankan alur lengkap pemeriksaan dataset, pelatihan, dan evaluasi model."""
    jumlah_kelas = periksa_dataset(dataset_dir)
    total_gambar = sum(jumlah_kelas.values())
    kelas_kosong = [kelas for kelas, jumlah in jumlah_kelas.items() if jumlah == 0]

    print("=== Pemeriksaan Dataset PlantCare Vision ===")
    for kelas, jumlah in jumlah_kelas.items():
        print(f" - {kelas}: {jumlah} gambar")

    if kelas_kosong or total_gambar < 20:
        print("\n[PERHATIAN] Dataset belum siap untuk pelatihan!")
        print(f"Silakan isi gambar daun tomat ke dalam folder: {dataset_dir}")
        print("Pastikan keempat folder berikut masing-masing berisi minimal beberapa puluh gambar:")
        for kelas in CLASS_NAMES:
            print(f"   * {Path(dataset_dir) / kelas}")
        return None

    models_dir = Path(models_dir)
    model_path = Path(model_path)
    metadata_path = Path(metadata_path)
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, test_ds = muat_dataset(dataset_dir, batch_size=batch_size)

    model = bangun_model_mobilenetv2(
        num_classes=len(CLASS_NAMES),
        learning_rate=learning_rate,
        weights=weights,
    )

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=2,
            verbose=1,
        ),
    ]

    print("\nMemulai pelatihan model CNN MobileNetV2...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
    )

    # Muat kembali checkpoint terbaik untuk evaluasi objektif pada data uji
    model_terbaik = tf.keras.models.load_model(str(model_path))
    test_loss, test_acc = model_terbaik.evaluate(test_ds, verbose=0)

    y_true = []
    y_pred = []
    for batch_gambar, batch_label in test_ds:
        pred = model_terbaik.predict(batch_gambar, verbose=0)
        y_true.extend(np.argmax(batch_label.numpy(), axis=1))
        y_pred.extend(np.argmax(pred, axis=1))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
    laporan = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        zero_division=0,
    )

    simpan_grafik_pelatihan(history, models_dir / "training_history.png")
    simpan_confusion_matrix(cm, models_dir / "confusion_matrix.png")

    metadata = {
        "arsitektur": "CNN Transfer Learning MobileNetV2",
        "ukuran_input": list(IMAGE_SIZE),
        "kelas": CLASS_NAMES,
        "jumlah_dataset_per_kelas": jumlah_kelas,
        "total_gambar_dataset": total_gambar,
        "epoch_diminta": epochs,
        "epoch_selesai": len(history.history.get("loss", [])),
        "akurasi_uji": round(float(test_acc * 100.0), 2),
        "loss_uji": round(float(test_loss), 4),
        "waktu_pelatihan": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    simpan_metadata_model(metadata, metadata_path)

    print("\n=== Hasil Evaluasi Nyata pada Data Uji ===")
    print(f"Akurasi Uji : {metadata['akurasi_uji']}%")
    print(f"Loss Uji    : {metadata['loss_uji']}")
    print("\nLaporan Klasifikasi:")
    print(laporan)
    print(f"Model disimpan ke: {model_path}")
    return metadata


def parse_args() -> argparse.Namespace:
    """Membaca argumen baris perintah untuk skrip pelatihan."""
    parser = argparse.ArgumentParser(description="Pelatihan Model CNN MobileNetV2 PlantCare Vision")
    parser.add_argument("--dataset-dir", type=Path, default=DATASET_DIR, help="Lokasi folder dataset")
    parser.add_argument("--epochs", type=int, default=15, help="Jumlah epoch pelatihan")
    parser.add_argument("--batch-size", type=int, default=32, help="Ukuran batch")
    parser.add_argument("--learning-rate", type=float, default=1e-4, help="Learning rate Adam")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    jalankan_pelatihan(
        dataset_dir=args.dataset_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
    )
