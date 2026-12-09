"""
Konfigurasi terpusat untuk aplikasi PlantCare Vision.
Berisi path folder, konstanta model AI, serta informasi 4 kategori daun tomat.
"""

from pathlib import Path

# Path utama proyek
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATASET_DIR = DATA_DIR / "dataset"
UPLOADS_DIR = DATA_DIR / "uploads"
ASSETS_IMAGES_DIR = BASE_DIR / "assets" / "images"
DATABASE_DIR = BASE_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "plantcare.db"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "plantcare_mobilenetv2.keras"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"

# Ukuran gambar standar untuk input arsitektur MobileNetV2
IMAGE_SIZE = (224, 224)

# Urutan kelas resmi (digunakan konsisten saat pelatihan dan prediksi)
CLASS_NAMES = [
    "Bacterial Spot",
    "Early Blight",
    "Healthy",
    "Late Blight",
]

# Status kondisi daun
STATUS_SEHAT = "Daun Sehat"
STATUS_SAKIT = "Terindikasi Penyakit"

# Informasi lengkap 4 kategori kondisi daun tomat (dalam Bahasa Indonesia)
DISEASE_INFO = {
    "Healthy": {
        "nama_indonesia": "Daun Sehat",
        "nama_inggris": "Healthy",
        "status": STATUS_SEHAT,
        "penyebab": "Tidak ada infeksi patogen; tanaman tumbuh dalam kondisi nutrisi, air, dan pencahayaan yang baik.",
        "ciri_ciri": [
            "Permukaan daun berwarna hijau segar merata.",
            "Tidak terdapat bercak cokelat, hitam, atau kuning yang menyebar.",
            "Tepi dan struktur daun tampak utuh, tidak keriting atau membusuk.",
        ],
        "penanganan": [
            "Pertahankan jadwal penyiraman secukupnya pada pagi hari di area akar.",
            "Jaga sirkulasi udara antar tanaman agar kelembapan tetap seimbang.",
            "Lakukan pemantauan rutin dan pemupukan sesuai fase pertumbuhan.",
        ],
    },
    "Early Blight": {
        "nama_indonesia": "Penyakit Bercak Daun Awal",
        "nama_inggris": "Early Blight",
        "status": STATUS_SAKIT,
        "penyebab": "Infeksi jamur Alternaria solani yang mudah berkembang pada suhu hangat dan kelembapan tinggi.",
        "ciri_ciri": [
            "Muncul bercak cokelat tua hingga hitam berbentuk bulat pada daun tua terlebih dahulu.",
            "Bercak memiliki pola lingkaran konsentris menyerupai papan sasaran (target ring).",
            "Area di sekitar bercak sering dikelilingi warna kuning (klorosis).",
        ],
        "penanganan": [
            "Pangkas dan musnahkan daun yang terinfeksi agar spora tidak menyebar.",
            "Hindari menyiram daun secara langsung dari atas; siram di pangkal batang.",
            "Gunakan mulsa pada tanah untuk mengurangi percikan spora saat hujan atau penyiraman.",
            "Pertimbangkan fungisida yang direkomendasikan bila serangan meluas.",
        ],
    },
    "Late Blight": {
        "nama_indonesia": "Penyakit Busuk Daun",
        "nama_inggris": "Late Blight",
        "status": STATUS_SAKIT,
        "penyebab": "Infeksi mikroorganisme mirip jamur (oomycete) Phytophthora infestans yang menyebar cepat saat cuaca sejuk dan basah.",
        "ciri_ciri": [
            "Terdapat bercak basah berwarna hijau keabu-abuan hingga cokelat kehitaman dengan batas tidak tegas.",
            "Pada kondisi lembap, sering muncul lapisan putih tipis seperti beludru di bagian bawah daun.",
            "Daun cepat layu, mengering, atau membusuk dalam waktu singkat.",
        ],
        "penanganan": [
            "Segera pisahkan atau buang daun serta bagian tanaman yang terserang berat.",
            "Kurangi kelembapan berlebih dengan mengatur jarak tanam dan drainase lahan.",
            "Hindari penyiraman pada sore atau malam hari agar daun tidak basah berkepanjangan.",
            "Gunakan fungisida khusus oomycete sesuai dosis anjuran pertanian bila diperlukan.",
        ],
    },
    "Bacterial Spot": {
        "nama_indonesia": "Penyakit Bercak Bakteri",
        "nama_inggris": "Bacterial Spot",
        "status": STATUS_SAKIT,
        "penyebab": "Infeksi bakteri Xanthomonas spp. yang dapat menular melalui percikan air, benih, atau peralatan kebun.",
        "ciri_ciri": [
            "Muncul bintik-bintik kecil berwarna cokelat tua hingga hitam tampak basah pada permukaan daun.",
            "Bercak dapat menyatu membentuk area nekrosis (jaringan mati) dan kadang berlubang.",
            "Daun yang terserang parah dapat menguning lalu rontok lebih awal.",
        ],
        "penanganan": [
            "Gunakan benih atau bibit sehat serta sterilkan peralatan pangkas setelah digunakan.",
            "Hindari menyentuh atau memangkas tanaman saat kondisi daun masih basah.",
            "Buang daun yang terinfeksi berat dan jaga kebersihan area sekitar tanaman.",
            "Konsultasikan penggunaan bakterisida berbahan tembaga sesuai aturan pakai jika diperlukan.",
        ],
    },
}


def pastikan_direktori() -> None:
    """Memastikan seluruh folder kerja yang dibutuhkan aplikasi tersedia."""
    for folder in (
        DATA_DIR,
        DATASET_DIR,
        UPLOADS_DIR,
        ASSETS_IMAGES_DIR,
        DATABASE_DIR,
        MODELS_DIR,
    ):
        folder.mkdir(parents=True, exist_ok=True)
