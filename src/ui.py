"""
Modul komponen antarmuka (UI) bertema Modern Agriculture Technology dan generator
ilustrasi referensi gejala penyakit daun tomat untuk PlantCare Vision.
"""

import html
from pathlib import Path

from PIL import Image, ImageDraw
import streamlit as st

from src.config import ASSETS_IMAGES_DIR, DISEASE_INFO

NAMA_FILE_KELAS = {
    "Healthy": "healthy",
    "Early Blight": "early_blight",
    "Late Blight": "late_blight",
    "Bacterial Spot": "bacterial_spot",
}


def terapkan_gaya_modern() -> None:
    """Menerapkan CSS bertema Modern Agriculture Technology (hijau tua, hijau daun, putih)."""
    st.markdown(
        """
        <style>
            .stApp {
                background-color: #FFFFFF;
                color: #1B4332;
            }
            section[data-testid="stSidebar"] {
                background: linear-gradient(180deg, #1B4332 0%, #24523E 100%);
                color: #FFFFFF;
            }
            section[data-testid="stSidebar"] * {
                color: #FFFFFF !important;
            }
            section[data-testid="stSidebar"] div[role="radiogroup"] label {
                background-color: rgba(255, 255, 255, 0.08);
                border-radius: 0.5rem;
                padding: 0.45rem 0.75rem;
                margin-bottom: 0.35rem;
                transition: background-color 0.2s ease;
            }
            section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
                background-color: rgba(255, 255, 255, 0.18);
            }
            .header-halaman {
                background: linear-gradient(135deg, #1B4332 0%, #2D6A4F 100%);
                color: #FFFFFF;
                padding: 1.4rem 1.75rem;
                border-radius: 0.85rem;
                margin-bottom: 1.5rem;
                box-shadow: 0 4px 12px rgba(27, 67, 50, 0.12);
            }
            .header-halaman h1 {
                color: #FFFFFF !important;
                font-size: 1.75rem;
                margin: 0 0 0.3rem 0;
            }
            .header-halaman p {
                color: #E8F5E9 !important;
                margin: 0;
                font-size: 0.98rem;
            }
            .kartu-metrik {
                background-color: #F4F9F4;
                border: 1px solid #D8EBD8;
                border-top: 4px solid #2D6A4F;
                border-radius: 0.75rem;
                padding: 1.1rem 1.2rem;
                box-shadow: 0 2px 6px rgba(27, 67, 50, 0.06);
                margin-bottom: 0.75rem;
            }
            .kartu-metrik .metrik-label {
                color: #2D6A4F;
                font-size: 0.88rem;
                font-weight: 600;
                margin-bottom: 0.35rem;
            }
            .kartu-metrik .metrik-nilai {
                color: #1B4332;
                font-size: 1.85rem;
                font-weight: 700;
                line-height: 1.1;
            }
            .kartu-konten {
                background-color: #F9FCF9;
                border: 1px solid #DCECDC;
                border-left: 5px solid #2D6A4F;
                border-radius: 0.65rem;
                padding: 1rem 1.2rem;
                margin-bottom: 1rem;
            }
            .badge-sehat {
                display: inline-block;
                background-color: #D8F3DC;
                color: #1B4332;
                border: 1px solid #52B788;
                padding: 0.2rem 0.65rem;
                border-radius: 999px;
                font-size: 0.82rem;
                font-weight: 700;
            }
            .badge-sakit {
                display: inline-block;
                background-color: #FDECEA;
                color: #842029;
                border: 1px solid #F5C2C7;
                padding: 0.2rem 0.65rem;
                border-radius: 999px;
                font-size: 0.82rem;
                font-weight: 700;
            }
            .stButton > button {
                background-color: #2D6A4F;
                color: #FFFFFF;
                border: none;
                border-radius: 0.5rem;
                font-weight: 600;
            }
            .stButton > button:hover {
                background-color: #1B4332;
                color: #FFFFFF;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header(judul: str, subjudul: str) -> None:
    """Menampilkan banner judul seragam di bagian atas setiap halaman."""
    st.markdown(
        f"""
        <div class="header-halaman">
            <h1>{html.escape(judul)}</h1>
            <p>{html.escape(subjudul)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kartu_metrik(ikon: str, label: str, nilai: str | int, warna_garis: str = "#2D6A4F") -> None:
    """Menampilkan kartu ringkasan angka statistik untuk Dashboard."""
    st.markdown(
        f"""
        <div class="kartu-metrik" style="border-top-color: {warna_garis};">
            <div class="metrik-label">{html.escape(ikon)} {html.escape(label)}</div>
            <div class="metrik-nilai">{html.escape(str(nilai))}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _gambar_ilustrasi_daun(kode_kelas: str, output_path: Path) -> None:
    """Membuat ilustrasi skematis gejala daun tomat untuk referensi visual jika foto asli belum tersedia."""
    lebar, tinggi = 480, 320
    img = Image.new("RGB", (lebar, tinggi), (244, 249, 244))
    draw = ImageDraw.Draw(img)

    # Bingkai kartu halus
    draw.rectangle([8, 8, lebar - 9, tinggi - 9], outline=(183, 228, 199), width=3)

    # Bentuk daun tomat skematis
    tengah_x, tengah_y = lebar // 2, tinggi // 2 + 5
    draw.line([(tengah_x, tengah_y + 95), (tengah_x, tengah_y - 75)], fill=(27, 67, 50), width=6)

    warna_daun = (64, 145, 108)
    if kode_kelas == "Late Blight":
        warna_daun = (82, 121, 95)

    helai = [
        (tengah_x - 135, tengah_y - 10, tengah_x + 135, tengah_y + 75),
        (tengah_x - 105, tengah_y - 65, tengah_x + 105, tengah_y + 20),
        (tengah_x - 55, tengah_y - 105, tengah_x + 55, tengah_y - 30),
    ]
    for kotak in helai:
        draw.ellipse(kotak, fill=warna_daun, outline=(27, 67, 50), width=3)

    # Tulang daun
    draw.line([(tengah_x, tengah_y + 70), (tengah_x, tengah_y - 95)], fill=(216, 243, 220), width=3)
    draw.line([(tengah_x, tengah_y + 25), (tengah_x - 95, tengah_y + 5)], fill=(216, 243, 220), width=2)
    draw.line([(tengah_x, tengah_y + 25), (tengah_x + 95, tengah_y + 5)], fill=(216, 243, 220), width=2)
    draw.line([(tengah_x, tengah_y - 25), (tengah_x - 65, tengah_y - 45)], fill=(216, 243, 220), width=2)
    draw.line([(tengah_x, tengah_y - 25), (tengah_x + 65, tengah_y - 45)], fill=(216, 243, 220), width=2)

    # Gejala spesifik tiap kondisi
    if kode_kelas == "Early Blight":
        # Bercak konsentris dengan halo kuning
        titik = [(tengah_x - 60, tengah_y + 20), (tengah_x + 50, tengah_y - 15), (tengah_x - 20, tengah_y - 55)]
        for cx, cy in titik:
            draw.ellipse([cx - 22, cy - 18, cx + 22, cy + 18], fill=(233, 196, 106))
            draw.ellipse([cx - 15, cy - 12, cx + 15, cy + 12], fill=(120, 66, 18))
            draw.ellipse([cx - 7, cy - 5, cx + 7, cy + 5], outline=(70, 35, 10), width=2)
    elif kode_kelas == "Late Blight":
        # Bercak lebar gelap tidak beraturan tampak basah
        area = [
            (tengah_x - 105, tengah_y + 10, tengah_x - 20, tengah_y + 62),
            (tengah_x + 15, tengah_y - 45, tengah_x + 92, tengah_y + 12),
        ]
        for x1, y1, x2, y2 in area:
            draw.ellipse([x1, y1, x2, y2], fill=(74, 78, 65), outline=(45, 48, 38), width=2)
    elif kode_kelas == "Bacterial Spot":
        # Bintik-bintik kecil gelap menyebar
        bintik = [
            (tengah_x - 75, tengah_y + 15),
            (tengah_x - 50, tengah_y + 35),
            (tengah_x - 30, tengah_y - 25),
            (tengah_x + 35, tengah_y - 30),
            (tengah_x + 65, tengah_y + 18),
            (tengah_x + 25, tengah_y + 40),
            (tengah_x - 10, tengah_y - 68),
            (tengah_x + 15, tengah_y - 58),
        ]
        for bx, by in bintik:
            draw.ellipse([bx - 7, by - 7, bx + 7, by + 7], fill=(244, 211, 94))
            draw.ellipse([bx - 4, by - 4, bx + 4, by + 4], fill=(45, 30, 20))

    label = DISEASE_INFO[kode_kelas]["nama_indonesia"]
    draw.rectangle([10, tinggi - 38, lebar - 10, tinggi - 10], fill=(27, 67, 50))
    draw.text((22, tinggi - 30), f"Ilustrasi Gejala: {label}", fill=(255, 255, 255))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(output_path, format="PNG")


def ambil_path_gambar_penyakit(kode_kelas: str, assets_dir: Path = ASSETS_IMAGES_DIR) -> Path:
    """
    Mengembalikan path gambar referensi untuk kelas penyakit tertentu.
    Jika foto asli (.jpg/.jpeg/.png/.webp) belum tersedia, membuat ilustrasi skematis otomatis.
    """
    slug = NAMA_FILE_KELAS[kode_kelas]
    for ekstensi in (".jpg", ".jpeg", ".png", ".webp"):
        kandidat = Path(assets_dir) / f"{slug}{ekstensi}"
        if kandidat.exists():
            return kandidat

    path_ilustrasi = Path(assets_dir) / f"{slug}.png"
    _gambar_ilustrasi_daun(kode_kelas, path_ilustrasi)
    return path_ilustrasi
