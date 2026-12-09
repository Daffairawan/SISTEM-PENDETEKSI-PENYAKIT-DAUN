"""
Modul pengelolaan database SQLite untuk aplikasi PlantCare Vision.
Menangani pembuatan tabel serta penyimpanan dan pembacaan riwayat deteksi penyakit daun.
"""

from contextlib import closing
from datetime import datetime
from pathlib import Path
import sqlite3
from typing import Any

from src.config import (
    DATABASE_PATH,
    DISEASE_INFO,
    STATUS_SAKIT,
    STATUS_SEHAT,
)


def _koneksi(db_path: Path = DATABASE_PATH) -> sqlite3.Connection:
    """Membuka koneksi SQLite dengan row_factory dict-like."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = DATABASE_PATH) -> None:
    """Membuat tabel riwayat_deteksi jika belum tersedia di database."""
    query = """
    CREATE TABLE IF NOT EXISTS riwayat_deteksi (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        tanggal_waktu TEXT NOT NULL,
        kode_kelas TEXT NOT NULL,
        nama_penyakit TEXT NOT NULL,
        status_daun TEXT NOT NULL,
        tingkat_keyakinan REAL NOT NULL,
        metode_input TEXT NOT NULL,
        path_gambar TEXT NOT NULL
    );
    """
    with closing(_koneksi(db_path)) as conn:
        with conn:
            conn.execute(query)


def simpan_riwayat(
    kode_kelas: str,
    tingkat_keyakinan: float,
    metode_input: str,
    path_gambar: str,
    tanggal_waktu: str | None = None,
    db_path: Path = DATABASE_PATH,
) -> int:
    """
    Menyimpan satu hasil pemeriksaan daun ke tabel riwayat_deteksi.

    Mengembalikan ID baris yang baru disimpan.
    """
    if kode_kelas not in DISEASE_INFO:
        raise ValueError(f"Kategori daun tidak dikenali: {kode_kelas}")

    keyakinan = float(tingkat_keyakinan)
    if keyakinan < 0.0 or keyakinan > 100.0:
        raise ValueError("Tingkat keyakinan harus berada pada rentang 0 sampai 100 persen.")

    info = DISEASE_INFO[kode_kelas]
    waktu = tanggal_waktu or datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    query = """
    INSERT INTO riwayat_deteksi (
        tanggal_waktu,
        kode_kelas,
        nama_penyakit,
        status_daun,
        tingkat_keyakinan,
        metode_input,
        path_gambar
    )
    VALUES (?, ?, ?, ?, ?, ?, ?);
    """
    with closing(_koneksi(db_path)) as conn:
        with conn:
            cursor = conn.execute(
                query,
                (
                    waktu,
                    kode_kelas,
                    info["nama_indonesia"],
                    info["status"],
                    round(keyakinan, 2),
                    metode_input,
                    str(path_gambar),
                ),
            )
            return int(cursor.lastrowid)


def ambil_semua_riwayat(
    limit: int | None = None,
    filter_kelas: str | None = None,
    db_path: Path = DATABASE_PATH,
) -> list[dict[str, Any]]:
    """Mengambil daftar riwayat pemeriksaan dari yang terbaru ke terlama."""
    init_db(db_path)

    clauses = []
    params: list[Any] = []
    if filter_kelas and filter_kelas != "Semua":
        clauses.append("kode_kelas = ?")
        params.append(filter_kelas)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    limit_sql = "LIMIT ?" if limit is not None else ""
    if limit is not None:
        params.append(int(limit))

    query = f"""
    SELECT
        id,
        tanggal_waktu,
        kode_kelas,
        nama_penyakit,
        status_daun,
        tingkat_keyakinan,
        metode_input,
        path_gambar
    FROM riwayat_deteksi
    {where_sql}
    ORDER BY id DESC
    {limit_sql};
    """

    with closing(_koneksi(db_path)) as conn:
        rows = conn.execute(query, params).fetchall()
    return [dict(row) for row in rows]


def ambil_statistik(db_path: Path = DATABASE_PATH) -> dict[str, Any]:
    """Menghitung ringkasan statistik pemeriksaan untuk halaman Dashboard."""
    init_db(db_path)

    with closing(_koneksi(db_path)) as conn:
        ringkasan = conn.execute(
            """
            SELECT
                COUNT(*) AS total_pemeriksaan,
                COALESCE(SUM(CASE WHEN status_daun = ? THEN 1 ELSE 0 END), 0) AS jumlah_sehat,
                COALESCE(SUM(CASE WHEN status_daun = ? THEN 1 ELSE 0 END), 0) AS jumlah_penyakit
            FROM riwayat_deteksi;
            """,
            (STATUS_SEHAT, STATUS_SAKIT),
        ).fetchone()

        distribusi_rows = conn.execute(
            """
            SELECT nama_penyakit, COUNT(*) AS jumlah
            FROM riwayat_deteksi
            GROUP BY nama_penyakit
            ORDER BY jumlah DESC;
            """
        ).fetchall()

    return {
        "total_pemeriksaan": int(ringkasan["total_pemeriksaan"]),
        "jumlah_sehat": int(ringkasan["jumlah_sehat"]),
        "jumlah_penyakit": int(ringkasan["jumlah_penyakit"]),
        "distribusi_penyakit": {row["nama_penyakit"]: int(row["jumlah"]) for row in distribusi_rows},
    }


def hapus_riwayat(record_id: int, db_path: Path = DATABASE_PATH) -> bool:
    """Menghapus satu data riwayat berdasarkan ID. Mengembalikan True jika ada baris yang terhapus."""
    init_db(db_path)
    with closing(_koneksi(db_path)) as conn:
        with conn:
            cursor = conn.execute("DELETE FROM riwayat_deteksi WHERE id = ?;", (int(record_id),))
            return cursor.rowcount > 0
