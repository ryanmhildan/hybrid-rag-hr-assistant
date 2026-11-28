"""Tahap 1 RAG: baca dokumen, potong, ubah ke vektor, simpan ke ChromaDB.

Jalankan:  python -m app.ingest
"""
import re
from pathlib import Path

import chromadb
from pypdf import PdfReader

from app.config import FOLDER_DB, FOLDER_DOKUMEN, NAMA_KOLEKSI
from app.embedding import embed


def baca_markdown(path: Path) -> tuple[dict, str]:
    """Pisahkan metadata (bagian --- di atas) dari isi dokumen."""
    teks = path.read_text(encoding="utf-8")
    meta = {"judul": path.stem, "nomor": "-", "akses": "semua"}
    m = re.match(r"^---\n(.*?)\n---\n", teks, re.S)
    if m:
        for baris in m.group(1).splitlines():
            kunci, _, nilai = baris.partition(":")
            meta[kunci.strip()] = nilai.strip()
        teks = teks[m.end():]
    return meta, teks


def potong_per_bagian(teks: str) -> list[tuple[str, str]]:
    """Potong dokumen per judul bagian (## ...). Satu bagian = satu potongan.

    Dokumen peraturan sudah tersusun per pasal, jadi memotong per pasal
    menjaga satu aturan tetap utuh dalam satu potongan.
    """
    hasil = []
    for blok in re.split(r"\n(?=## )", teks):
        blok = blok.strip()
        if not blok.startswith("## "):
            continue  # judul utama dokumen (# ...) dilewati
        judul_bagian = blok.splitlines()[0].lstrip("# ").strip()
        hasil.append((judul_bagian, blok))
    # Dokumen tanpa judul bagian (## ...) dipotong per ukuran, seperti PDF.
    return hasil or potong_ukuran(teks, "Bagian")


def potong_ukuran(isi: str, label: str, ukuran: int = 1000, tumpang: int = 150) -> list[tuple[str, str]]:
    """Potong per ~1000 karakter dengan tumpang tindih 150 agar kalimat di perbatasan tidak hilang."""
    hasil = []
    for mulai in range(0, len(isi), ukuran - tumpang):
        potongan = isi[mulai:mulai + ukuran]
        if potongan.strip():
            hasil.append((f"{label} {len(hasil) + 1}", potongan))
    return hasil


def potong_pdf(path: Path) -> list[tuple[str, str]]:
    """PDF tidak punya struktur ##, jadi tiap halaman dipotong per ukuran."""
    hasil = []
    for no, halaman in enumerate(PdfReader(path).pages, start=1):
        for _, potongan in potong_ukuran((halaman.extract_text() or "").strip(), "x"):
            hasil.append((f"Halaman {no}", potongan))
    return hasil


FORMAT_DIDUKUNG = {".md", ".pdf"}


def potongan_dari_file(path: Path) -> list[dict]:
    if path.suffix == ".md":
        meta, isi = baca_markdown(path)
        bagian = potong_per_bagian(isi)
    elif path.suffix == ".pdf":
        meta = {"judul": path.stem, "nomor": "-", "akses": "semua"}
        bagian = potong_pdf(path)
    else:
        return []
    return [{
        "id": f"{path.stem}#{i}",
        # Judul dokumen ikut di-embed supaya potongan tetap punya konteks.
        "teks": f"{meta['judul']} - {isi_bagian}",
        "meta": {**meta, "bagian": judul_bagian, "file": path.name},
    } for i, (judul_bagian, isi_bagian) in enumerate(bagian)]


def kumpulkan_potongan() -> list[dict]:
    semua = []
    for path in sorted(FOLDER_DOKUMEN.iterdir()):
        semua += potongan_dari_file(path)
    return semua


def tambah_file(koleksi, path: Path) -> int:
    """Masukkan satu dokumen ke database tanpa membangun ulang semuanya.

    Potongan lama dari file yang sama dihapus dulu, jadi mengunggah ulang = memperbarui.
    """
    potongan = potongan_dari_file(path)
    koleksi.delete(where={"file": path.name})
    if potongan:
        koleksi.add(
            ids=[p["id"] for p in potongan],
            documents=[p["teks"] for p in potongan],
            metadatas=[p["meta"] for p in potongan],
            embeddings=embed([p["teks"] for p in potongan]),
        )
    return len(potongan)


def main():
    potongan = kumpulkan_potongan()
    print(f"{len(potongan)} potongan dari folder {FOLDER_DOKUMEN.name}")

    db = chromadb.PersistentClient(path=str(FOLDER_DB))
    if NAMA_KOLEKSI in [k.name for k in db.list_collections()]:
        db.delete_collection(NAMA_KOLEKSI)  # bangun ulang dari nol setiap ingest
    koleksi = db.create_collection(NAMA_KOLEKSI, metadata={"hnsw:space": "cosine"})

    koleksi.add(
        ids=[p["id"] for p in potongan],
        documents=[p["teks"] for p in potongan],
        metadatas=[p["meta"] for p in potongan],
        embeddings=embed([p["teks"] for p in potongan]),
    )
    print(f"Tersimpan di {FOLDER_DB}")


if __name__ == "__main__":
    main()
