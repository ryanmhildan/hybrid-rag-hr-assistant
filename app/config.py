"""Semua pengaturan proyek di satu tempat."""
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

FOLDER_DOKUMEN = ROOT / "data" / "dokumen"
FOLDER_DB = ROOT / "data" / "chroma_db"
NAMA_KOLEKSI = "dokumen_hr"

# Model embedding multibahasa (paham bahasa Indonesia), jalan lokal di CPU, ukuran ~220 MB.
MODEL_EMBEDDING = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Berapa potongan dokumen yang diambil untuk setiap pertanyaan.
JUMLAH_POTONGAN = 4

# Jarak cosine maksimum agar potongan dianggap relevan (0 = identik, 2 = berlawanan).
# Kalau potongan terdekat pun lebih jauh dari ini, asisten menjawab "tidak tahu".
BATAS_JARAK = 0.75

# Peran pengguna dan dokumen apa saja yang boleh mereka baca.
HAK_AKSES = {
    "karyawan": ["semua"],
    "hr": ["semua", "hr"],
}
