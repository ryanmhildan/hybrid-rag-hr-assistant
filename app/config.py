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

# "hybrid" = pencarian makna (vektor) + kata kunci (BM25); "vektor" = makna saja.
MODE_PENCARIAN = "hybrid"

# Berapa kandidat yang diambil dari tiap metode sebelum peringkatnya digabung.
JUMLAH_KANDIDAT = 10

# Cakupan kata kunci minimum (0-1) agar potongan dianggap relevan walau maknanya jauh.
# Contoh: 0.8 = kata penting pertanyaan (dibobot kelangkaannya) 80% ada di potongan.
BATAS_CAKUPAN = 0.8

# Jarak cosine maksimum agar potongan dianggap relevan (0 = identik, 2 = berlawanan).
# Kalau potongan terdekat pun lebih jauh dari ini, asisten menjawab "tidak tahu".
BATAS_JARAK = 0.75

# Peran pengguna dan dokumen apa saja yang boleh mereka baca.
HAK_AKSES = {
    "karyawan": ["semua"],
    "hr": ["semua", "hr"],
}
