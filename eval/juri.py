"""LLM-as-a-judge: satu LLM menilai apakah jawaban LLM lain benar menurut dokumen.

Kenapa perlu? Cek kata kunci terlalu longgar. Contoh nyata dari proyek ini:
  "Biaya internet tidak diganti. Maksimal Rp 150.000 per bulan."
Kata kunci "150.000" muncul, padahal kalimat pertamanya salah. Juri bisa menangkap ini.

Juri diberi teks pasal rujukan (kunci jawaban), bukan hanya kata kunci, supaya
penilaiannya berdasarkan dokumen dan bukan pengetahuan umum si juri.
"""
import os
import re
from dataclasses import dataclass

from app.llm import nama_model, siap, tanya_llm

PROMPT_JURI = """Anda adalah penilai jawaban chatbot HR yang teliti dan tegas.
Anda menerima: pertanyaan karyawan, teks dokumen rujukan (kunci jawaban), fakta kunci, dan jawaban chatbot.

Nilai BENAR hanya jika SEMUA syarat ini terpenuhi:
1. Jawaban menjawab pertanyaan yang diajukan.
2. Semua isi jawaban sesuai dengan dokumen rujukan. Tidak ada angka, syarat, atau aturan yang salah.
3. Jawaban tidak bertentangan dengan dirinya sendiri (misalnya "tidak diganti" lalu "diganti maksimal Rp X").
Jika salah satu syarat gagal, nilai SALAH. Detail tambahan yang benar menurut dokumen tidak membuat jawaban salah.

Balas tepat dalam dua baris, tanpa teks lain:
NILAI: BENAR atau SALAH
ALASAN: satu kalimat singkat"""


@dataclass
class Putusan:
    benar: bool
    alasan: str


def penyedia_juri() -> str:
    return os.getenv("JURI_PROVIDER", "gemini").lower()


def juri_siap() -> bool:
    return siap(penyedia_juri())


def nama_juri() -> str:
    return f"{penyedia_juri()} ({nama_model(penyedia_juri())})"


def nilai(pertanyaan: str, rujukan: str, fakta_kunci: str, jawaban: str) -> Putusan:
    pesan = (
        f"PERTANYAAN:\n{pertanyaan}\n\n"
        f"DOKUMEN RUJUKAN:\n{rujukan}\n\n"
        f"FAKTA KUNCI: {fakta_kunci}\n\n"
        f"JAWABAN CHATBOT:\n{jawaban}"
    )
    keluaran = tanya_llm(penyedia_juri(), PROMPT_JURI, pesan)
    cocok = re.search(r"NILAI:\s*\**\s*(BENAR|SALAH)", keluaran, re.I)
    alasan = re.search(r"ALASAN:\s*(.+)", keluaran, re.I)
    if not cocok:
        # Juri tidak mengikuti format: anggap SALAH agar eval tidak terlalu optimis.
        return Putusan(False, f"format juri tidak terbaca: {keluaran[:80]}")
    return Putusan(cocok.group(1).upper() == "BENAR", alasan.group(1).strip() if alasan else "")
