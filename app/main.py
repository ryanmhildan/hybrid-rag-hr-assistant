"""API web: tanya-jawab, daftar model, unggah dokumen, dan halaman chat.

Jalankan:  uvicorn app.main:app --port 8000
"""
import re
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.config import FOLDER_DOKUMEN
from app.ingest import FORMAT_DIDUKUNG, tambah_file
from app.llm import nama_model, penyedia_aktif, penyedia_bawaan, siap
from app.rag import _koleksi, jawab, reset_indeks

app = FastAPI(title="Asisten HR (RAG)")
HALAMAN = Path(__file__).parent / "static" / "index.html"
UKURAN_MAKS = 5 * 1024 * 1024  # 5 MB


class Pertanyaan(BaseModel):
    pertanyaan: str = Field(min_length=3, max_length=500)
    # Di aplikasi sungguhan peran diambil dari login (token), bukan dari input pengguna.
    peran: Literal["karyawan", "hr"] = "karyawan"
    # Kosong = pakai LLM_PROVIDER dari .env
    penyedia: Literal["ollama", "claude", "openai", "gemini"] | None = None


@app.post("/api/tanya")
def tanya(data: Pertanyaan):
    try:
        return asdict(jawab(data.pertanyaan, data.peran, data.penyedia))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/penyedia")
def daftar_penyedia():
    """Untuk menu model di halaman: penyedia mana yang aktif dan siap dipakai."""
    return {
        "bawaan": penyedia_bawaan(),
        "daftar": [{"id": p, "model": nama_model(p), "siap": siap(p)} for p in penyedia_aktif()],
    }


@app.post("/api/dokumen")
async def unggah_dokumen(file: UploadFile = File(...), peran: str = Form("karyawan")):
    """Tambah dokumen ke basis pengetahuan. Hanya Tim HR yang boleh."""
    if peran != "hr":
        raise HTTPException(status_code=403, detail="Hanya Tim HR yang bisa menambah dokumen.")

    nama = Path(file.filename or "").name
    akhiran = Path(nama).suffix.lower()
    if akhiran not in FORMAT_DIDUKUNG:
        raise HTTPException(status_code=400, detail="Format belum didukung. Gunakan .md atau .pdf.")

    isi = await file.read(UKURAN_MAKS + 1)
    if len(isi) > UKURAN_MAKS:
        raise HTTPException(status_code=400, detail="Ukuran file maksimal 5 MB.")

    # Nama file dibersihkan agar tidak bisa menulis ke luar folder dokumen.
    aman = re.sub(r"[^\w.-]", "_", Path(nama).stem)[:80] + akhiran
    tujuan = FOLDER_DOKUMEN / aman
    tujuan.write_bytes(isi)

    try:
        jumlah = tambah_file(_koleksi(), tujuan)
    except Exception:
        tujuan.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="File tidak bisa dibaca.")
    if jumlah == 0:
        tujuan.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Tidak ada teks yang bisa dibaca dari file ini.")
    reset_indeks()  # indeks BM25 dibangun ulang saat pertanyaan berikutnya
    return {"file": aman, "potongan": jumlah}


@app.get("/")
def halaman():
    return FileResponse(HALAMAN)
