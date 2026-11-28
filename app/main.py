"""API web: endpoint /api/tanya + halaman chat.

Jalankan:  uvicorn app.main:app --port 8000
"""
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.llm import nama_model, penyedia_aktif, penyedia_bawaan, siap
from app.rag import jawab

app = FastAPI(title="Asisten HR (RAG)")
HALAMAN = Path(__file__).parent / "static" / "index.html"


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
    """Untuk dropdown di halaman: penyedia mana yang siap dipakai."""
    return {
        "bawaan": penyedia_bawaan(),
        "daftar": [{"id": p, "model": nama_model(p), "siap": siap(p)} for p in penyedia_aktif()],
    }


@app.get("/")
def halaman():
    return FileResponse(HALAMAN)
