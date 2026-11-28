"""Mengubah teks menjadi vektor (deretan angka) yang mewakili maknanya."""
from functools import lru_cache

from fastembed import TextEmbedding

from app.config import MODEL_EMBEDDING


@lru_cache(maxsize=1)
def _model() -> TextEmbedding:
    # Dimuat sekali saja; unduhan pertama butuh waktu.
    return TextEmbedding(MODEL_EMBEDDING)


def embed(teks: list[str]) -> list[list[float]]:
    return [v.tolist() for v in _model().embed(teks)]
