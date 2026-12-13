"""Pencarian vektor exact (brute-force) dengan NumPy.

Untuk ribuan chunk, perkalian matriks-vektor di CPU hanya butuh sekitar 1 ms,
jadi indeks ANN tidak diperlukan.
"""

from __future__ import annotations

import numpy as np

from .topk import topk


class VectorIndex:
    """Skor = E @ q (cosine, karena vektor sudah dinormalisasi L2), lalu top-k."""

    def __init__(self, embeddings: np.ndarray) -> None:
        self.emb = np.ascontiguousarray(embeddings, dtype=np.float32)

    def search(self, q: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        if self.emb.shape[0] == 0:
            return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)
        q = np.ascontiguousarray(q, dtype=np.float32).reshape(-1)
        return topk(self.emb @ q, k)
