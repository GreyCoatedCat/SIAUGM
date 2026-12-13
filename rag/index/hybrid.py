"""Penggabungan hasil pencarian vektor + BM25 dengan Reciprocal Rank Fusion."""

from __future__ import annotations

import math
from bisect import bisect_right
from typing import Mapping, Sequence

import numpy as np

from .bm25 import BM25Index
from .vector import VectorIndex


def rrf_fuse(rankings: Sequence[np.ndarray], k: int = 60, limit: int | None = None) -> list[tuple[int, float]]:
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            i = int(idx)
            scores[i] = scores.get(i, 0.0) + 1.0 / (k + rank + 1)
    items = sorted(scores.items(), key=lambda x: -x[1])
    return items[:limit] if limit else items


def fuse_collections(
    q: np.ndarray,
    q_tokens: list[str],
    indexes: Sequence[tuple[VectorIndex, BM25Index]],
    *,
    top_k_vector: int = 50,
    top_k_bm25: int = 50,
    rrf_k: int = 60,
    limit: int = 20,
    reserved: Mapping[int, int] | None = None,
) -> list[tuple[int, int, float, float | None]]:
    """Kandidat rerank dari beberapa koleksi, diperingkat seolah semuanya satu korpus.

    - Skor cosine setara antarkoleksi (model embedding sama), jadi langsung diurutkan global.
    - Skor BM25 dihitung dengan IDF gabungan (jumlah chunk dan df dijumlahkan antarkoleksi).
    - Peringkat vektor dan BM25 global digabung dengan RRF; ambil ``limit`` teratas.

    Dengan begitu koleksi yang tidak relevan tidak mendapat jatah kandidat hanya karena
    ikut dicari. ``reserved`` {indeks koleksi: n} menjamin n kandidat teratas koleksi itu
    (peringkatnya bila dicari sendirian) selalu ikut, tetap di dalam ``limit``. Untuk satu
    koleksi hasilnya sama persis dengan RRF biasa.

    Return: [(indeks koleksi, baris di indeks koleksi, skor RRF, skor cosine | None)], urut skor RRF.
    """
    offsets = [0]
    for _, b in indexes:
        offsets.append(offsets[-1] + b.n_docs)

    idf: dict[str, float] | None = None
    if len(indexes) > 1:
        idf = {}
        for t in set(q_tokens):
            df = sum(b.doc_freq(t) for _, b in indexes)
            if df:
                idf[t] = math.log1p((offsets[-1] - df + 0.5) / (df + 0.5))

    reserved = {s: n for s, n in (reserved or {}).items() if 0 <= s < len(indexes) and n > 0}
    vec: list[tuple[float, int]] = []
    lex: list[tuple[float, int]] = []
    own: dict[int, list[tuple[int, float]]] = {}  # peringkat koleksi ber-jatah bila dicari sendirian
    for s, (vi, bi) in enumerate(indexes):
        v_idx, v_sc = vi.search(q, top_k_vector)
        b_idx, b_sc = bi.search(q_tokens, top_k_bm25, idf=idf)
        base = offsets[s]
        vec.extend(zip(v_sc.tolist(), (base + i for i in v_idx.tolist())))
        lex.extend(zip(b_sc.tolist(), (base + i for i in b_idx.tolist())))
        if s in reserved:
            b_own = b_idx if idf is None else bi.search(q_tokens, top_k_bm25)[0]
            own[s] = rrf_fuse([v_idx, b_own], k=rrf_k, limit=reserved[s])
    vec.sort(key=lambda x: -x[0])  # sort stabil: untuk satu koleksi urutannya tidak berubah
    lex.sort(key=lambda x: -x[0])
    v_score = {g: sc for sc, g in vec}
    fused = rrf_fuse([np.asarray([g for _, g in vec[:top_k_vector]], dtype=np.int64),
                      np.asarray([g for _, g in lex[:top_k_bm25]], dtype=np.int64)], k=rrf_k)
    rrf = dict(fused)

    chosen: list[int] = []
    seen: set[int] = set()

    def take(g: int) -> None:
        if g not in seen and len(chosen) < limit:
            seen.add(g)
            chosen.append(g)

    for s, top in own.items():
        for i, _ in top:
            take(offsets[s] + i)
    for g, _ in fused:
        if len(chosen) >= limit:
            break
        take(g)
    chosen.sort(key=lambda g: -rrf.get(g, 0.0))

    out = []
    for g in chosen:
        s = bisect_right(offsets, g) - 1
        out.append((s, g - offsets[s], rrf.get(g, 0.0), v_score.get(g)))
    return out
