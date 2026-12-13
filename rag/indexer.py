"""Pembangunan & pemuatan indeks (embedding + BM25) untuk satu koleksi."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .index.bm25 import BM25Index
from .index.vector import VectorIndex
from .store import KnowledgeBase, now_iso
from .text import tokenize
from .timing import StageTimer

log = logging.getLogger(__name__)
INDEX_FORMAT = 1


@dataclass
class IndexSnapshot:
    """Indeks immutable yang sedang melayani kueri; rebuild menukarnya secara atomik."""

    collection: str
    chunk_ids: np.ndarray
    vectors: VectorIndex
    bm25: BM25Index
    meta: dict[str, Any]
    version: float

    @property
    def size(self) -> int:
        return int(self.chunk_ids.shape[0])


def _meta_path(kb: KnowledgeBase) -> Path:
    return kb.index_dir / "index_meta.json"


def index_version(kb: KnowledgeBase) -> float | None:
    p = _meta_path(kb)
    return p.stat().st_mtime if p.exists() else None


def load_index(kb: KnowledgeBase) -> IndexSnapshot | None:
    meta_p = _meta_path(kb)
    if not meta_p.exists():
        return None
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    emb = np.load(kb.index_dir / "embeddings.npy")
    ids = np.load(kb.index_dir / "chunk_ids.npy")
    bm25 = BM25Index.load(kb.index_dir)
    return IndexSnapshot(kb.name, ids, VectorIndex(emb), bm25, meta, meta_p.stat().st_mtime)


def _atomic_save_npy(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def save_index(
    kb: KnowledgeBase, chunk_ids: np.ndarray, embeddings: np.ndarray, bm25: BM25Index, meta: dict[str, Any]
) -> dict[str, Any]:
    _atomic_save_npy(kb.index_dir / "embeddings.npy", np.ascontiguousarray(embeddings, dtype=np.float32))
    _atomic_save_npy(kb.index_dir / "chunk_ids.npy", np.asarray(chunk_ids, dtype=np.int64))
    bm25.save(kb.index_dir)
    meta = dict(meta)
    meta.update(
        format=INDEX_FORMAT,
        n_chunks=int(len(chunk_ids)),
        max_chunk_id=int(chunk_ids.max()) if len(chunk_ids) else 0,
        dim=int(embeddings.shape[1]) if embeddings.ndim == 2 else 0,
        bm25_vocab=len(bm25.vocab),
        bm25_nnz=bm25.nnz,
        built_at=now_iso(),
    )
    tmp = kb.index_dir / "index_meta.tmp.json"
    tmp.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, _meta_path(kb))
    return meta


def build_bm25(kb: KnowledgeBase, ids: np.ndarray) -> BM25Index:
    """Bangun BM25 dengan urutan baris persis sama dengan `ids`."""

    def token_stream():
        id_list = ids.tolist()
        for i in range(0, len(id_list), 900):
            part = id_list[i : i + 900]
            got: dict[int, str] = {}
            for pids, texts in kb.iter_index_texts(part):
                got.update(zip(pids, texts))
            for c in part:
                yield tokenize(got.get(c, ""))

    return BM25Index.build(token_stream())


def build_index(
    kb: KnowledgeBase,
    embedder,
    *,
    batch_size: int = 32,
    full: bool = False,
    log_fn: Callable[[str], None] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[IndexSnapshot, dict[str, Any]]:
    """Bangun indeks koleksi.

    Inkremental (default): hanya chunk baru yang di-embed, embedding chunk lama dipakai
    ulang. ``full=True`` menghitung ulang seluruh embedding. BM25 selalu dibangun ulang.

    ``progress(selesai, total)`` dipanggil tiap kelompok kecil chunk (16). Embedder memakai satu
    thread inferensi bersama chat, jadi kelompok kecil membuat pertanyaan pengguna tidak
    tertahan lama selama server sibuk meng-embed dokumen baru.
    """
    say = log_fn or log.info
    timer = StageTimer()
    ids = kb.all_chunk_ids()

    old_meta = json.loads(_meta_path(kb).read_text(encoding="utf-8")) if _meta_path(kb).exists() else {}
    reuse = (
        not full
        and old_meta.get("embed_model") == embedder.name
        and int(old_meta.get("dim", -1)) == embedder.dim
        and (kb.index_dir / "embeddings.npy").exists()
    )
    emb = np.zeros((len(ids), embedder.dim), dtype=np.float32)
    have = np.zeros(len(ids), dtype=bool)
    if reuse:
        old_ids = np.load(kb.index_dir / "chunk_ids.npy")
        old_emb = np.load(kb.index_dir / "embeddings.npy")
        pos = {int(c): i for i, c in enumerate(old_ids)}
        for i, c in enumerate(ids):
            j = pos.get(int(c))
            if j is not None:
                emb[i] = old_emb[j]
                have[i] = True
        del old_emb
    missing = ids[~have]
    row_of = {int(c): i for i, c in enumerate(ids)}

    say(f"[{kb.name}] {len(ids)} chunk, perlu di-embed: {len(missing)} (model={embedder.name})")
    with timer.stage("embed"):
        done, t_last = 0, time.perf_counter()
        if progress:
            progress(0, len(missing))
        step = 16 if progress else 2048
        for chunk_ids_part, texts in kb.iter_index_texts(missing.tolist() if reuse else None, batch=step):
            vecs = embedder.encode(texts, batch_size=min(batch_size, step), is_query=False)
            for c, v in zip(chunk_ids_part, vecs):
                r = row_of.get(c)
                if r is not None:
                    emb[r] = v
            done += len(texts)
            if progress:
                progress(done, len(missing))
            if time.perf_counter() - t_last > 5:
                say(f"  embed {done}/{len(missing)}")
                t_last = time.perf_counter()

    with timer.stage("bm25"):
        bm25 = build_bm25(kb, ids)

    meta = {
        "collection": kb.name,
        "embed_model": embedder.name,
        "embed_device": embedder.device,
        "full_rebuild": bool(full or not reuse),
        "n_embedded": int(len(missing)),
    }
    with timer.stage("save"):
        meta = save_index(kb, ids, emb, bm25, meta)
    say(f"[{kb.name}] indeks selesai: " + ", ".join(f"{k}={v:.0f}ms" for k, v in timer.as_dict().items()))
    snap = IndexSnapshot(kb.name, ids, VectorIndex(emb), bm25, meta, _meta_path(kb).stat().st_mtime)
    return snap, meta
