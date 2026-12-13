"""Penggabungan kandidat lintas koleksi (tanpa model; vektor dan teks buatan)."""

import numpy as np
import pytest

from rag.index.bm25 import BM25Index
from rag.index.hybrid import fuse_collections, rrf_fuse
from rag.index.vector import VectorIndex

DIM = 16
VOCAB = [f"kata{i}" for i in range(40)]


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _collection(rng, n, center=None, spread=1.0, words=VOCAB, length=12):
    """n chunk; vektor di sekitar ``center`` (bila ada) dan teks acak sepanjang ``length`` token."""
    base = rng.normal(size=(n, DIM))
    if center is not None:
        base = center + spread * base
    docs = [list(rng.choice(words, size=length)) for _ in range(n)]
    return VectorIndex(_unit(base)), BM25Index.build(docs), docs


def test_single_collection_matches_plain_rrf():
    rng = np.random.default_rng(0)
    vi, bi, _ = _collection(rng, 200)
    q = _unit(rng.normal(size=DIM))
    toks = ["kata1", "kata7", "kata7", "kata30"]
    v_idx, v_sc = vi.search(q, 50)
    b_idx, _ = bi.search(toks, 50)
    plain = rrf_fuse([v_idx, b_idx], k=60, limit=20)
    got = fuse_collections(q, toks, [(vi, bi)], limit=20, reserved={0: 5})
    assert [(i, round(s, 9)) for _, i, s, _ in got] == [(i, round(s, 9)) for i, s in plain]
    v_map = dict(zip(v_idx.tolist(), v_sc.tolist()))
    assert all(v == v_map.get(i) for _, i, _, v in got)


def test_merged_idf_equals_one_big_bm25_index():
    rng = np.random.default_rng(1)
    parts = [[list(rng.choice(VOCAB[: 10 + 10 * k], size=12)) for _ in range(30 + 20 * k)] for k in range(3)]
    toks = ["kata2", "kata15", "kata25", "kata39"]
    big = BM25Index.build([d for p in parts for d in p])
    want = big.search(toks, 1000)
    idxs = [BM25Index.build(p) for p in parts]  # panjang dokumen sama -> avgdl sama -> skor harus identik
    n = sum(b.n_docs for b in idxs)
    idf = {}
    for t in set(toks):
        df = sum(b.doc_freq(t) for b in idxs)
        idf[t] = float(np.log1p((n - df + 0.5) / (df + 0.5)))
    got, off = {}, 0
    for b in idxs:
        i, s = b.search(toks, 1000, idf=idf)
        got.update({off + int(a): float(c) for a, c in zip(i, s)})
        off += b.n_docs
    assert got.keys() == set(want[0].tolist())
    for i, s in zip(*want):
        assert got[int(i)] == pytest.approx(float(s), rel=1e-5)


def test_irrelevant_collections_do_not_take_slots():
    rng = np.random.default_rng(2)
    target = _unit(rng.normal(size=DIM))
    relevant = _collection(rng, 60, center=target * 3, spread=0.3, words=VOCAB[:5])
    noise = [_collection(rng, 300, words=VOCAB[20:]) for _ in range(15)]
    cols = [(n[0], n[1]) for n in noise[:8]] + [relevant[:2]] + [(n[0], n[1]) for n in noise[8:]]
    got = fuse_collections(target, ["kata1", "kata3"], cols, limit=20)
    assert len(got) == 20 and {s for s, *_ in got} == {8}


def test_reserved_slots_for_university_collection():
    rng = np.random.default_rng(3)
    target = _unit(rng.normal(size=DIM))
    faculty = _collection(rng, 80, center=target * 3, spread=0.2, words=VOCAB[:5])
    university = _collection(rng, 80, words=VOCAB[:10])  # kurang mirip, tapi harus tetap terwakili
    cols = [university[:2], faculty[:2]]
    toks = ["kata1", "kata3"]
    without = fuse_collections(target, toks, cols, limit=20)
    with_res = fuse_collections(target, toks, cols, limit=20, reserved={0: 5})
    assert sum(s == 0 for s, *_ in without) < 5
    assert len(with_res) == 20 and sum(s == 0 for s, *_ in with_res) >= 5
    own = rrf_fuse([university[0].search(target, 50)[0], university[1].search(toks, 50)[0]], limit=5)
    assert {i for i, _ in own} <= {i for s, i, *_ in with_res if s == 0}
    rrf = [sc for *_, sc, _ in with_res]
    assert rrf == sorted(rrf, reverse=True)


def test_empty_and_tiny_collections_are_mapped_back_correctly():
    rng = np.random.default_rng(4)
    a, b = _collection(rng, 1), _collection(rng, 7)
    q = _unit(rng.normal(size=DIM))
    got = fuse_collections(q, ["kata0", "kata5"], [a[:2], b[:2]], limit=20)
    assert sorted((s, i) for s, i, *_ in got) == [(0, 0)] + [(1, i) for i in range(7)]


def _hit(kb, score):
    return {"kb": kb, "rerank_score": score, "vector_score": None}


def test_context_keeps_university_rules():
    from rag.service import RAGService

    svc = RAGService()
    fac = [_hit("fakultas/teknik", s) for s in (0.99, 0.98, 0.97, 0.96, 0.95)]
    uni = [_hit("ugm", 0.8), _hit("ugm", 0.5), _hit("ugm", 0.2)]
    ctx = svc.select_context(fac + uni)
    assert [(h["kb"], h["rerank_score"]) for h in ctx] == [
        ("fakultas/teknik", 0.99), ("fakultas/teknik", 0.98), ("fakultas/teknik", 0.97), ("ugm", 0.8), ("ugm", 0.5)]
    # potongan universitas yang lemah (< min_reserve_score) tidak dipaksakan masuk
    assert all(h["kb"] != "ugm" for h in svc.select_context(fac + [_hit("ugm", 0.25)]))
    # sudah ada 2 potongan universitas di 5 teratas -> tidak ada yang ditukar
    hits = sorted(fac[:3] + [_hit("ugm", 0.995), _hit("ugm", 0.96)] + uni, key=lambda h: -h["rerank_score"])
    assert svc.select_context(hits) == hits[:5]
    # di bawah ambang relevansi tetap dibuang
    assert svc.select_context([_hit("fakultas/teknik", 0.05), _hit("ugm", 0.09)]) == []
