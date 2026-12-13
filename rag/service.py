"""RAGService: knowledge base + retrieval hibrida + jawaban Gemini yang berdasar dokumen.

Alur per pertanyaan:

    embed kueri -> cari vektor (top-50) + BM25 (top-50) -> fusi RRF (20 kandidat)
    -> rerank cross-encoder -> saring ambang relevansi -> Gemini (stream)

Pencarian bisa mencakup beberapa koleksi sekaligus (dokumen universitas + fakultas,
lihat rag/fakultas.py). Semua koleksi diperingkat bersama seolah satu korpus
(rag/index/hybrid.py: fuse_collections), jadi jumlah kandidat dan biaya rerank tidak
bertambah walau banyak fakultas sudah berisi dokumen.

Jika tidak ada chunk yang lolos ambang relevansi, Gemini tidak dipanggil dan
jawaban penolakan baku dikembalikan — jawaban tidak pernah dibuat tanpa dasar
dokumen di knowledge base.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, AsyncIterator, Sequence

from . import fakultas as fak
from . import nonformal
from .config import chunk_params, load_config, resolve_device
from .index.hybrid import fuse_collections
from .indexer import IndexSnapshot, build_index, index_version, load_index
from .models import build_llm
from .models.gemini import LLMError
from .prompts import build_messages, build_rewrite_messages
from .store import KnowledgeBase, valid_collection_name
from .text import tokenize
from .timing import StageTimer

log = logging.getLogger(__name__)
_CITE_RE = re.compile(r"\[(\d{1,2})\]")


class RAGService:
    def __init__(self, cfg: dict | None = None) -> None:
        self.cfg = cfg or load_config()
        self.kb_root = Path(self.cfg["paths"]["kb_dir"])
        self.kb_root.mkdir(parents=True, exist_ok=True)
        self.chunk_cfg = chunk_params(self.cfg)
        self.retr = self.cfg.get("retrieval") or {}
        # Istilah sehari-hari -> istilah di dokumen UGM (mis. "ganjil" -> "gasal"), hanya untuk pencarian.
        self._istilah = [(re.compile(rf"\b{re.escape(str(a))}\b", re.IGNORECASE), str(b))
                         for a, b in (self.retr.get("istilah") or {}).items()]
        g = self.cfg.get("grounding") or {}
        self.refuse_message = " ".join(str(g.get("refuse_message", "")).split())
        self.wait_message = " ".join(str(g.get("wait_message", "")).split())
        self.unavailable_message = " ".join(str(g.get("unavailable_message", "")).split())
        self.default_collection = (self.cfg.get("kb") or {}).get("default_collection", "ugm")
        limits = self.cfg.get("limits") or {}
        self._llm_sem = asyncio.Semaphore(int(limits.get("max_concurrent_llm", 4)))

        self._lock = threading.RLock()
        self._build_lock = threading.Lock()
        self._kbs: dict[str, KnowledgeBase] = {}
        self._snaps: dict[str, IndexSnapshot] = {}
        self._embedder = None
        self._reranker = None
        self.llm = build_llm(self.cfg["models"])  # Gemini -> penyedia cadangan (rag/models/chain.py)
        if not (self.kb_root / self.default_collection / "collection.json").exists():
            KnowledgeBase.create(self.kb_root, self.default_collection, "Dokumen akademik resmi UGM")
        reg = self.cfg["paths"].get("fakultas")
        self.fakultas: list[dict[str, Any]] = fak.load_registry(reg) if reg else []
        self._fak = {f["slug"]: f for f in self.fakultas}
        for f in self.fakultas:  # folder kosong untuk fakultas yang belum punya dokumen
            name = fak.collection_of(f["slug"])
            if not (self.kb_root / name / "collection.json").exists():
                KnowledgeBase.create(self.kb_root, name, f["label"])

    # ================================================================ model
    @property
    def embedder(self):
        with self._lock:
            if self._embedder is None:
                from .models.embedder import Embedder

                e = self.cfg["models"]["embedder"]
                self._embedder = Embedder(
                    e["name"],
                    device=resolve_device(e.get("device")),
                    max_length=int(e.get("max_length", 512)),
                    pooling=e.get("pooling", "mean"),
                    query_prefix=e.get("query_prefix", ""),
                    passage_prefix=e.get("passage_prefix", ""),
                )
            return self._embedder

    @property
    def reranker_enabled(self) -> bool:
        return bool((self.cfg["models"].get("reranker") or {}).get("enabled", False))

    @property
    def reranker(self):
        with self._lock:
            if self._reranker is None and self.reranker_enabled:
                from .models.reranker import Reranker

                r = self.cfg["models"]["reranker"]
                self._reranker = Reranker(
                    r["name"],
                    device=resolve_device(r.get("device")),
                    max_length=int(r.get("max_length", 512)),
                    batch_size=int(r.get("batch_size", 16)),
                )
            return self._reranker

    def warmup(self) -> dict[str, float]:
        out: dict[str, float] = {}
        t = time.perf_counter()
        self.embedder.encode_query("pemanasan model")
        out["embedder_ms"] = (time.perf_counter() - t) * 1000
        if self.reranker_enabled:
            t = time.perf_counter()
            self.reranker.score("pemanasan", ["model reranker"])
            out["reranker_ms"] = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        self.snapshot()
        out["index_ms"] = (time.perf_counter() - t) * 1000
        return out

    # ================================================================ koleksi
    def kb(self, name: str | None = None) -> KnowledgeBase:
        name = name or self.default_collection
        with self._lock:
            if name not in self._kbs:
                self._kbs[name] = KnowledgeBase(self.kb_root, name)
            return self._kbs[name]

    def create_collection(self, name: str, description: str = "") -> dict[str, Any]:
        if not valid_collection_name(name):
            raise ValueError("Nama koleksi hanya boleh huruf kecil, angka, '-' dan '_'")
        kb = KnowledgeBase.create(self.kb_root, name, description)
        with self._lock:
            self._kbs[name] = kb
        return kb.stats()

    def collections(self) -> list[dict[str, Any]]:
        return [self.kb(n).stats() for n in KnowledgeBase.list_names(self.kb_root)]

    # ================================================================ fakultas & prodi
    def _prodi_entry(self, name: str) -> tuple[dict[str, Any], dict[str, str]] | None:
        fp = fak.prodi_of(name)
        f = self._fak.get(fp[0]) if fp else None
        p = next((p for p in f["prodi"] if p["slug"] == fp[1]), None) if f else None
        return (f, p) if p else None

    def kb_label(self, name: str) -> str | None:
        """'Fakultas Teknik' untuk fakultas/teknik, 'Sekolah Vokasi' untuk fakultas/sekolah-vokasi,
        'Program Studi Ilmu Komputer' untuk prodi/mipa/ilmu-komputer; None = universitas."""
        e = self._prodi_entry(name)
        if e:
            return f"Program Studi {e[1]['nama']}"
        f = self._fak.get(fak.slug_of(name) or "")
        return f["label"] if f else None

    def is_public_collection(self, name: str) -> bool:
        return (name == self.default_collection or (fak.slug_of(name) or "") in self._fak
                or self._prodi_entry(name) is not None)

    def merged_label(self, names: Sequence[str]) -> str | None:
        """Label untuk dokumen yang salinannya ada di beberapa koleksi: universitas bila salah satunya
        universitas, fakultas bila salah satunya tingkat fakultas, selain itu daftar prodinya."""
        if self.default_collection in names:
            return None
        for n in names:
            if fak.slug_of(n):
                return self.kb_label(n)
        prodi = [e[1]["nama"] for n in names if (e := self._prodi_entry(n))]
        return "Program Studi " + ", ".join(dict.fromkeys(prodi)) if prodi else self.kb_label(names[0])

    def has_collection(self, name: str) -> bool:
        return valid_collection_name(name) and (self.kb_root / name / "collection.json").exists()

    def ensure_collection(self, name: str) -> KnowledgeBase:
        """Koleksi prodi dibuat saat dokumen pertamanya diunggah (bukan 94 folder kosong sekaligus)."""
        if not self.is_public_collection(name):
            raise ValueError("Koleksi tidak dikenal.")
        if not self.has_collection(name):
            self.create_collection(name, self.kb_label(name) or "")
        return self.kb(name)

    def prodi_collections(self, fakultas: str | None = None) -> list[str]:
        """Koleksi prodi yang sudah ada (punya folder), urut sesuai data/fakultas.yaml."""
        out = []
        for f in self.fakultas:
            if fakultas and f["slug"] != fakultas:
                continue
            out += [n for p in f["prodi"] if self.has_collection(n := fak.prodi_collection_of(f["slug"], p["slug"]))]
        return out

    def scope(self, fakultas: str | None = None, prodi: str | None = None) -> list[str]:
        """Koleksi yang dicari (lihat rag/fakultas.py): universitas selalu ikut; fakultas & prodi terpilih
        mempersempit. Dengan prodi terpilih, dokumen prodi lain di fakultas itu tidak dicari."""
        if fakultas:
            if fakultas not in self._fak:
                raise ValueError("Fakultas tidak dikenal.")
            base = [self.default_collection, fak.collection_of(fakultas)]
            if prodi:
                p = self.prodi_focus(fakultas, prodi)
                return base + ([p.collection] if self.has_collection(p.collection) else [])
            return base + self.prodi_collections(fakultas)
        if prodi:
            raise ValueError("Pilih fakultas dulu sebelum memilih program studi.")
        return ([self.default_collection] + [fak.collection_of(f["slug"]) for f in self.fakultas]
                + self.prodi_collections())

    def prodi_focus(self, fakultas: str | None, prodi: str | None) -> fak.ProdiFocus | None:
        """Prodi terpilih (slug) di fakultas terpilih; None bila tidak memilih prodi."""
        if not prodi:
            return None
        f = self._fak.get(fakultas or "")
        if f is None:
            raise ValueError("Pilih fakultas dulu sebelum memilih program studi.")
        p = next((p for p in f["prodi"] if p["slug"] == prodi), None)
        if p is None:
            raise ValueError("Program studi tidak dikenal.")
        return fak.ProdiFocus(f, p)

    def snapshot(self, name: str | None = None) -> IndexSnapshot | None:
        kb = self.kb(name)
        ver = index_version(kb)
        with self._lock:
            snap = self._snaps.get(kb.name)
            if ver is None:
                return None
            if snap is None or snap.version != ver:
                snap = load_index(kb)
                if snap is not None:
                    self._snaps[kb.name] = snap
            return snap

    def rebuild(self, collection: str | None = None, *, full: bool = False, log_fn=None, progress=None) -> dict:
        kb = self.kb(collection)
        with self._build_lock:
            snap, meta = build_index(kb, self.embedder, full=full, log_fn=log_fn, progress=progress)
        with self._lock:
            self._snaps[kb.name] = snap
        return meta

    # ================================================================ retrieval
    def retrieve(self, question: str, collections: str | Sequence[str] | None = None,
                 timer: StageTimer | None = None, prodi: fak.ProdiFocus | None = None) -> list[dict[str, Any]]:
        """Kandidat chunk terurut relevansi (skor reranker bila aktif).

        ``collections``: satu nama, daftar nama (mis. hasil :meth:`scope`), atau None = koleksi universitas.
        Koleksi yang masih kosong dilewati. Tiap hit membawa ``kb`` (nama koleksi asalnya).

        ``prodi`` (hanya berpengaruh bila reranker aktif):

        - Dokumen milik prodi itu (koleksi ``prodi/<f>/<p>``): ``prodi_reserve`` kandidat teratasnya selalu
          ikut di-rerank. Skornya = max(s, ``prodi_own_weight`` x s_prodi), dengan s_prodi = skor
          "pertanyaan (Program Studi X)" terhadap "judul (Program Studi X) + isi", karena penanya memang
          bertanya dalam konteks prodinya. Reranker gagal tanpa konteks itu: panduan magang prodi diberi
          0,02 untuk "Bagaimana mekanisme magang?", sedangkan bagian kurikulum tentang mekanisme KKN 0,80.
          Bobotnya < 1 karena s_prodi juga tinggi untuk pertanyaan yang tidak berkaitan (kecocokan nama
          prodi); dengan 0,6, pertanyaan universitas rata-rata membawa 0,1 potongan dokumen prodi.
        - Dokumen fakultas yang membahas banyak prodi (fakultas dengan >1 prodi): sebagian kandidat dicari
          dengan pertanyaan + nama prodi, lalu skor rerank (dinilai terhadap pertanyaan asli) dikali
          ``prodi_boost`` untuk potongan yang menyebut prodi itu dan ``prodi_other_factor`` untuk yang hanya
          menyebut prodi lain. Nama prodi tidak dimasukkan ke kueri reranker untuk dokumen ini karena
          reranker lalu menilai tinggi potongan apa pun yang menyebut nama itu (mis. tabel kurikulum untuk
          pertanyaan soal cuti).
        """
        timer = timer or StageTimer()
        question = self.search_text(question)
        names = [collections] if isinstance(collections, str) else list(collections or [self.default_collection])
        sources = [(self.kb(n), snap) for n in names if (snap := self.snapshot(n)) is not None and snap.size]
        if not sources:
            label = names[0] if len(names) == 1 else "yang dipilih"
            raise ValueError(f"Knowledge base '{label}' masih kosong atau belum diindeks.")
        r = self.retr
        embedder = self.embedder
        reranker = self.reranker if self.reranker_enabled else None
        with timer.stage("embed_query"):
            q = embedder.encode_query(question)
        # Koleksi universitas berlaku untuk semua orang: beberapa kandidat teratasnya selalu
        # ikut agar tidak tergeser dokumen fakultas yang jauh lebih banyak.
        uni = next((s for s, (kb, _) in enumerate(sources) if kb.name == self.default_collection), None)
        own = next((s for s, (kb, _) in enumerate(sources) if prodi is not None and kb.name == prodi.collection), None)
        reserved: dict[int, int] = {}
        if len(sources) > 1:
            if uni is not None:
                reserved[uni] = int(r.get("reserve_default", 5))
            if own is not None and reranker is not None:  # dokumen milik prodi terpilih selalu ikut dinilai
                reserved[own] = int(r.get("prodi_reserve", 5))
        focus = prodi if prodi is not None and prodi.ranks and reranker is not None else None
        limit = int(r.get("rerank_candidates", 20))

        def search(query_vec, query_text: str, n: int):
            return fuse_collections(
                query_vec, tokenize(query_text), [(snap.vectors, snap.bm25) for _, snap in sources],
                top_k_vector=int(r.get("top_k_vector", 50)), top_k_bm25=int(r.get("top_k_bm25", 50)),
                rrf_k=int(r.get("rrf_k", 60)), limit=n, reserved=reserved or None)

        # Salinan dokumen yang sama di beberapa koleksi (mis. panduan departemen yang disalin ke tiap prodinya)
        # hanya boleh menempati satu tempat kandidat. Potongan yang judul & isinya kembar dibuang; bila ada
        # yang terbuang, pencarian diulang dengan jendela lebih lebar. Tanpa salinan, hasilnya sama persis
        # dengan sebelumnya (termasuk jatah kandidat universitas & prodi dari fuse_collections).
        cache: dict[tuple[int, int], dict[str, Any] | None] = {}
        copies: dict[tuple[str, str], list[str]] = {}

        def unique(picked, skip: set) -> list[tuple]:
            need: dict[int, list[int]] = {}
            for s, i, _, _ in picked:
                cid = int(sources[s][1].chunk_ids[i])
                if (s, cid) not in cache:
                    need.setdefault(s, []).append(cid)
            for s, cids in need.items():
                got = sources[s][0].get_chunks(cids)
                cache.update({(s, c): got.get(c) for c in cids})
            out, keys = [], set()
            for s, i, rrf, v in picked:
                cid = int(sources[s][1].chunk_ids[i])
                row = cache[(s, cid)]
                if row is None:  # chunk sudah dihapus tapi indeks belum dibangun ulang
                    continue
                key = (row["title"], row["text"])
                kbs = copies.setdefault(key, [])
                if sources[s][0].name not in kbs:
                    kbs.append(sources[s][0].name)
                if key not in keys and key not in skip:
                    keys.add(key)
                    out.append((s, cid, rrf, v, row, key))
            return out

        def pick(query_vec, query_text: str, window: int, n: int, skip: set) -> list[tuple]:
            got = []
            for _ in range(3):
                picked = search(query_vec, query_text, window)
                got = unique(picked, skip)
                if len(got) >= n or len(picked) < window:
                    break
                window += n - len(got)
            return got

        with timer.stage("search"):
            if focus is None:
                chosen = pick(q, question, limit, limit, set())
            else:
                q2_text = f"{question} {focus.nama}"
                q2 = embedder.encode_query(q2_text)
                n_base = int(r.get("prodi_question_candidates", 15))
                chosen = pick(q, question, n_base, n_base, set())
                chosen += pick(q2, q2_text, limit, int(r.get("prodi_extra_candidates", 10)),
                               {c[5] for c in chosen})[: int(r.get("prodi_extra_candidates", 10))]
        hits: list[dict[str, Any]] = []
        for s, cid, rrf, v, row, key in chosen:
            name = sources[s][0].name
            label = self.merged_label(copies[key]) if len(copies[key]) > 1 else self.kb_label(name)
            hits.append({**row, "chunk_id": cid, "kb": name, "kb_label": label,
                         "rrf_score": round(rrf, 5), "vector_score": round(v, 4) if v is not None else None,
                         "rerank_score": None})
        if reranker is not None and hits:
            texts = [f"{h['title']}\n{h['text']}" for h in hits]
            owned = [j for j, h in enumerate(hits) if own is not None and h["kb"] == prodi.collection]
            with timer.stage("rerank"):
                scores = [float(x) for x in reranker.score(question, texts)]
                if owned:  # asal dokumen ditulis di judulnya, karena isinya belum tentu menyebut nama prodi
                    tag = f"(Program Studi {prodi.nama})"
                    alt = reranker.score(f"{question} {tag}",
                                         [f"{hits[j]['title']} {tag}\n{hits[j]['text']}" for j in owned])
                    w = float(r.get("prodi_own_weight", 1.0))
                    for j, a in zip(owned, alt):
                        scores[j] = max(scores[j], w * float(a))
            boost, other = float(r.get("prodi_boost", 1.5)), float(r.get("prodi_other_factor", 0.3))
            for j, (h, s) in enumerate(zip(hits, scores)):
                # Dokumen milik prodi tidak ikut dinaikkan: skornya sudah dinilai dengan konteks prodi, dan bila
                # dikali lagi pertanyaan umum ikut kemasukan rata-rata 0,7 potongannya (uji 20 pertanyaan).
                # Tetapi bagian yang hanya menyebut prodi lain tetap diturunkan (mis. panduan departemen
                # yang disalin ke tiap prodinya juga memuat kurikulum prodi-prodi lain).
                f = focus.factor(texts[j], boost=boost, other=other) if focus else 1.0
                if f > 1 and prodi is not None and h["kb"] == prodi.collection:
                    f = 1.0
                h["rerank_score"] = round(min(1.0, s * f), 4)
            # Skor sama (mis. sama-sama 1,0 setelah dikali): dokumen yang lebih khusus didahulukan.
            hits.sort(key=lambda h: (-h["rerank_score"], -self._specificity(h["kb"])))
        return hits

    @staticmethod
    def _specificity(name: str) -> int:
        return 2 if fak.prodi_of(name) else 1 if fak.slug_of(name) else 0

    def search_text(self, question: str) -> str:
        """Pertanyaan untuk pencarian: bahasa tidak baku dibakukan (``rag/nonformal.py``, mis. "brp sks
        min biar bisa ikut kkn" -> "berapa sks minimal agar bisa mengikuti kkn"), lalu istilah sehari-hari
        diganti istilah yang dipakai dokumen UGM (``retrieval.istilah``). Model bahasa tetap menerima
        pertanyaan asli pengguna."""
        if self.retr.get("nonformal", True):
            question = nonformal.normalize(question)
        for pattern, repl in self._istilah:
            question = pattern.sub(repl, question)
        return question

    def select_context(self, hits: list[dict[str, Any]], prodi: fak.ProdiFocus | None = None) -> list[dict[str, Any]]:
        k = int(self.retr.get("top_k_context", 5))
        if not self.reranker_enabled:
            thr = float(self.retr.get("min_vector_score", 0.8))
            return [h for h in hits if (h["vector_score"] or 0) >= thr][:k]
        thr = float(self.retr.get("min_rerank_score", 0.1))
        keep = [h for h in hits if (h["rerank_score"] or 0) >= thr]
        ctx = keep[:k]
        # Aturan universitas berlaku untuk semua fakultas: bila konteks penuh dengan potongan
        # fakultas, tukar yang skornya terendah dengan potongan universitas yang cukup relevan.
        # Potongan dokumen prodi terpilih yang sudah masuk konteks tidak ikut ditukar.
        uni = self.default_collection
        own = prodi.collection if prodi is not None else None
        keep_own = {id(h) for h in [h for h in ctx if own and h.get("kb") == own][: int(self.retr.get("prodi_reserve_context", 2))]}
        want = int(self.retr.get("reserve_default_context", 0)) - sum(h.get("kb") == uni for h in ctx)
        if want > 0:
            bar = max(thr, float(self.retr.get("min_reserve_score", 0.3)))
            extra = [h for h in keep[k:] if h.get("kb") == uni and h["rerank_score"] >= bar][:want]
            drop = {id(h) for h in [h for h in reversed(ctx) if h.get("kb") != uni and id(h) not in keep_own][: len(extra)]}
            ctx = sorted([h for h in ctx if id(h) not in drop] + extra[: len(drop)], key=lambda h: -h["rerank_score"])
        return ctx

    @staticmethod
    def source_view(n: int, h: dict[str, Any]) -> dict[str, Any]:
        return {
            "n": n,
            "chunk_id": h["chunk_id"],
            "kb": h.get("kb"),
            "fakultas": h.get("kb_label"),
            "doc_id": h["doc_id"],
            "title": h["title"],
            "url": h.get("source_url"),
            "category": h.get("category"),
            "source_type": h.get("source_type"),
            "page_start": h.get("page_start"),
            "page_end": h.get("page_end"),
            "score": h.get("rerank_score") if h.get("rerank_score") is not None else h.get("vector_score"),
            "text": h["text"],
        }

    # ================================================================ jawab
    async def answer_stream(self, question: str, *, collections: str | Sequence[str] | None = None,
                            prodi: fak.ProdiFocus | None = None) -> AsyncIterator[dict[str, Any]]:
        """Event: meta (sumber) -> [wait] -> token* -> done, atau error."""
        timer = StageTimer()
        req_id = uuid.uuid4().hex[:12]
        try:
            question = " ".join((question or "").split())
            if not question:
                raise ValueError("Pertanyaan kosong")
            hits = await asyncio.to_thread(self.retrieve, question, collections, timer, prodi)
            hits = await self._retry_weak(question, hits, collections, timer, prodi)
            context = self.select_context(hits, prodi)
            sources = [self.source_view(i, h) for i, h in enumerate(context, 1)]
            yield {"type": "meta", "request_id": req_id, "sources": sources}

            refused = False
            llm_stats: dict[str, Any] = {}
            parts: list[str] = []
            if not context:
                refused = True
                parts.append(self.refuse_message)
                yield {"type": "token", "text": self.refuse_message}
            else:
                messages = build_messages(question, context, self.refuse_message,
                                          prodi=f"{prodi.nama} ({prodi.fakultas})" if prodi else None)
                with timer.stage("llm"):
                    try:
                        async for ev in self._generate(messages):
                            if ev["type"] == "token":
                                parts.append(ev["text"])
                                yield ev
                            elif ev["type"] == "wait":
                                yield ev
                            elif ev["type"] == "stats":
                                llm_stats = {k: v for k, v in ev.items() if k != "type"}
                    except LLMError as exc:
                        if parts:  # jawaban sudah sebagian tampil
                            raise
                        # Gemini gagal atau terlalu lama, tapi dokumen rujukannya sudah ketemu:
                        # arahkan pengguna ke dokumen itu alih-alih pesan error biasa.
                        log.warning("request %s: %s", req_id, exc)
                        yield {"type": "error", "request_id": req_id, "message": self.unavailable_message,
                               "detail": exc.public, "sources_shown": True}
                        return

            answer = "".join(parts).strip()
            if context and self._is_refusal(answer):
                refused = True
            cited = sorted({int(n) for n in _CITE_RE.findall(answer) if 1 <= int(n) <= len(context)})
            yield {
                "type": "done",
                "request_id": req_id,
                "answer": answer,
                "refused": refused,
                "cited": cited,
                "uncited_warning": bool(context and not refused and not cited),
                "timings_ms": timer.as_dict(1),
                "total_ms": round(timer.elapsed_ms(), 1),
                "llm": llm_stats,
            }
        except LLMError as exc:
            log.warning("request %s: %s", req_id, exc)
            yield {"type": "error", "request_id": req_id, "message": exc.public}
        except ValueError as exc:
            yield {"type": "error", "request_id": req_id, "message": str(exc)}
        except Exception:  # noqa: BLE001
            log.exception("request %s gagal", req_id)
            yield {"type": "error", "request_id": req_id, "message": "Terjadi kesalahan di server. Coba lagi."}

    async def _retry_weak(self, question: str, hits: list[dict[str, Any]], collections, timer: StageTimer,
                          prodi: fak.ProdiFocus | None) -> list[dict[str, Any]]:
        """Pencarian lemah (skor reranker teratas < ``retrieval.rewrite.below``): minta LLM menulis ulang
        pertanyaan ke bahasa baku, cari lagi, lalu pakai hasil yang skornya lebih tinggi.

        Untuk bahasa chat yang tidak tertangani kamus ``rag/nonformal.py``, misalnya "klo mau keluar dr
        kampus gmn prosedurnya" (0,46) -> "Bagaimana prosedur mengundurkan diri sebagai mahasiswa?" (0,87).
        Pertanyaan yang sudah kuat tidak memanggil LLM tambahan. Model tetap menjawab pertanyaan asli."""
        rw = self.retr.get("rewrite") or {}
        if not rw.get("enabled", True) or not self.reranker_enabled:
            return hits
        top = hits[0]["rerank_score"] if hits else 0.0
        if top >= float(rw.get("below", 0.35)) or not getattr(self.llm, "configured", True):
            return hits
        with timer.stage("rewrite"):
            alt = await self._rewrite(question, float(rw.get("timeout_s", 8)), rw.get("prefer", "cadangan"))
        if not alt:
            return hits
        hits2 = await asyncio.to_thread(self.retrieve, alt, collections, timer, prodi)
        top2 = hits2[0]["rerank_score"] if hits2 else 0.0
        log.info("pencarian lemah %.2f -> ditulis ulang %.2f: %r -> %r", top, top2, question, alt)
        if top2 <= top:
            return hits
        # Skor tinggi dari hasil tulis ulang belum tentu benar (reranker lemah; "evaluasi 2 thn pertama" pernah
        # ditulis ulang lalu menemukan aturan magister/doktor). Dua potongan teratas pencarian asli tetap ikut
        # konteks bila lolos ambang, dan model memilih mana yang relevan.
        thr = float(self.retr.get("min_rerank_score", 0.1))
        k = int(self.retr.get("top_k_context", 5))
        orig = [h for h in hits[:2] if (h["rerank_score"] or 0) >= thr]
        n_new = max(1, k - len(orig))
        out, seen = [], set()
        for h in hits2[:n_new] + orig + hits2[n_new:] + hits[2:]:
            key = (h["kb"], h["chunk_id"])
            if key not in seen:
                seen.add(key)
                out.append(h)
        return out

    async def _rewrite(self, question: str, timeout_s: float, prefer: str = "cadangan") -> str | None:
        """Pertanyaan dalam bahasa baku dari LLM (satu baris), atau None bila gagal/terlalu lama.

        ``prefer: cadangan`` memakai penyedia cadangan (Qwen di Helipod) bila ada: tulis ulang hanya butuh
        ±230 token dan Qwen selesai dalam ±1 detik, sedangkan Gemini gratis dibatasi 5 permintaan/menit
        (kuota itu lebih baik dipakai untuk menjawab) dan pernah butuh 16 detik untuk permintaan sekecil ini."""
        src = self.llm
        extra = [p for p in getattr(self.llm, "providers", [])[1:] if p.configured]
        if prefer == "cadangan" and extra:
            src = extra[0]

        async def run() -> str:
            parts: list[str] = []
            async for ev in src.stream_chat(build_rewrite_messages(question), max_tokens=512):
                if ev["type"] == "token":
                    parts.append(ev["text"])
            return "".join(parts)

        try:
            text = await asyncio.wait_for(run(), timeout_s)
        except Exception as exc:  # noqa: BLE001 — penulisan ulang hanya bantuan; gagal = pakai hasil awal
            log.info("penulisan ulang pertanyaan dilewati: %r", exc)
            return None
        line = next((ln for ln in text.strip().splitlines() if ln.strip()), "")
        line = " ".join(line.strip().strip("\"'“”*").split())
        if not line or len(line) > 300 or line.lower() == question.lower():
            return None
        return line

    async def _generate(self, messages: list[dict[str, str]]) -> AsyncIterator[dict[str, Any]]:
        """Stream LLM dengan event tambahan ``wait`` dan batas waktu token pertama.

        ``wait`` dikirim sekali bila jawaban tertunda: antre giliran LLM, model utama gagal lalu
        pindah ke model cadangan, atau token pertama belum keluar setelah ``slow_notice_s``.
        Bila token pertama belum keluar dalam ``first_token_timeout_s`` -> LLMError.
        """
        c = self.cfg["models"]["llm"]
        loop = asyncio.get_running_loop()
        start = loop.time()
        notice_at = start + float(c.get("slow_notice_s", 8))
        deadline = start + float(c.get("first_token_timeout_s", 40))
        told = False

        def wait(reason: str) -> dict[str, Any]:
            nonlocal told
            told = True
            return {"type": "wait", "reason": reason, "message": self.wait_message}

        def too_slow() -> LLMError:
            return LLMError("token pertama melewati batas waktu", "Layanan AI terlalu lama merespons.", status=504)

        if self._llm_sem.locked():
            yield wait("antre")
        try:
            await asyncio.wait_for(self._llm_sem.acquire(), max(0.0, deadline - loop.time()))
        except TimeoutError:
            raise too_slow() from None

        queue: asyncio.Queue = asyncio.Queue()

        async def pump() -> None:  # seluruh stream Gemini berjalan di satu task
            try:
                async for ev in self.llm.stream_chat(messages):
                    await queue.put(ev)
                await queue.put(None)
            except Exception as exc:  # noqa: BLE001 — diteruskan ke pembaca antrean
                await queue.put(exc)

        task = asyncio.create_task(pump())
        try:
            started = False
            while True:
                if started:
                    item = await queue.get()
                else:
                    until = deadline if told else min(deadline, notice_at)
                    try:
                        item = await asyncio.wait_for(queue.get(), max(0.0, until - loop.time()))
                    except TimeoutError:
                        if loop.time() >= deadline:
                            raise too_slow() from None
                        yield wait("lambat")
                        continue
                if item is None:
                    return
                if isinstance(item, Exception):
                    raise item
                if item["type"] == "fallback":
                    if not told:
                        yield wait("model_cadangan")
                    continue
                started = started or item["type"] == "token"
                yield item
        finally:
            task.cancel()
            with contextlib.suppress(BaseException):
                await task
            self._llm_sem.release()

    def _is_refusal(self, answer: str) -> bool:
        a = " ".join(answer.split()).lower()
        ref = self.refuse_message.lower()
        return bool(a) and (a.startswith(ref[:60]) or a in ref)

    async def close(self) -> None:
        await self.llm.aclose()
