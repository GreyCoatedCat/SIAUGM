"""Pertanyaan gaya chat dibakukan untuk pencarian; pencarian lemah ditulis ulang oleh LLM."""

import asyncio
import copy

import pytest

from rag.config import load_config
from rag.models.gemini import LLMError
from rag.nonformal import normalize
from rag.service import RAGService


@pytest.mark.parametrize("chat, baku", [
    ("kkn tu gmn sih mekanismenya kak", "bagaimana mekanisme kkn"),
    ("libur smt ganjil kpn ya min", "kapan jadwal libur semester ganjil"),
    ("ipk min brp biar dpt cumlaude", "ipk minimal berapa agar dapat cumlaude"),
    ("maks ambil sks per smt brp", "berapa maksimal mengambil sks per semester"),
    ("mau wisuda syaratnya apa aja", "apa saja syarat wisuda"),
    ("kalo mau ngulang matkul gmn caranya", "bagaimana cara mengulang mata kuliah"),
    ("boleh ga ambil matkul prodi lain", "apakah boleh mengambil mata kuliah prodi lain"),
    ("semester pendek itu apa sih", "apa itu semester pendek semester antara"),
    ("krsan smt ganjil kpn", "kapan jadwal pengisian KRS semester ganjil"),
    ("kapaaan bayar ukt nya kak", "kapan jadwal bayar pembayaran ukt"),
    ("bisa pindah jurusan ga sih, caranya gmn", "bagaimana cara bisa pindah jurusan program studi"),
])
def test_chat_style_becomes_formal(chat, baku):
    assert normalize(chat) == baku


@pytest.mark.parametrize("q", [
    "Bagaimana mekanisme KKN?",
    "Apa syarat mengajukan cuti akademik?",
    "Berapa SKS minimal untuk mengikuti KKN pada semester gasal 2026/2027?",
    "Kapan batas pembayaran UKT semester gasal?",
    "Mengapa mahasiswa hanya boleh cuti dua semester?",
])
def test_formal_question_is_unchanged(q):
    assert normalize(q) == q


@pytest.mark.parametrize("chat, baku", [
    # milik pribadi "-ku"/"-mu"/"saya": dokumen memakai kata dasarnya dan "mahasiswa"
    ("kapan liburku", "kapan jadwal libur semester"),
    ("libur saya kapan?", "kapan jadwal libur semester?"),
    ("kapan wisudaku", "kapan jadwal wisuda"),
    ("kapan kuliahku mulai lagi", "kapan jadwal perkuliahan semester dimulai"),
    ("siapa dosen waliku", "siapa dosen pembimbing akademik"),
    ("dospemku susah dihubungi", "dosen pembimbing susah dihubungi"),
    ("krsku belum disetujui", "krs belum disetujui"),
    ("UKT-ku berapa", "berapa UKT"),
    ("ipk ku berapa", "berapa ipk"),
    ("ukt saya berapa", "berapa ukt"),
    ("apakah saya bisa cuti", "apakah mahasiswa bisa cuti"),
    ("aku boleh ga ambil matkul prodi lain", "apakah mahasiswa boleh mengambil mata kuliah prodi lain"),
    ("Saya mahasiswa semester 5, apakah bisa KKN?", "mahasiswa semester 5, apakah bisa KKN?"),
])
def test_possessive_and_first_person_become_general(chat, baku):
    assert normalize(chat) == baku


@pytest.mark.parametrize("q", [
    "Peraturan yang berlaku bagi pelaku plagiarisme",  # berlaku, pelaku: bukan "-ku"
    "Kode etik perilaku pemangku kepentingan",
    "Buku panduan Ilmu Komputer",                     # kata dasar < 3 huruf tidak dipotong
    "Mahasiswa bertemu dosen pembimbing",
    "Apa itu Mata Kuliah Umum (KU)?",                  # "KU" huruf besar: singkatan
    "Kapan hari libur nasional?",
])
def test_words_ending_in_ku_mu_are_kept(q):
    assert normalize(q) == q


def test_words_are_matched_whole_and_ugm_filler_is_dropped():
    assert normalize("Gaji dosen gak naik") == "Gaji dosen tidak naik"  # "ga" di dalam "Gaji" tidak diganti
    assert normalize("Apa definisi semester antara menurut ketentuan resmi Universitas Gadjah Mada?") == \
        "Apa definisi semester antara?"
    assert normalize("syarat wisuda di ugm apa aja") == "apa saja syarat wisuda"


def test_search_text_applies_normalization_then_istilah():
    svc = RAGService()
    assert svc.search_text("libur smt ganjil kpn ya min") == "kapan jadwal libur semester gasal"
    cfg = copy.deepcopy(load_config())
    cfg["retrieval"]["nonformal"] = False
    assert RAGService(cfg).search_text("libur smt ganjil kpn") == "libur smt gasal kpn"


# ---------------------------------------------------------------- tulis ulang oleh LLM
def _hit(cid, score, kb="ugm"):
    return {"chunk_id": cid, "doc_id": cid, "title": f"Dok {cid}", "text": f"isi {cid}", "source_url": None,
            "category": None, "source_type": "pdf", "page_start": 1, "page_end": 1, "rerank_score": score,
            "vector_score": 0.5, "rrf_score": 0.01, "kb": kb, "kb_label": None}


class FakeLLM:
    configured = True

    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.calls = reply, error, []

    async def stream_chat(self, messages, **kw):
        self.calls.append(messages[-1]["content"])
        if self.error:
            raise self.error
        yield {"type": "token", "text": self.reply}
        yield {"type": "stats", "model": "palsu"}

    async def aclose(self):
        pass


def _retry(first, second, llm):
    svc = RAGService()
    svc.llm = llm
    asked = []

    def retrieve(question, collections=None, timer=None, prodi=None):
        asked.append(question)
        return [dict(h) for h in second]

    svc.retrieve = retrieve
    from rag.timing import StageTimer
    out = asyncio.run(svc._retry_weak("klo mau keluar dr kampus gmn", [dict(h) for h in first], None, StageTimer(), None))
    return out, asked


def test_strong_retrieval_does_not_call_llm():
    llm = FakeLLM("Bagaimana prosedur mengundurkan diri?")
    out, asked = _retry([_hit(1, 0.9)], [_hit(2, 0.99)], llm)
    assert llm.calls == [] and asked == [] and [h["chunk_id"] for h in out] == [1]


def test_weak_retrieval_is_rewritten_and_keeps_original_evidence():
    llm = FakeLLM('"Bagaimana prosedur mengundurkan diri?"')
    first = [_hit(1, 0.2), _hit(2, 0.15), _hit(3, 0.05)]
    second = [_hit(10, 0.9), _hit(11, 0.8), _hit(12, 0.7), _hit(13, 0.6), _hit(1, 0.5)]
    out, asked = _retry(first, second, llm)
    assert asked == ["Bagaimana prosedur mengundurkan diri?"]
    # 3 teratas hasil tulis ulang, lalu 2 teratas pencarian asli (lolos ambang), tanpa duplikat
    assert [h["chunk_id"] for h in out][:5] == [10, 11, 12, 1, 2]
    assert len({(h["kb"], h["chunk_id"]) for h in out}) == len(out)


def test_rewrite_that_scores_lower_or_fails_keeps_original():
    first = [_hit(1, 0.2)]
    out, _ = _retry(first, [_hit(9, 0.1)], FakeLLM("Pertanyaan lain?"))
    assert [h["chunk_id"] for h in out] == [1]
    out, asked = _retry(first, [_hit(9, 0.9)], FakeLLM(error=LLMError("kuota habis", status=429)))
    assert [h["chunk_id"] for h in out] == [1] and asked == []


def test_rewrite_prefers_backup_provider():
    class Chain:
        configured = True

        def __init__(self, providers):
            self.providers = providers

    utama, cadangan = FakeLLM("dari utama?"), FakeLLM("dari cadangan?")
    svc = RAGService()
    svc.llm = Chain([utama, cadangan])
    assert asyncio.run(svc._rewrite("gmn", 2)) == "dari cadangan?"
    assert utama.calls == [] and cadangan.calls == ["gmn"]
