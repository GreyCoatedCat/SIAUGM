"""Pesan menunggu dan jalan keluar ke dokumen rujukan saat model sibuk, kena limit, atau terlalu lama."""

import asyncio
import copy

import pytest

from rag.config import load_config
from rag.models.gemini import LLMError
from rag.service import RAGService

HIT = {"chunk_id": 7, "doc_id": 3, "title": "Peraturan Rektor", "text": "Mahasiswa boleh cuti dua semester.",
       "source_url": None, "category": "peraturan", "source_type": "pdf", "page_start": 4, "page_end": 4,
       "rerank_score": 0.9, "vector_score": 0.8, "rrf_score": 0.03, "kb": "ugm", "kb_label": None}


class FakeLLM:
    def __init__(self, script):
        self.script = script
        self.closed = False

    async def stream_chat(self, messages):
        try:
            for step in self.script:
                if isinstance(step, (int, float)):
                    await asyncio.sleep(step)
                elif isinstance(step, Exception):
                    raise step
                else:
                    yield step
        finally:
            self.closed = True

    async def aclose(self):
        pass


def _svc(script):
    cfg = copy.deepcopy(load_config())
    cfg["models"]["llm"].update(slow_notice_s=0.05, first_token_timeout_s=0.3)
    svc = RAGService(cfg)
    svc.llm = FakeLLM(script)
    svc.retrieve = lambda question, collections=None, timer=None, prodi=None: [dict(HIT)]
    return svc


def _run(svc, before=None):
    async def go():
        if before:
            await before(svc)
        return [ev async for ev in svc.answer_stream("Berapa lama cuti?")]

    return asyncio.run(go())


TOKEN = {"type": "token", "text": "Dua semester [1]."}
STATS = {"type": "stats", "model": "m"}


def test_fast_answer_has_no_wait_message():
    evs = _run(_svc([TOKEN, STATS]))
    assert [e["type"] for e in evs] == ["meta", "token", "done"]


def test_slow_first_token_shows_wait_message_once():
    svc = _svc([0.2, TOKEN, STATS])
    evs = _run(svc)
    assert [e["type"] for e in evs] == ["meta", "wait", "token", "done"]
    assert evs[1]["reason"] == "lambat" and evs[1]["message"] == svc.wait_message
    assert "dokumen berikut" in svc.wait_message


def test_switching_to_fallback_model_shows_wait_message():
    fb = {"type": "fallback", "model": "cadangan", "after": "utama", "status": 429}
    evs = _run(_svc([fb, TOKEN, STATS]))
    assert [e["type"] for e in evs] == ["meta", "wait", "token", "done"]
    assert evs[1]["reason"] == "model_cadangan"


def test_too_slow_points_to_sources_and_stops_the_model():
    svc = _svc([5, TOKEN])
    evs = _run(svc)
    assert [e["type"] for e in evs] == ["meta", "wait", "error"]
    err = evs[-1]
    assert err["sources_shown"] is True and err["message"] == svc.unavailable_message
    assert "dokumen rujukan" in err["message"]
    assert svc.llm.closed and svc._llm_sem._value == 4  # stream dihentikan, giliran LLM dikembalikan


def test_model_failure_before_answer_points_to_sources():
    svc = _svc([LLMError("habis", "Kuota layanan AI sedang penuh.", status=429)])
    evs = _run(svc)
    assert [e["type"] for e in evs] == ["meta", "error"]
    assert evs[-1]["sources_shown"] and evs[-1]["detail"] == "Kuota layanan AI sedang penuh."


def test_failure_mid_answer_keeps_normal_error():
    evs = _run(_svc([TOKEN, LLMError("putus", "Layanan AI sedang sangat sibuk.", status=503)]))
    assert [e["type"] for e in evs] == ["meta", "token", "error"]
    assert "sources_shown" not in evs[-1] and evs[-1]["message"] == "Layanan AI sedang sangat sibuk."


def test_queue_for_llm_turn_shows_wait_message():
    async def busy(svc):
        svc._llm_sem = asyncio.Semaphore(1)
        await svc._llm_sem.acquire()
        asyncio.get_running_loop().call_later(0.1, svc._llm_sem.release)

    evs = _run(_svc([TOKEN, STATS]), before=busy)
    assert [e["type"] for e in evs] == ["meta", "wait", "token", "done"]
    assert evs[1]["reason"] == "antre"


@pytest.mark.parametrize("key", ["wait_message", "unavailable_message"])
def test_messages_are_configured(key):
    assert len(getattr(RAGService(), key)) > 20
