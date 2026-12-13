"""Penyedia cadangan Gemini: klien berformat OpenAI (Qwen) dan rantai Gemini -> Qwen. Semua lewat server palsu."""

import asyncio
import copy
import json
import time

import httpx
import pytest

from rag.config import ROOT, load_config
from rag.models import build_llm
from rag.models.chain import LLMChain
from rag.models.gemini import GeminiClient, LLMError
from rag.models.openai_compat import OpenAICompatClient

MSGS = [{"role": "system", "content": "sistem"}, {"role": "user", "content": "tanya"}]


def _sse(*objs) -> bytes:
    return b"".join(b"data: " + (o if isinstance(o, bytes) else json.dumps(o).encode()) + b"\n\n" for o in objs)


def _qwen_ok(text="Dua bulan [1]."):
    return _sse(
        {"choices": [{"delta": {"reasoning_content": "pikiran rahasia"}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": text[:4]}, "finish_reason": None}]},
        {"choices": [{"delta": {"content": text[4:]}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 12, "completion_tokens": 5,
                                  "completion_tokens_details": {"reasoning_tokens": 0}}},
        b"[DONE]",
    )


def _qwen(handler, **cfg) -> OpenAICompatClient:
    base = {"label": "qwen", "api_key": "q", "model": "qwen-x", "base_url": "https://q.example/v1", "enable_thinking": False}
    return OpenAICompatClient({**base, **cfg}, transport=httpx.MockTransport(handler))


def _gemini(handler, **cfg) -> GeminiClient:
    return GeminiClient({"api_key": "g", "model": "g1", "fallback_models": ["g2"], **cfg},
                        transport=httpx.MockTransport(handler))


def _collect(client) -> list[dict]:
    async def run():
        try:
            return [ev async for ev in client.stream_chat(MSGS)]
        finally:
            await client.aclose()

    return asyncio.run(run())


def _text(evs) -> str:
    return "".join(e["text"] for e in evs if e["type"] == "token")


# ---------------------------------------------------------------- klien format OpenAI
def test_openai_compat_stream():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen.update(url=str(req.url), body=json.loads(req.content), auth=req.headers["authorization"])
        return httpx.Response(200, content=_qwen_ok())

    evs = _collect(_qwen(handler))
    assert _text(evs) == "Dua bulan [1]."                      # reasoning_content tidak ditampilkan
    assert evs[-1] == {"type": "stats", "model": "qwen-x", "prompt_tokens": 12, "completion_tokens": 5,
                       "thinking_tokens": 0, "finish_reason": "stop"}
    assert seen["url"] == "https://q.example/v1/chat/completions" and seen["auth"] == "Bearer q"
    b = seen["body"]
    assert b["model"] == "qwen-x" and b["stream"] is True and b["stream_options"] == {"include_usage": True}
    assert b["enable_thinking"] is False and b["messages"] == MSGS


def test_thinking_param_rejected_is_retried_without_it():
    bodies = []

    def handler(req):
        body = json.loads(req.content)
        bodies.append(body)
        if "enable_thinking" in body:
            return httpx.Response(400, json={"error": {"code": "invalid_parameter",
                                                       "message": "enable_thinking only support true"}})
        return httpx.Response(200, content=_qwen_ok())

    client = _qwen(handler)
    assert _text(_collect(client)) == "Dua bulan [1]."
    assert ["enable_thinking" in b for b in bodies] == [True, False]
    _collect(client)                                            # diingat: tidak dicoba lagi
    assert ["enable_thinking" in b for b in bodies] == [True, False, False]


def test_gateway_rejecting_stream_options_is_retried_without_it():
    bodies = []

    def handler(req):
        body = json.loads(req.content)
        bodies.append(body)
        if "stream_options" in body:
            return httpx.Response(400, json={"error": {"message": "Unrecognized request argument: stream_options"}})
        return httpx.Response(200, content=_qwen_ok())

    evs = _collect(_qwen(handler))
    assert _text(evs) == "Dua bulan [1]." and [("stream_options" in b) for b in bodies] == [True, False]
    assert bodies[-1]["enable_thinking"] is False               # parameter lain tetap dikirim


def test_think_block_inside_content_is_hidden():
    stream = _sse(
        {"choices": [{"delta": {"content": "<thi"}}]},
        {"choices": [{"delta": {"content": "nk>Pengguna bertanya soal cuti, cek [1]...</th"}}]},
        {"choices": [{"delta": {"content": "ink>\n\nCuti paling lama "}}]},
        {"choices": [{"delta": {"content": "dua semester [1]."}, "finish_reason": "stop"}]},
        b"[DONE]",
    )
    evs = _collect(_qwen(lambda req: httpx.Response(200, content=stream)))
    assert _text(evs) == "Cuti paling lama dua semester [1]."
    plain = _collect(_qwen(lambda req: httpx.Response(200, content=_sse(
        {"choices": [{"delta": {"content": "<b>Penting</b>: cuti [1]."}, "finish_reason": "stop"}]}))))
    assert _text(plain) == "<b>Penting</b>: cuti [1]."          # tag lain tidak disentuh


@pytest.mark.parametrize("status,public", [(503, "sibuk"), (429, "Kuota"), (401, "API key layanan AI tidak valid"),
                                           (402, "tidak tersedia")])
def test_openai_compat_errors_are_friendly(status, public):
    with pytest.raises(LLMError) as err:
        _collect(_qwen(lambda req: httpx.Response(status, json={"error": {"message": "x"}})))
    assert err.value.status == status and public in err.value.public


# ---------------------------------------------------------------- rantai Gemini -> Qwen
def test_falls_back_to_qwen_when_gemini_is_overloaded_then_skips_it():
    calls = {"g": 0, "q": 0}

    def gem(req):
        calls["g"] += 1
        return httpx.Response(503, json={"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}})

    def qw(req):
        calls["q"] += 1
        return httpx.Response(200, content=_qwen_ok())

    chain = LLMChain([_gemini(gem), _qwen(qw)], switch_after_s=5, cooldown_s=60)
    evs = _collect(chain)
    assert _text(evs) == "Dua bulan [1]." and evs[-1]["model"] == "qwen-x"
    fallbacks = [e for e in evs if e["type"] == "fallback"]
    assert [f["model"] for f in fallbacks] == ["g2", "qwen-x"]  # g1 -> g2 (di dalam Gemini), lalu -> Qwen
    assert calls == {"g": 2, "q": 1}
    evs = _collect(chain)                                       # Gemini sedang cooldown: Qwen langsung
    assert calls == {"g": 2, "q": 2} and not [e for e in evs if e["type"] == "fallback"]


def test_switches_when_gemini_hangs():
    async def gem(req):
        await asyncio.sleep(5)
        return httpx.Response(200, content=b"")

    chain = LLMChain([_gemini(gem, fallback_models=[]), _qwen(lambda req: httpx.Response(200, content=_qwen_ok()))],
                     switch_after_s=0.2)
    t = time.perf_counter()
    evs = _collect(chain)
    assert time.perf_counter() - t < 2
    assert _text(evs) == "Dua bulan [1]." and [e["type"] for e in evs][0] == "fallback"


def test_qwen_alone_when_gemini_has_no_key():
    chain = LLMChain([_gemini(lambda r: pytest.fail("Gemini tanpa key tidak boleh dipanggil"), api_key=""),
                      _qwen(lambda req: httpx.Response(200, content=_qwen_ok()))])
    evs = _collect(chain)
    assert _text(evs) == "Dua bulan [1]." and all(e["type"] != "fallback" for e in evs)
    assert chain.model == "qwen-x" and chain.configured


def test_no_switch_after_answer_started():
    def gem(req):
        return httpx.Response(200, content=_sse({"candidates": [{"content": {"parts": [{"text": "Sebagian "}]}}]},
                                                {"error": {"code": 500, "message": "putus"}}))

    chain = LLMChain([_gemini(gem, fallback_models=[]),
                      _qwen(lambda r: pytest.fail("Qwen tidak boleh dipanggil setelah jawaban tampil"))])
    with pytest.raises(LLMError):
        _collect(chain)


def test_nothing_configured():
    chain = LLMChain([_gemini(lambda r: None, api_key=""), _qwen(lambda r: None, api_key="")])
    assert not chain.configured
    with pytest.raises(LLMError) as err:
        _collect(chain)
    assert "belum dikonfigurasi" in err.value.public


def test_config_reads_helipod_key(monkeypatch, tmp_path):
    monkeypatch.setenv("HELIPOD_AI_KEY", "kunci-uji")
    monkeypatch.setenv("QWEN_MODEL", "qwen-flash")
    p = tmp_path / "config.yaml"                                # path lain = tidak memakai cache load_config
    p.write_text((ROOT / "config.yaml").read_text(encoding="utf-8"), encoding="utf-8")
    cfg = copy.deepcopy(load_config(p))
    q = cfg["models"]["llm_cadangan"]
    assert q["api_key"] == "kunci-uji" and q["model"] == "qwen-flash"
    assert q["base_url"] == "https://ai.helipod.io/v1" and q["enable_thinking"] is False
    cfg["models"]["llm"]["api_key"] = ""
    chain = build_llm(cfg["models"])
    assert [p.name for p in chain.active] == ["qwen"] and chain.model == "qwen-flash"
