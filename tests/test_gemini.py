"""Klien Gemini: parsing stream SSE, bagian "thought" diabaikan, pemetaan error, fallback thinkingLevel."""

import asyncio
import json

import httpx

from rag.models.gemini import GeminiClient, LLMError

MSGS = [{"role": "system", "content": "sistem"}, {"role": "user", "content": "tanya"}]


def _sse(*objs) -> bytes:
    return b"".join(b"data: " + json.dumps(o).encode() + b"\r\n\r\n" for o in objs)


def _client(handler, **cfg) -> GeminiClient:
    return GeminiClient({"api_key": "k", "model": "m", **cfg}, transport=httpx.MockTransport(handler))


def _collect(client) -> list[dict]:
    async def run():
        out = [ev async for ev in client.stream_chat(MSGS)]
        await client.aclose()
        return out

    return asyncio.run(run())


def test_stream_tokens_and_stats():
    seen = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["url"], seen["body"], seen["key"] = str(req.url), json.loads(req.content), req.headers["x-goog-api-key"]
        return httpx.Response(200, content=_sse(
            {"candidates": [{"content": {"parts": [{"text": "rahasia", "thought": True}]}}]},
            {"candidates": [{"content": {"parts": [{"text": "Halo "}]}}]},
            {"candidates": [{"content": {"parts": [{"text": "dunia [1]"}]}, "finishReason": "STOP"}],
             "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 3}},
        ))

    evs = _collect(_client(handler, thinking_level="low"))
    assert "".join(e["text"] for e in evs if e["type"] == "token") == "Halo dunia [1]"
    assert evs[-1] == {"type": "stats", "model": "m", "prompt_tokens": 10, "completion_tokens": 3,
                       "thinking_tokens": None, "finish_reason": "STOP"}
    assert seen["url"].endswith("/models/m:streamGenerateContent?alt=sse")
    assert seen["key"] == "k"
    assert seen["body"]["systemInstruction"]["parts"][0]["text"] == "sistem"
    assert seen["body"]["contents"] == [{"role": "user", "parts": [{"text": "tanya"}]}]
    assert seen["body"]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}


def test_quota_error_is_friendly():
    def handler(req):
        return httpx.Response(429, json={"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}})

    try:
        _collect(_client(handler))
    except LLMError as exc:
        assert exc.status == 429 and "Kuota" in exc.public
    else:
        raise AssertionError("harus gagal")


def test_thinking_fallback():
    calls = []

    def handler(req):
        body = json.loads(req.content)
        calls.append("thinkingConfig" in body["generationConfig"])
        if calls[-1]:
            return httpx.Response(400, json={"error": {"message": "Thinking level is not supported for this model."}})
        return httpx.Response(200, content=_sse({"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}))

    evs = _collect(_client(handler, thinking_level="low"))
    assert calls == [True, False]
    assert evs[0] == {"type": "token", "text": "ok"}


def _model_of(req: httpx.Request) -> str:
    return req.url.path.rsplit("/", 1)[-1].split(":")[0]


def test_fallback_on_overload_then_cooldown():
    calls = []

    def handler(req):
        m = _model_of(req)
        calls.append(m)
        if m == "utama":
            return httpx.Response(503, json={"error": {"code": 503, "status": "UNAVAILABLE",
                                                       "message": "high demand"}})
        return httpx.Response(200, content=_sse({"candidates": [{"content": {"parts": [{"text": m}]}}]}))

    c = _client(handler, model="utama", fallback_models=["cadangan", "utama", ""], cooldown_s=60)
    assert c.models == ["utama", "cadangan"]

    async def run():
        a = [ev async for ev in c.stream_chat(MSGS)]
        b = [ev async for ev in c.stream_chat(MSGS)]   # utama sedang cooldown -> langsung cadangan
        await c.aclose()
        return a, b

    a, b = asyncio.run(run())
    assert a[0] == {"type": "fallback", "model": "cadangan", "after": "utama", "status": 503}
    assert a[1] == {"type": "token", "text": "cadangan"} and a[-1]["model"] == "cadangan"
    assert b[0]["type"] == "token" and b[-1]["model"] == "cadangan"
    assert calls == ["utama", "cadangan", "cadangan"]


def test_no_fallback_for_bad_key_or_after_tokens():
    calls = []

    def bad_key(req):
        calls.append(_model_of(req))
        return httpx.Response(403, json={"error": {"code": 403, "message": "API key not valid"}})

    try:
        _collect(_client(bad_key, model="utama", fallback_models=["cadangan"]))
    except LLMError as exc:
        assert exc.status == 403
    else:
        raise AssertionError("harus gagal")
    assert calls == ["utama"]

    def mid_stream(req):
        calls.append(_model_of(req))
        return httpx.Response(200, content=_sse(
            {"candidates": [{"content": {"parts": [{"text": "sebagian"}]}}]},
            {"error": {"code": 503, "message": "overloaded"}},
        ))

    calls.clear()
    try:
        _collect(_client(mid_stream, model="utama", fallback_models=["cadangan"]))
    except LLMError as exc:
        assert exc.status == 503
    else:
        raise AssertionError("harus gagal")
    assert calls == ["utama"]   # jawaban sudah mulai tampil -> tidak diulang dengan model lain


def test_all_models_fail_gives_friendly_error():
    def handler(req):
        if _model_of(req) == "utama":
            raise httpx.ConnectTimeout("lambat", request=req)
        return httpx.Response(503, json={"error": {"code": 503, "message": "high demand"}})

    try:
        _collect(_client(handler, model="utama", fallback_models=["cadangan"]))
    except LLMError as exc:
        assert exc.status == 503 and "sibuk" in exc.public
    else:
        raise AssertionError("harus gagal")


def test_missing_key():
    c = GeminiClient({"api_key": ""})
    assert not c.configured
    try:
        _collect(c)
    except LLMError as exc:
        assert "API key" in exc.public
    else:
        raise AssertionError("harus gagal")
