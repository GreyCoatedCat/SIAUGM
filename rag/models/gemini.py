"""Klien Google Gemini API (REST, streaming SSE) tanpa SDK tambahan.

Endpoint: POST {base_url}/models/{model}:streamGenerateContent?alt=sse
Event keluaran seragam:
    {"type": "token", "text": "..."}                                   (berulang)
    {"type": "stats", "model": ..., "prompt_tokens": ..., ...}         (sekali, di akhir)
    {"type": "fallback", "model": ..., "after": ..., "status": ...}    (saat pindah ke model cadangan)

Model cadangan (`fallback_models`): bila model utama gagal SEBELUM token pertama keluar
(kuota 429, server 5xx / "high demand", 404, timeout, putus koneksi), model berikutnya dicoba.
Model yang baru gagal dilewati selama `cooldown_s` agar permintaan berikutnya tidak menunggu sia-sia.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, AsyncIterator

import httpx

log = logging.getLogger(__name__)

# Status yang layak dicoba ulang dengan model lain (masalah sementara / model tidak tersedia).
_RETRYABLE = {404, 429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """Kegagalan memanggil LLM. `public` = pesan aman untuk ditampilkan ke pengguna."""

    def __init__(self, message: str, public: str | None = None, status: int | None = None) -> None:
        super().__init__(message)
        self.public = public or "Layanan AI sedang bermasalah. Coba lagi beberapa saat lagi."
        self.status = status


class GeminiClient:
    name = "gemini"

    def __init__(self, cfg: dict[str, Any], transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.model = str(cfg.get("model") or "gemini-flash-latest")
        fb = cfg.get("fallback_models") or []
        if isinstance(fb, str):
            fb = fb.split(",")
        self.fallback_models = [m for m in dict.fromkeys(str(x).strip() for x in fb) if m and m != self.model]
        self.api_key = str(cfg.get("api_key") or "")
        self.base_url = str(cfg.get("base_url") or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        self.temperature = float(cfg.get("temperature", 0.1))
        self.max_tokens = int(cfg.get("max_tokens", 2048))
        self.thinking_level = (cfg.get("thinking_level") or "").strip() or None
        self.timeout = float(cfg.get("timeout_s", 120))
        self.cooldown_s = float(cfg.get("cooldown_s", 60))
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._no_thinking: set[str] = set()      # model yang menolak thinkingLevel
        self._cooling: dict[str, float] = {}     # model -> waktu (monotonic) boleh dicoba lagi

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    @property
    def models(self) -> list[str]:
        return [self.model, *self.fallback_models]

    def describe(self) -> str:
        return f"{self.name}:{self.model}"

    def _order(self) -> list[str]:
        """Urutan model untuk permintaan ini: yang sedang 'cooldown' dipindah ke belakang."""
        now = time.monotonic()
        ready = [m for m in self.models if self._cooling.get(m, 0) <= now]
        cooling = [m for m in self.models if m not in ready]
        return ready + cooling

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout, connect=10.0), transport=self._transport
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    def _payload(self, messages: list[dict[str, str]], max_tokens: int | None, thinking: bool) -> dict[str, Any]:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        contents = [
            {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
            for m in messages
            if m["role"] != "system"
        ]
        gen: dict[str, Any] = {"temperature": self.temperature, "maxOutputTokens": max_tokens or self.max_tokens}
        if thinking and self.thinking_level:
            gen["thinkingConfig"] = {"thinkingLevel": self.thinking_level}
        body: dict[str, Any] = {"contents": contents, "generationConfig": gen}
        if system:
            body["systemInstruction"] = {"parts": [{"text": system}]}
        return body

    async def stream_chat(
        self, messages: list[dict[str, str]], *, max_tokens: int | None = None
    ) -> AsyncIterator[dict[str, Any]]:
        if not self.api_key:
            raise LLMError("GEMINI_API_KEY belum diset", "Server belum dikonfigurasi (API key Gemini belum diisi).")
        state = {"emitted": False}
        last: LLMError | None = None
        order = self._order()
        for i, model in enumerate(order):
            try:
                async for ev in self._stream_model(model, messages, max_tokens, state):
                    yield ev
                self._cooling.pop(model, None)
                return
            except LLMError as exc:
                # Token sudah terkirim ke pengguna, atau errornya bukan masalah sementara -> jangan ganti model.
                if state["emitted"] or exc.status not in _RETRYABLE:
                    raise
                last = exc
            except httpx.TransportError as exc:  # timeout / koneksi putus
                if state["emitted"]:
                    raise LLMError(f"Gemini putus di tengah jawaban: {exc!r}") from exc
                last = LLMError(f"Gemini {model}: {exc!r}", status=504)
            self._cooling[model] = time.monotonic() + self.cooldown_s
            log.warning("Model %s gagal (%s); mencoba model cadangan berikutnya", model, last)
            if i + 1 < len(order):
                yield {"type": "fallback", "model": order[i + 1], "after": model, "status": last.status}
        assert last is not None
        raise last

    async def _stream_model(
        self, model: str, messages: list[dict[str, str]], max_tokens: int | None, state: dict[str, bool]
    ) -> AsyncIterator[dict[str, Any]]:
        url = f"{self.base_url}/models/{model}:streamGenerateContent"
        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
        thinking = model not in self._no_thinking
        for _ in range(2):
            body = self._payload(messages, max_tokens, thinking)
            async with self._http().stream("POST", url, params={"alt": "sse"}, headers=headers, json=body) as resp:
                if resp.status_code != 200:
                    raw = (await resp.aread()).decode("utf-8", "replace")
                    msg = _error_message(raw)
                    # Model tertentu tidak mengenal thinkingLevel -> ulangi sekali tanpa thinkingConfig.
                    if resp.status_code == 400 and thinking and self.thinking_level and "think" in msg.lower():
                        log.warning("Model %s menolak thinkingLevel (%s); diulang tanpa thinkingConfig", model, msg)
                        thinking = False
                        self._no_thinking.add(model)
                        continue
                    raise _http_error(resp.status_code, msg)
                usage: dict[str, Any] = {}
                finish = None
                emitted = False
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if not data or data == "[DONE]":
                        continue
                    obj = json.loads(data)
                    if obj.get("error"):
                        raise _http_error(int(obj["error"].get("code") or 500), _error_message(data))
                    block = (obj.get("promptFeedback") or {}).get("blockReason")
                    if block:
                        raise LLMError(f"prompt diblokir: {block}", "Pertanyaan tidak dapat diproses oleh layanan AI.")
                    if obj.get("usageMetadata"):
                        usage = obj["usageMetadata"]
                    for cand in obj.get("candidates") or []:
                        finish = cand.get("finishReason") or finish
                        for part in (cand.get("content") or {}).get("parts") or []:
                            if part.get("thought"):
                                continue  # ringkasan "thinking" tidak ditampilkan
                            text = part.get("text")
                            if text:
                                emitted = state["emitted"] = True
                                yield {"type": "token", "text": text}
                if not emitted and finish in ("SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "RECITATION"):
                    raise LLMError(f"jawaban diblokir: {finish}", "Layanan AI menolak menyusun jawaban untuk pertanyaan ini.")
                yield {
                    "type": "stats",
                    "model": model,
                    "prompt_tokens": usage.get("promptTokenCount"),
                    "completion_tokens": usage.get("candidatesTokenCount"),
                    "thinking_tokens": usage.get("thoughtsTokenCount"),
                    "finish_reason": finish,
                }
                return

    async def health(self) -> dict[str, Any]:
        """Cek ringan: model ada & API key valid (tanpa memakai kuota generasi)."""
        if not self.api_key:
            return {"ok": False, "model": self.model, "detail": "GEMINI_API_KEY belum diset"}
        try:
            r = await self._http().get(
                f"{self.base_url}/models/{self.model}", headers={"x-goog-api-key": self.api_key}, timeout=10
            )
            if r.status_code == 200:
                return {"ok": True, "model": self.model}
            return {"ok": False, "model": self.model, "detail": f"HTTP {r.status_code}: {_error_message(r.text)}"}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "model": self.model, "detail": str(exc)}


def _error_message(raw: str) -> str:
    try:
        obj = json.loads(raw)
        if isinstance(obj, list) and obj:
            obj = obj[0]
        err = obj.get("error") or {}
        return f"{err.get('status') or ''} {err.get('message') or raw}".strip()[:500]
    except (ValueError, AttributeError):
        return raw[:500]


def _http_error(status: int, msg: str) -> LLMError:
    if status == 429:
        public = "Kuota layanan AI sedang penuh. Coba lagi dalam satu atau dua menit."
    elif status in (500, 502, 503, 504):
        public = "Layanan AI sedang sangat sibuk. Coba lagi beberapa saat lagi."
    elif status in (401, 403):
        public = "Server belum dikonfigurasi dengan benar (API key Gemini tidak valid)."
    elif status == 404:
        public = "Model AI yang dikonfigurasi tidak ditemukan. Admin perlu memeriksa GEMINI_MODEL."
    else:
        public = None
    return LLMError(f"Gemini HTTP {status}: {msg}", public, status)
