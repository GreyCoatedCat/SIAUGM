"""Klien LLM berformat API OpenAI (Chat Completions, streaming SSE) tanpa SDK tambahan.

Dipakai untuk penyedia cadangan Gemini, mis. Qwen lewat gateway Helipod (bayar Rupiah):
    base_url = https://ai.helipod.io/v1
atau langsung ke Alibaba Cloud Model Studio:
    base_url = https://dashscope-intl.aliyuncs.com/compatible-mode/v1   (region Singapura)
Penyedia lain yang berformat sama (DeepSeek, Groq, OpenRouter, ...) cukup diganti base_url & model.

Event keluaran sama dengan GeminiClient:
    {"type": "token", "text": "..."}                               (berulang)
    {"type": "stats", "model": ..., "prompt_tokens": ..., ...}     (sekali, di akhir)

Model Qwen3.x menyalakan mode "thinking" secara default; ``enable_thinking: false`` dikirim agar jawaban
lebih cepat mulai. Parameter tambahan (``enable_thinking``, ``stream_options``) belum tentu diterima
gateway: bila ditolak (HTTP 400 yang menyebut namanya), permintaan diulang tanpanya dan hal itu diingat.
Teks "thinking" tidak pernah ditampilkan, baik yang dikirim terpisah (``reasoning_content``/``reasoning``)
maupun yang diselipkan di awal jawaban dalam tag ``<think>...</think>``.
"""

from __future__ import annotations

import json
import logging
from typing import Any, AsyncIterator

import httpx

from .gemini import LLMError

log = logging.getLogger(__name__)


class OpenAICompatClient:
    def __init__(self, cfg: dict[str, Any], transport: httpx.AsyncBaseTransport | None = None) -> None:
        self.name = str(cfg.get("label") or "openai").strip()
        self.model = str(cfg.get("model") or "").strip()
        self.fallback_models: list[str] = []
        self.api_key = str(cfg.get("api_key") or "")
        self.base_url = str(cfg.get("base_url") or "").rstrip("/")
        self.temperature = float(cfg.get("temperature", 0.1))
        self.max_tokens = int(cfg.get("max_tokens", 2048))
        et = cfg.get("enable_thinking")
        self.enable_thinking: bool | None = None if et is None or et == "" else bool(et)
        self.timeout = float(cfg.get("timeout_s", 120))
        self._transport = transport
        self._client: httpx.AsyncClient | None = None
        self._dropped: set[str] = set()   # parameter tambahan yang ditolak penyedia

    @property
    def configured(self) -> bool:
        return bool(self.api_key and self.base_url and self.model)

    @property
    def models(self) -> list[str]:
        return [self.model]

    def describe(self) -> str:
        return f"{self.name}:{self.model}"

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

    def _payload(self, messages: list[dict[str, str]], max_tokens: int | None) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m["role"], "content": m["content"]} for m in messages],
            "stream": True,
            "temperature": self.temperature,
            "max_tokens": max_tokens or self.max_tokens,
        }
        if "stream_options" not in self._dropped:
            body["stream_options"] = {"include_usage": True}
        if self.enable_thinking is not None and "enable_thinking" not in self._dropped:
            body["enable_thinking"] = self.enable_thinking
        return body

    async def stream_chat(
        self, messages: list[dict[str, str]], *, max_tokens: int | None = None
    ) -> AsyncIterator[dict[str, Any]]:
        if not self.configured:
            raise LLMError(f"{self.name}: API key/model belum diset",
                           "Server belum dikonfigurasi (API key layanan AI belum diisi).")
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        for _ in range(3):
            body = self._payload(messages, max_tokens)
            try:
                async with self._http().stream("POST", url, headers=headers, json=body) as resp:
                    if resp.status_code != 200:
                        msg = _error_message((await resp.aread()).decode("utf-8", "replace"))
                        low = msg.lower()
                        rejected = [k for k, hints in _OPTIONAL.items() if k in body and any(h in low for h in hints)]
                        if resp.status_code == 400 and rejected:
                            log.warning("%s menolak %s (%s); diulang tanpa parameter itu", self.name, rejected, msg)
                            self._dropped.update(rejected)
                            continue
                        raise _http_error(self.name, resp.status_code, msg)
                    async for ev in self._read(resp):
                        yield ev
                    return
            except httpx.TransportError as exc:  # timeout / koneksi putus
                raise LLMError(f"{self.name} {self.model}: {exc!r}", status=504) from exc

    async def _read(self, resp: httpx.Response) -> AsyncIterator[dict[str, Any]]:
        usage: dict[str, Any] = {}
        finish = None
        emitted = False
        think = _ThinkFilter()
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if not data or data == "[DONE]":
                continue
            obj = json.loads(data)
            if obj.get("error"):
                err = obj["error"]
                raise _http_error(self.name, int(err.get("code") or 500) if str(err.get("code", "")).isdigit() else 500,
                                  _error_message(data))
            if obj.get("usage"):
                usage = obj["usage"]
            for choice in obj.get("choices") or []:
                finish = choice.get("finish_reason") or finish
                text = think.feed((choice.get("delta") or {}).get("content") or "")  # reasoning* diabaikan
                if text:
                    emitted = True
                    yield {"type": "token", "text": text}
        rest = think.flush()
        if rest:
            emitted = True
            yield {"type": "token", "text": rest}
        if not emitted and finish == "content_filter":
            raise LLMError(f"{self.name}: jawaban diblokir (content_filter)",
                           "Layanan AI menolak menyusun jawaban untuk pertanyaan ini.")
        details = usage.get("completion_tokens_details") or {}
        yield {
            "type": "stats",
            "model": self.model,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "thinking_tokens": details.get("reasoning_tokens"),
            "finish_reason": finish,
        }

    async def health(self) -> dict[str, Any]:
        if not self.configured:
            return {"ok": False, "model": self.model, "detail": "API key belum diset"}
        try:
            r = await self._http().get(f"{self.base_url}/models", headers={"Authorization": f"Bearer {self.api_key}"},
                                       timeout=10)
            return {"ok": r.status_code == 200, "model": self.model,
                    **({} if r.status_code == 200 else {"detail": f"HTTP {r.status_code}"})}
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "model": self.model, "detail": str(exc)}


# Parameter tambahan yang boleh dibuang bila penyedia menolaknya -> kata kunci di pesan error 400.
_OPTIONAL = {"enable_thinking": ("enable_thinking", "thinking"), "stream_options": ("stream_options", "include_usage")}


class _ThinkFilter:
    """Membuang blok <think>...</think> di AWAL jawaban (sebagian gateway menyelipkan "pikiran" model di sana).

    Teks ditahan hanya selama belum pasti apakah jawaban diawali <think>; setelah itu diteruskan apa adanya.
    """

    OPEN, CLOSE = "<think>", "</think>"

    def __init__(self) -> None:
        self.buf = ""
        self.state = "awal"   # awal -> (dalam ->) lepas

    def feed(self, text: str) -> str:
        if self.state == "lepas":
            return text
        self.buf += text
        if self.state == "awal":
            head = self.buf.lstrip()
            if not head or (len(head) < len(self.OPEN) and self.OPEN.startswith(head)):
                return ""  # belum cukup untuk memutuskan
            if not head.startswith(self.OPEN):
                self.state, out, self.buf = "lepas", self.buf, ""
                return out
            self.state, self.buf = "dalam", head[len(self.OPEN):]
        end = self.buf.find(self.CLOSE)
        if end < 0:
            self.buf = self.buf[-len(self.CLOSE):]  # simpan ekor untuk tag penutup yang terpotong
            return ""
        self.state, out, self.buf = "lepas", self.buf[end + len(self.CLOSE):].lstrip(), ""
        return out

    def flush(self) -> str:
        out = self.buf if self.state == "awal" else ""
        self.buf = ""
        return out


def _error_message(raw: str) -> str:
    try:
        obj = json.loads(raw)
        err = obj.get("error") or obj
        return f"{err.get('code') or ''} {err.get('message') or raw}".strip()[:500]
    except (ValueError, AttributeError):
        return raw[:500]


def _http_error(name: str, status: int, msg: str) -> LLMError:
    if status == 429:
        public = "Kuota layanan AI sedang penuh. Coba lagi dalam satu atau dua menit."
    elif status in (500, 502, 503, 504):
        public = "Layanan AI sedang sangat sibuk. Coba lagi beberapa saat lagi."
    elif status in (401, 403):
        public = "Server belum dikonfigurasi dengan benar (API key layanan AI tidak valid)."
    elif status == 402:  # saldo/kredit penyedia habis (mis. saldo AI Helipod)
        public = "Layanan AI sedang tidak tersedia. Coba lagi nanti."
        log.error("%s: saldo/kredit habis (HTTP 402) — isi ulang saldo agar penyedia ini bisa dipakai", name)
    elif status == 404:
        public = "Model AI yang dikonfigurasi tidak ditemukan."
    elif status == 400 and "inspection" in msg.lower():  # Qwen: pemeriksaan konten menolak
        public = "Layanan AI menolak menyusun jawaban untuk pertanyaan ini."
    else:
        public = None
    return LLMError(f"{name} HTTP {status}: {msg}", public, status)
