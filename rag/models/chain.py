"""Rantai penyedia LLM: Gemini dulu, lalu penyedia cadangan (mis. Qwen) bila Gemini gagal atau macet.

Pindah penyedia hanya terjadi SEBELUM token pertama keluar:
- penyedia gagal (kuota habis, server sibuk, API key salah, model hilang, koneksi putus), atau
- penyedia belum mengeluarkan token setelah ``switch_after_s`` detik (mis. Gemini "high demand" yang
  menggantung, bukan langsung menolak).
Penyedia yang baru gagal ditaruh di belakang antrean selama ``cooldown_s`` agar pertanyaan berikutnya
tidak menunggu sia-sia. Penyedia tanpa API key dilewati tanpa pemberitahuan.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, AsyncIterator, Sequence

from .gemini import LLMError

log = logging.getLogger(__name__)


class LLMChain:
    def __init__(self, providers: Sequence[Any], *, switch_after_s: float = 15, cooldown_s: float = 60) -> None:
        self.providers = list(providers)
        self.switch_after_s = float(switch_after_s)
        self.cooldown_s = float(cooldown_s)
        self._cooling: dict[int, float] = {}

    # ---------------------------------------------------------------- info (untuk /api/health)
    @property
    def active(self) -> list[Any]:
        return [p for p in self.providers if p.configured]

    @property
    def configured(self) -> bool:
        return bool(self.active)

    @property
    def model(self) -> str | None:
        a = self.active
        return a[0].model if a else (self.providers[0].model if self.providers else None)

    @property
    def fallback_models(self) -> list[str]:
        a = self.active
        if not a:
            return []
        return list(a[0].fallback_models) + [m for p in a[1:] for m in p.models]

    async def aclose(self) -> None:
        for p in self.providers:
            await p.aclose()

    # ---------------------------------------------------------------- stream
    def _order(self) -> list[int]:
        now = time.monotonic()
        idx = [i for i, p in enumerate(self.providers) if p.configured]
        ready = [i for i in idx if self._cooling.get(i, 0) <= now]
        return ready + [i for i in idx if i not in ready]

    async def stream_chat(
        self, messages: list[dict[str, str]], *, max_tokens: int | None = None
    ) -> AsyncIterator[dict[str, Any]]:
        order = self._order()
        if not order:
            raise LLMError("tidak ada penyedia LLM yang dikonfigurasi",
                           "Server belum dikonfigurasi (API key layanan AI belum diisi).")
        last: LLMError | None = None
        for n, i in enumerate(order):
            p = self.providers[i]
            last_one = n + 1 == len(order)
            # Penyedia terakhir tidak dibatasi waktu di sini; batas token pertama diurus RAGService._generate.
            limit = None if last_one else self.switch_after_s
            loop = asyncio.get_running_loop()
            give_up = loop.time() + limit if limit else None
            agen = p.stream_chat(messages, max_tokens=max_tokens).__aiter__()
            emitted = False
            try:
                while True:
                    try:
                        if emitted or give_up is None:
                            ev = await agen.__anext__()
                        else:
                            ev = await asyncio.wait_for(agen.__anext__(), max(0.0, give_up - loop.time()))
                    except StopAsyncIteration:
                        self._cooling.pop(i, None)
                        return
                    if ev["type"] == "token":
                        emitted = True
                    yield ev
            except TimeoutError:
                last = LLMError(f"{p.describe()}: belum menjawab setelah {limit:.0f} s", status=504)
            except LLMError as exc:
                if emitted:  # jawaban sudah sebagian tampil: jangan ganti penyedia
                    raise
                last = exc
            finally:
                await agen.aclose()
            self._cooling[i] = time.monotonic() + self.cooldown_s
            if not last_one:
                nxt = self.providers[order[n + 1]]
                log.warning("%s gagal (%s); pindah ke penyedia cadangan %s", p.describe(), last, nxt.describe())
                yield {"type": "fallback", "model": nxt.model, "after": p.describe(), "status": last.status}
        assert last is not None
        raise last
