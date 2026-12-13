"""Model embedding (Hugging Face Transformers, PyTorch) — berjalan baik di CPU."""

from __future__ import annotations

import logging
import time
from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from .worker import InferenceWorker

log = logging.getLogger(__name__)


class Embedder:
    """Encoder teks -> vektor ter-normalisasi L2 (cosine similarity = dot product)."""

    def __init__(
        self,
        name: str,
        device: str = "cpu",
        max_length: int = 512,
        pooling: str = "mean",
        query_prefix: str = "",
        passage_prefix: str = "",
    ) -> None:
        self.name = name
        self.device = device
        self.max_length = max_length
        self.pooling = pooling
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        t = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).to(device).eval()
        self.dim = int(self.model.config.hidden_size)
        self._worker = InferenceWorker("embedder")  # satu thread inferensi: tokenizer HF tidak thread-safe
        log.info("Embedder %s (%s) dimuat dalam %.1fs", name, device, time.perf_counter() - t)

    @torch.inference_mode()
    def _forward(self, texts: list[str]) -> np.ndarray:
        enc = self.tokenizer(texts, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt")
        enc = {k: v.to(self.device) for k, v in enc.items()}
        hidden = self.model(**enc).last_hidden_state.float()
        if self.pooling == "cls":
            emb = hidden[:, 0]
        else:
            mask = enc["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            emb = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return F.normalize(emb, dim=-1).cpu().numpy()

    def encode(self, texts: Sequence[str], *, batch_size: int = 32, is_query: bool = False) -> np.ndarray:
        prefix = self.query_prefix if is_query else self.passage_prefix
        items = [prefix + t for t in texts]
        out = np.empty((len(items), self.dim), dtype=np.float32)
        if not items:
            return out
        # urutkan menurut panjang agar padding per batch minimal
        order = sorted(range(len(items)), key=lambda i: len(items[i]), reverse=True)
        bs = max(1, int(batch_size))

        def run() -> np.ndarray:
            for s in range(0, len(order), bs):
                idx = order[s : s + bs]
                out[idx] = self._forward([items[i] for i in idx])
            return out

        return self._worker.run(run)

    def encode_query(self, text: str) -> np.ndarray:
        return self.encode([text], batch_size=1, is_query=True)[0]
