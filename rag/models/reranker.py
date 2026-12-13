"""Cross-encoder reranker (Hugging Face Transformers)."""

from __future__ import annotations

import logging
import time
from typing import Sequence

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .worker import InferenceWorker

log = logging.getLogger(__name__)


class Reranker:
    """Menilai relevansi pasangan (pertanyaan, passage) -> probabilitas 0..1."""

    def __init__(self, name: str, device: str = "cpu", max_length: int = 512, batch_size: int = 16) -> None:
        self.name = name
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        t = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
        self._worker = InferenceWorker("reranker")
        log.info("Reranker %s (%s) dimuat dalam %.1fs", name, device, time.perf_counter() - t)

    def score(self, query: str, passages: Sequence[str]) -> np.ndarray:
        if not passages:
            return np.empty(0, dtype=np.float32)
        return self._worker.run(self._score, query, list(passages))

    @torch.inference_mode()
    def _score(self, query: str, passages: list[str]) -> np.ndarray:
        n = len(passages)
        order = sorted(range(n), key=lambda i: len(passages[i]), reverse=True)
        out = np.empty(n, dtype=np.float32)
        for s in range(0, n, self.batch_size):
            idx = order[s : s + self.batch_size]
            enc = self.tokenizer(
                [query] * len(idx),
                [passages[j] for j in idx],
                padding=True,
                truncation="only_second",
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            logits = self.model(**enc).logits.float()
            if logits.shape[-1] == 1:
                prob = torch.sigmoid(logits[:, 0])
            else:  # model 2 kelas: ambil probabilitas kelas "relevan"
                prob = torch.softmax(logits, dim=-1)[:, -1]
            out[idx] = prob.cpu().numpy()
        return out
