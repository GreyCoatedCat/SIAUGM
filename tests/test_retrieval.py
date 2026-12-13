"""Retrieval end-to-end (memuat model embedding + reranker; tanpa memanggil Gemini)."""

import pytest

from rag.service import RAGService


@pytest.fixture(scope="module")
def svc():
    return RAGService()


def test_relevant_question_has_context(svc):
    ctx = svc.select_context(svc.retrieve("Kapan semester gasal 2026/2027 dimulai?"))
    assert ctx and any("Kalender" in h["title"] for h in ctx)


def test_out_of_scope_question_is_refused_without_llm(svc):
    assert svc.select_context(svc.retrieve("Siapa presiden Amerika Serikat?")) == []
