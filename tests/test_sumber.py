"""Penampil sumber: berkas aman, render halaman, dan lokasi sorotan chunk di PDF asli."""

from rag.config import load_config
from rag.store import KnowledgeBase
from rag import sumber


def _kb() -> KnowledgeBase:
    cfg = load_config()
    return KnowledgeBase(cfg["paths"]["kb_dir"], cfg["kb"]["default_collection"])


def test_file_of_rejects_traversal():
    kb = _kb()
    assert kb.file_of("../kb.sqlite") is None
    assert kb.file_of("/etc/passwd") is None
    assert kb.file_of(None) is None


def test_every_document_has_its_original_file():
    kb = _kb()
    for d in kb.list_documents():
        assert kb.file_of(d["file_path"]) is not None, d["title"]
        if d["source_type"] == "pdf":
            assert sumber.is_pdf(kb.file_of(d["file_path"])), d["title"]


def test_pdf_chunks_are_located():
    kb = _kb()
    conn = kb._conn()
    rows = conn.execute(
        "SELECT c.id FROM chunks c JOIN documents d ON d.id = c.doc_id WHERE d.source_type = 'pdf'"
        " ORDER BY c.id LIMIT 400"
    ).fetchall()
    found = 0
    for (cid,) in rows[::10]:
        row = kb.get_chunk(cid)
        path = kb.file_of(row["file_path"])
        boxes = sumber.chunk_boxes(path, cid, row["text"], row["page_start"], row["page_end"], sumber.page_count(path))
        assert set(boxes) <= set(range(row["page_start"], row["page_end"] + 1))
        for bs in boxes.values():
            for x0, y0, x1, y1 in bs:
                assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
        found += bool(boxes)
    assert found == len(rows[::10])


def test_render_page_png():
    kb = _kb()
    doc = next(d for d in kb.list_documents() if d["source_type"] == "pdf")
    png = sumber.render_page(kb.file_of(doc["file_path"]), 1, 400)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"


def test_page_ratios_for_scrolling_viewer(tmp_path):
    import pymupdf as _fitz

    from rag.sumber import page_ratios

    doc = _fitz.open()
    doc.new_page(width=595, height=842)    # A4 tegak
    doc.new_page(width=842, height=595)    # A4 mendatar (tabel kurikulum)
    p = tmp_path / "campur.pdf"
    doc.save(str(p))
    assert page_ratios(p) == [round(842 / 595, 4), round(595 / 842, 4)]
