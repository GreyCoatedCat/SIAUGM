"""Knowledge base per fakultas: daftar fakultas, nama koleksi bersarang, dan pencarian lintas koleksi."""

import copy

import pytest

from rag.config import ROOT, load_config
from rag.fakultas import collection_of, load_registry, slug_of
from rag.ingest import ingest_bytes
from rag.prompts import format_context
from rag.service import RAGService
from rag.store import KnowledgeBase, valid_collection_name


def test_registry_follows_ugm_program_list():
    reg = load_registry(ROOT / "data" / "fakultas.yaml")
    assert len(reg) == 19
    assert len({f["slug"] for f in reg}) == 19
    # admissions.ugm.ac.id 2025/2026: 71 Sarjana + 22 Sarjana Terapan; + 1 Magister Terapan di Sekolah Vokasi
    assert sum(len(f["prodi"]) for f in reg) == 71 + 23
    teknik = next(f for f in reg if f["slug"] == "teknik")
    assert teknik["nama"] == "Teknik" and {"slug": "teknik-elektro", "nama": "Teknik Elektro"} in teknik["prodi"]
    assert teknik["label"] == "Fakultas Teknik"
    sv = next(f for f in reg if f["slug"] == "sekolah-vokasi")
    assert sv["label"] == "Sekolah Vokasi" and "Teknologi Rekayasa Perangkat Lunak" in [p["nama"] for p in sv["prodi"]]


@pytest.mark.parametrize("name,ok", [
    ("ugm", True), ("fakultas/teknik", True), ("fakultas/ekonomika-dan-bisnis", True),
    ("prodi/mipa/ilmu-komputer", True),  # koleksi prodi; dua '/' paling banyak
    ("fakultas/../ugm", False), ("../ugm", False), ("prodi/mipa/ilmu-komputer/x", False), ("/ugm", False),
    ("fakultas/", False), ("ugm\n", False), ("Fakultas/Teknik", False), ("prodi/mipa/../x", False),
])
def test_collection_names(name, ok):
    assert valid_collection_name(name) is ok


def test_every_faculty_has_its_own_folder():
    svc = RAGService()
    names = KnowledgeBase.list_names(svc.kb_root)
    for f in svc.fakultas:
        assert collection_of(f["slug"]) in names
        assert (svc.kb_root / "fakultas" / f["slug"] / "collection.json").exists()
    assert svc.scope("teknik") == ["ugm", "fakultas/teknik"] + svc.prodi_collections("teknik")
    assert len(svc.scope()) == 1 + len(svc.fakultas) + len(svc.prodi_collections())
    assert svc.kb_label("fakultas/mipa") == "Fakultas Matematika dan Ilmu Pengetahuan Alam"
    assert svc.kb_label("ugm") is None
    assert svc.is_public_collection("fakultas/teknik") and not svc.is_public_collection("fakultas/tidak-ada")
    with pytest.raises(ValueError):
        svc.scope("tidak-ada")
    assert slug_of("fakultas/teknik") == "teknik" and slug_of("ugm") is None


UGM_DOC = """Peraturan Akademik Universitas

Mahasiswa program sarjana wajib menempuh Kuliah Kerja Nyata sebagai mata kuliah wajib universitas.
Pelaksanaan KKN diatur oleh Direktorat Pengabdian kepada Masyarakat dan berlaku untuk seluruh fakultas.
Mahasiswa mendaftar KKN melalui portal Simaster setelah menempuh paling sedikit 100 SKS.
"""
FT_DOC = """Panduan Akademik Fakultas Teknik

Mahasiswa Fakultas Teknik wajib menempuh kerja praktik di industri selama paling sedikit dua bulan.
Laporan kerja praktik diseminarkan di departemen dan dinilai oleh dosen pembimbing kerja praktik.
Pendaftaran kerja praktik dilakukan melalui sistem akademik fakultas setelah menempuh 90 SKS.
"""


@pytest.fixture(scope="module")
def multi(tmp_path_factory):
    """Layanan dengan KB sementara: satu dokumen universitas + satu dokumen Fakultas Teknik."""
    tmp = tmp_path_factory.mktemp("kbmulti")
    (tmp / "fakultas.yaml").write_text(
        "fakultas:\n  - {slug: teknik, nama: Teknik, prodi: [Teknik Elektro]}\n"
        "  - {slug: hukum, nama: Hukum, prodi: [Ilmu Hukum]}\n", encoding="utf-8")
    cfg = copy.deepcopy(load_config())
    cfg["paths"]["kb_dir"] = str(tmp / "kb")
    cfg["paths"]["fakultas"] = str(tmp / "fakultas.yaml")
    svc = RAGService(cfg)
    for name, text, fn in [("ugm", UGM_DOC, "kkn.txt"), ("fakultas/teknik", FT_DOC, "kp.txt")]:
        res = ingest_bytes(svc.kb(name), text.encode(), fn, chunk_cfg={**svc.chunk_cfg, "min_words": 5})
        assert res["status"] == "ok"
        svc.rebuild(name)
    return svc


def test_faculty_documents_are_found_only_in_their_scope(multi):
    q = "Berapa SKS minimal untuk mendaftar kerja praktik di Fakultas Teknik?"
    in_ft = multi.retrieve(q, multi.scope("teknik"))
    assert in_ft[0]["kb"] == "fakultas/teknik" and in_ft[0]["kb_label"] == "Fakultas Teknik"
    assert {h["kb"] for h in in_ft} == {"ugm", "fakultas/teknik"}
    assert multi.retrieve(q, multi.scope())[0]["kb"] == "fakultas/teknik"  # semua fakultas
    assert {h["kb"] for h in multi.retrieve(q, multi.scope("hukum"))} == {"ugm"}  # KB hukum kosong: dilewati
    assert {h["kb"] for h in multi.retrieve(q)} == {"ugm"}  # default: koleksi universitas saja


def test_faculty_label_reaches_prompt_and_sources(multi):
    hits = multi.retrieve("kerja praktik Fakultas Teknik", multi.scope("teknik"))
    ft = next(h for h in hits if h["kb"] == "fakultas/teknik")
    assert "(Fakultas Teknik)" in format_context([ft])
    view = multi.source_view(1, ft)
    assert view["kb"] == "fakultas/teknik" and view["fakultas"] == "Fakultas Teknik"


def test_empty_scope_is_reported(multi):
    with pytest.raises(ValueError, match="kosong"):
        multi.retrieve("apa saja", ["fakultas/hukum"])


def test_move_document_keeps_chunks_file_and_metadata(tmp_path):
    root = tmp_path / "kb"
    src = KnowledgeBase.create(root, "ugm")
    dst = KnowledgeBase.create(root, "fakultas/mipa")
    res = ingest_bytes(src, FT_DOC.encode(), "kp.txt", chunk_cfg={"chunk_words": 20, "overlap_words": 5, "min_words": 5},
                       category="kurikulum")
    doc = src.get_document(res["doc_id"])
    texts = [c["text"] for c in src.doc_chunks(res["doc_id"])]
    assert len(texts) > 1

    new_id = src.move_document(res["doc_id"], dst)

    assert src.get_document(res["doc_id"]) is None and src.stats()["n_chunks"] == 0
    assert not (src.files_dir / doc["file_path"]).exists()
    moved = dst.get_document(new_id)
    assert [c["text"] for c in dst.doc_chunks(new_id)] == texts
    assert dst.file_of(moved["file_path"]) is not None
    assert (moved["title"], moved["category"], moved["doc_key"], moved["added_at"]) == \
        (doc["title"], doc["category"], doc["doc_key"], doc["added_at"])
    assert '"dipindah_dari": "ugm#' in moved["meta"]
    with pytest.raises(KeyError):
        src.move_document(res["doc_id"], dst)
    with pytest.raises(ValueError):
        dst.move_document(new_id, KnowledgeBase(root, "fakultas/mipa"))
