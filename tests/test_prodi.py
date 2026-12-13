"""Program studi: daftar prodi, pencocok nama prodi, pengaruhnya ke retrieval, prompt, dan HTTP."""

import asyncio
import copy
import re

import pytest
from fastapi.testclient import TestClient

import app as app_mod
from rag.config import ROOT, load_config
from rag.fakultas import ProdiFocus, load_registry, slugify
from rag.ingest import ingest_bytes
from rag.prompts import build_messages
from rag.service import RAGService

REG = {f["slug"]: f for f in load_registry(ROOT / "data" / "fakultas.yaml")}


def focus(fak: str, prodi: str) -> ProdiFocus:
    f = REG[fak]
    return ProdiFocus(f, next(p for p in f["prodi"] if p["slug"] == prodi))


def test_prodi_slugs_are_url_safe_and_unique():
    assert slugify("Bahasa, Sastra, dan Budaya Jawa") == "bahasa-sastra-dan-budaya-jawa"
    assert slugify("Keselamatan dan Kesehatan Kerja (Magister Terapan)") == \
        "keselamatan-dan-kesehatan-kerja-magister-terapan"
    for f in REG.values():
        slugs = [p["slug"] for p in f["prodi"]]
        assert f["prodi"] and len(set(slugs)) == len(slugs)
        assert all(re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", s) for s in slugs)


@pytest.mark.parametrize("fak,prodi,text,factor", [
    ("pertanian", "agronomi", "SEMESTER I – Program Studi Agronomi", 1.5),
    ("pertanian", "agronomi", "SEMESTER I – Program Studi Akuakultur", 0.3),
    ("pertanian", "agronomi", "Cuti akademik paling lama dua semester.", 1.0),
    # ejaan berbeda: "Sumberdaya" di daftar, "Sumber Daya" di dokumen
    ("pertanian", "manajemen-sumberdaya-akuatik", "Program Studi Manajemen Sumber Daya Akuatik", 1.5),
    # nama fakultas bukan nama prodi: "Fakultas Kedokteran" / "Fakultas Matematika dan ..." / "Fakultas Kedokteran Gigi"
    ("kedokteran", "gizi", "Mahasiswa Fakultas Kedokteran, Kesehatan Masyarakat, dan Keperawatan", 1.0),
    ("kedokteran", "gizi", "Ketentuan ini berlaku di Program Studi Kedokteran.", 0.3),
    ("mipa", "fisika", "Fakultas Matematika dan Ilmu Pengetahuan Alam UGM", 1.0),
    ("mipa", "fisika", "Departemen Matematika menyelenggarakan seminar", 0.3),
    ("mipa", "fisika", "Program Studi Geofisika", 0.3),               # bukan "Fisika"
    ("mipa", "fisika", "mata kuliah Fisika Dasar", 1.5),
    ("kedokteran-gigi", "higiene-gigi", "Fakultas Kedokteran Gigi UGM", 1.0),
    # nama prodi lain yang hanya satu kata dan juga kata biasa: perlu "program studi", "departemen", dst.
    ("ekonomika-dan-bisnis", "akuntansi", "manajemen risiko perusahaan", 1.0),
    ("ekonomika-dan-bisnis", "akuntansi", "Program Studi Manajemen", 0.3),
])
def test_prodi_factor(fak, prodi, text, factor):
    assert focus(fak, prodi).factor(text, boost=1.5, other=0.3) == factor


def test_single_prodi_faculty_is_not_reranked():
    assert not focus("hukum", "hukum").ranks
    assert focus("pertanian", "agronomi").ranks


ELEKTRO = """Panduan Kerja Praktik Program Studi Teknik Elektro

Mahasiswa Program Studi Teknik Elektro wajib menempuh kerja praktik selama paling sedikit dua bulan
di industri kelistrikan atau telekomunikasi. Laporan kerja praktik diseminarkan di departemen.
"""
SIPIL = """Panduan Kerja Praktik Program Studi Teknik Sipil

Mahasiswa Program Studi Teknik Sipil wajib menempuh kerja praktik selama paling sedikit tiga bulan
di proyek konstruksi gedung atau jalan. Laporan kerja praktik diseminarkan di departemen.
"""


@pytest.fixture(scope="module")
def svc(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("kbprodi")
    (tmp / "fakultas.yaml").write_text(
        "fakultas:\n  - {slug: teknik, nama: Teknik, prodi: [Teknik Elektro, Teknik Sipil]}\n"
        "  - {slug: hukum, nama: Hukum, prodi: [Hukum]}\n", encoding="utf-8")
    cfg = copy.deepcopy(load_config())
    cfg["paths"]["kb_dir"] = str(tmp / "kb")
    cfg["paths"]["fakultas"] = str(tmp / "fakultas.yaml")
    s = RAGService(cfg)
    kb = s.kb("fakultas/teknik")
    for text, fn in [(ELEKTRO, "kp-elektro.txt"), (SIPIL, "kp-sipil.txt")]:
        assert ingest_bytes(kb, text.encode(), fn, chunk_cfg={**s.chunk_cfg, "min_words": 5})["status"] == "ok"
    s.rebuild("fakultas/teknik")
    return s


def test_prodi_focus_validation(svc):
    assert svc.prodi_focus("teknik", None) is None
    f = svc.prodi_focus("teknik", "teknik-sipil")
    assert (f.nama, f.fakultas) == ("Teknik Sipil", "Fakultas Teknik")
    with pytest.raises(ValueError, match="fakultas"):
        svc.prodi_focus(None, "teknik-sipil")
    with pytest.raises(ValueError, match="tidak dikenal"):
        svc.prodi_focus("teknik", "teknik-mesin")
    with pytest.raises(ValueError, match="tidak dikenal"):
        svc.prodi_focus("hukum", "teknik-sipil")


def test_selected_prodi_comes_first(svc):
    q = "Berapa lama kerja praktik yang wajib ditempuh?"
    plain = {h["doc_id"]: h["rerank_score"] for h in svc.retrieve(q, svc.scope("teknik"))}
    for slug, words in [("teknik-elektro", "dua bulan"), ("teknik-sipil", "tiga bulan")]:
        hits = svc.retrieve(q, svc.scope("teknik"), prodi=svc.prodi_focus("teknik", slug))
        assert words in hits[0]["text"]
        other = hits[1]
        assert other["rerank_score"] == pytest.approx(plain[other["doc_id"]] * 0.3, abs=1e-3)


def test_prodi_reaches_prompt(svc, monkeypatch):
    seen = {}

    class LLM:
        async def stream_chat(self, messages):
            seen["user"] = messages[-1]["content"]
            yield {"type": "token", "text": "Tiga bulan [1]."}

        async def aclose(self):
            pass

    monkeypatch.setattr(svc, "llm", LLM())

    async def go(prodi):
        return [ev async for ev in svc.answer_stream("Berapa lama kerja praktik?", collections=svc.scope("teknik"),
                                                     prodi=prodi)]

    evs = asyncio.run(go(svc.prodi_focus("teknik", "teknik-sipil")))
    assert evs[-1]["type"] == "done"
    assert "PROGRAM STUDI PENANYA: Teknik Sipil (Fakultas Teknik)\nPERTANYAAN: Berapa lama kerja praktik?" in seen["user"]
    asyncio.run(go(None))
    assert "PROGRAM STUDI PENANYA" not in seen["user"]


def test_build_messages_without_prodi_is_unchanged():
    hit = {"title": "Panduan", "text": "Isi.", "kb_label": None}
    user = build_messages("Apa?", [hit], "Tidak ada.")[1]["content"]
    assert "=== AKHIR KONTEKS ===\n\nPERTANYAAN: Apa?" in user


@pytest.fixture()
def client(svc, monkeypatch):
    monkeypatch.setattr(app_mod, "svc", svc)
    return TestClient(app_mod.app)  # tanpa lifespan


def test_prodi_http(client):
    fak = {f["slug"]: f for f in client.get("/api/fakultas").json()["fakultas"]}
    assert fak["teknik"]["prodi"] == [{"slug": "teknik-elektro", "nama": "Teknik Elektro"},
                                      {"slug": "teknik-sipil", "nama": "Teknik Sipil"}]
    assert client.get("/fakultas/teknik/teknik-sipil").status_code == 200
    assert client.get("/fakultas/teknik/teknik-mesin").status_code == 404
    assert client.get("/fakultas/hukum/teknik-sipil").status_code == 404
    for body, msg in [({"fakultas": "teknik", "prodi": "teknik-mesin"}, "tidak dikenal"),
                      ({"prodi": "teknik-sipil"}, "fakultas")]:
        r = client.post("/api/chat", json={"question": "Berapa lama kerja praktik?", **body})
        assert r.status_code == 400 and msg in r.json()["error"]


# ---------------------------------------------------------------- dokumen milik prodi
MAGANG_SIPIL = """Panduan Magang

Mahasiswa wajib magang di perusahaan konstruksi selama tiga bulan. Pendaftaran magang dilakukan melalui
dosen pembimbing akademik, dan laporan magang dikumpulkan paling lambat satu bulan setelah magang selesai.
"""
KKN_FT = """Panduan Akademik Fakultas Teknik

Kuliah Kerja Nyata dilaksanakan pada semester tujuh. Mekanisme pendaftaran KKN mengikuti ketentuan
Direktorat Pengabdian kepada Masyarakat dan dilakukan melalui portal Simaster setelah menempuh 100 SKS.
"""


@pytest.fixture(scope="module")
def svc_own(tmp_path_factory):
    """Fakultas Teknik (Elektro, Sipil) dengan satu dokumen fakultas + satu dokumen milik prodi Sipil."""
    tmp = tmp_path_factory.mktemp("kbprodi2")
    (tmp / "fakultas.yaml").write_text(
        "fakultas:\n  - {slug: teknik, nama: Teknik, prodi: [Teknik Elektro, Teknik Sipil]}\n", encoding="utf-8")
    cfg = copy.deepcopy(load_config())
    cfg["paths"]["kb_dir"] = str(tmp / "kb")
    cfg["paths"]["fakultas"] = str(tmp / "fakultas.yaml")
    s = RAGService(cfg)
    assert not s.has_collection("prodi/teknik/teknik-sipil")   # koleksi prodi baru dibuat saat diisi
    for name, text, fn in [("fakultas/teknik", KKN_FT, "kkn.txt"), ("prodi/teknik/teknik-sipil", MAGANG_SIPIL, "magang.txt")]:
        kb = s.ensure_collection(name)
        assert ingest_bytes(kb, text.encode(), fn, chunk_cfg={**s.chunk_cfg, "min_words": 5})["status"] == "ok"
        s.rebuild(name)
    return s


def test_prodi_collection_scope(svc_own):
    s, own = svc_own, "prodi/teknik/teknik-sipil"
    assert s.scope("teknik") == ["ugm", "fakultas/teknik", own]           # tanpa prodi: semua prodi ikut
    assert s.scope("teknik", "teknik-sipil") == ["ugm", "fakultas/teknik", own]
    assert s.scope("teknik", "teknik-elektro") == ["ugm", "fakultas/teknik"]  # dokumen prodi lain tidak dicari
    assert own in s.scope()
    with pytest.raises(ValueError, match="fakultas"):
        s.scope(None, "teknik-sipil")
    assert s.kb_label(own) == "Program Studi Teknik Sipil"
    assert s.is_public_collection("prodi/teknik/teknik-elektro") and not s.has_collection("prodi/teknik/teknik-elektro")
    assert not s.is_public_collection("prodi/teknik/teknik-mesin") and not s.is_public_collection("prodi/hukum/teknik-sipil")


def test_prodi_documents_are_judged_in_prodi_context(svc_own):
    s, own = svc_own, "prodi/teknik/teknik-sipil"
    q = "Bagaimana mekanisme magang?"
    f = s.prodi_focus("teknik", "teknik-sipil")
    ctx = s.select_context(s.retrieve(q, s.scope("teknik", "teknik-sipil"), prodi=f), f)
    mine = [h for h in ctx if h["kb"] == own]
    assert mine and mine[0]["kb_label"] == "Program Studi Teknik Sipil"
    other = s.retrieve(q, s.scope("teknik", "teknik-elektro"), prodi=s.prodi_focus("teknik", "teknik-elektro"))
    assert other and all(h["kb"] != own for h in other)


def test_prodi_chunks_keep_their_context_slots(svc_own):
    f = svc_own.prodi_focus("teknik", "teknik-sipil")

    def hit(kb, score, i):
        return {"kb": kb, "chunk_id": i, "rerank_score": score, "vector_score": 0.9}

    hits = [hit("fakultas/teknik", 1.0, 1), hit("fakultas/teknik", 1.0, 2), hit("fakultas/teknik", 1.0, 3),
            hit(f.collection, 0.99, 4), hit(f.collection, 0.98, 5), hit("ugm", 0.6, 6), hit("ugm", 0.5, 7)]
    kbs = [h["kb"] for h in svc_own.select_context(hits, f)]
    assert kbs.count(f.collection) == 2 and kbs.count("ugm") == 2 and kbs.count("fakultas/teknik") == 1
    # tanpa prodi terpilih, jatah universitas menukar potongan dengan skor terendah seperti biasa
    assert [h["kb"] for h in svc_own.select_context(hits)].count(f.collection) == 0


def test_prodi_documents_http(svc_own, monkeypatch):
    monkeypatch.setattr(app_mod, "svc", svc_own)
    c = TestClient(app_mod.app)
    titles = lambda **p: {d["kb"] for d in c.get("/api/dokumen", params=p).json()["documents"]}  # noqa: E731
    assert titles(fakultas="teknik", prodi="teknik-sipil") == {"fakultas/teknik", "prodi/teknik/teknik-sipil"}
    assert titles(fakultas="teknik", prodi="teknik-elektro") == {"fakultas/teknik"}
    doc = next(d for d in c.get("/api/dokumen", params={"fakultas": "teknik"}).json()["documents"]
               if d["kb"] == "prodi/teknik/teknik-sipil")
    assert doc["fakultas"] == "Program Studi Teknik Sipil"
    assert c.get(f"/api/dokumen/{doc['doc_id']}", params={"kb": "prodi/teknik/teknik-sipil"}).status_code == 200
    assert c.get("/api/dokumen/1", params={"kb": "prodi/teknik/teknik-elektro"}).status_code == 404  # belum ada


# ---------------------------------------------------------------- panduan departemen disalin ke tiap prodi
DEPT = """Panduan Akademik Departemen Teknik Sipil dan Elektro

Mahasiswa Program Studi Teknik Elektro wajib menempuh praktikum rangkaian listrik di semester dua.
Mahasiswa Program Studi Teknik Sipil wajib menempuh praktikum mekanika tanah di semester tiga.
Seluruh mahasiswa departemen wajib mengikuti kerja praktik minimal dua bulan sebelum tugas akhir.
"""


@pytest.fixture(scope="module")
def svc_dept(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("kbdept")
    (tmp / "fakultas.yaml").write_text(
        "fakultas:\n  - {slug: teknik, nama: Teknik, prodi: [Teknik Elektro, Teknik Sipil]}\n", encoding="utf-8")
    cfg = copy.deepcopy(load_config())
    cfg["paths"]["kb_dir"] = str(tmp / "kb")
    cfg["paths"]["fakultas"] = str(tmp / "fakultas.yaml")
    s = RAGService(cfg)
    src = s.kb("fakultas/teknik")
    doc_id = ingest_bytes(src, DEPT.encode(), "dept.txt", chunk_cfg={**s.chunk_cfg, "min_words": 5})["doc_id"]
    for p in ("teknik-elektro", "teknik-sipil"):
        src.copy_document(doc_id, s.ensure_collection(f"prodi/teknik/{p}"))
    src.delete_document(doc_id)
    for name in ("fakultas/teknik", "prodi/teknik/teknik-elektro", "prodi/teknik/teknik-sipil"):
        s.rebuild(name)
    return s


def test_copy_document_keeps_source(tmp_path):
    from rag.store import KnowledgeBase
    a, b = KnowledgeBase.create(tmp_path, "fakultas/teknik"), KnowledgeBase.create(tmp_path, "prodi/teknik/teknik-sipil")
    doc_id = ingest_bytes(a, DEPT.encode(), "dept.txt", chunk_cfg={"chunk_words": 20, "overlap_words": 5, "min_words": 5})["doc_id"]
    new_id = a.copy_document(doc_id, b)
    assert a.get_document(doc_id) is not None                      # asal tetap ada
    assert [c["text"] for c in b.doc_chunks(new_id)] == [c["text"] for c in a.doc_chunks(doc_id)]
    assert '"disalin_dari": "fakultas/teknik#' in b.get_document(new_id)["meta"]
    with pytest.raises(FileExistsError):
        a.copy_document(doc_id, b)


def test_copies_are_retrieved_once_with_merged_label(svc_dept):
    s = svc_dept
    q = "Berapa lama kerja praktik departemen?"
    hits = s.retrieve(q, s.scope("teknik"))                        # semua prodi: dua salinan dalam cakupan
    keys = [(h["title"], h["text"]) for h in hits]
    assert len(keys) == len(set(keys))                              # tidak ada potongan kembar
    assert hits[0]["kb_label"] == "Program Studi Teknik Elektro, Teknik Sipil"
    f = s.prodi_focus("teknik", "teknik-sipil")
    mine = s.retrieve(q, s.scope("teknik", "teknik-sipil"), prodi=f)
    assert {h["kb"] for h in mine} == {"prodi/teknik/teknik-sipil"} and mine[0]["kb_label"] == "Program Studi Teknik Sipil"


def test_document_list_shows_copies_once(svc_dept, monkeypatch):
    monkeypatch.setattr(app_mod, "svc", svc_dept)
    docs = TestClient(app_mod.app).get("/api/dokumen", params={"fakultas": "teknik"}).json()["documents"]
    dept = [d for d in docs if d["title"].startswith("Panduan Akademik Departemen")]
    assert len(dept) == 1 and dept[0]["fakultas"] == "Program Studi Teknik Elektro, Teknik Sipil"


# ---------------------------------------------------------------- istilah sehari-hari -> istilah dokumen
def test_search_text_uses_ugm_terms(svc_own):
    assert svc_own.search_text("Kapan libur sememster Ganjil?") == "Kapan jadwal libur semester gasal?"
    assert svc_own.search_text("Kapan liburan semester ganjil 2026/2027?") == "Kapan jadwal libur semester gasal 2026/2027?"
    assert svc_own.search_text("Mengganjilkan angka?") == "Mengganjilkan angka?"    # hanya kata utuh


def test_model_still_sees_original_question(svc_own, monkeypatch):
    seen = {}

    class LLM:
        async def stream_chat(self, messages):
            seen["user"] = messages[-1]["content"]
            yield {"type": "token", "text": "Tiga bulan [1]."}

        async def aclose(self):
            pass

    monkeypatch.setattr(svc_own, "llm", LLM())

    async def go():
        f = svc_own.prodi_focus("teknik", "teknik-sipil")
        return [ev async for ev in svc_own.answer_stream("Kapan magang semester ganjil?",
                                                         collections=svc_own.scope("teknik", "teknik-sipil"), prodi=f)]

    asyncio.run(go())
    assert "PERTANYAAN: Kapan magang semester ganjil?" in seen["user"]
