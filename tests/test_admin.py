"""Panel admin: token, unggah PDF -> chunking -> embedding -> indeks, hapus, dan endpoint HTTP-nya.

Semua tes memakai knowledge base sementara; data/kb asli tidak disentuh.
"""

import copy
import time

import pymupdf as fitz
import pytest
from fastapi.testclient import TestClient

import app as app_mod
from rag.admin import AdminJobs, is_pdf, token_ok
from rag.config import load_config
from rag.service import RAGService

TOKEN = "uji-token-admin-0123456789"
KALIMAT = ("Mahasiswa Fakultas Teknik wajib menempuh kerja praktik minimal dua bulan di industri yang relevan "
           "dengan bidang studinya, setelah lulus paling sedikit 100 SKS dengan IPK minimal 2,50. ")


def _pdf(pages: int = 3, text: str = KALIMAT) -> bytes:
    doc = fitz.open()
    for i in range(pages):
        page = doc.new_page()
        page.insert_textbox(fitz.Rect(56, 56, 540, 780), f"Pasal {i + 1}. " + text * 6, fontsize=10)
    return doc.tobytes()


def _blank_pdf() -> bytes:
    doc = fitz.open()
    doc.new_page()
    return doc.tobytes()


@pytest.fixture(scope="module")
def svc(tmp_path_factory):
    cfg = copy.deepcopy(load_config())
    cfg["paths"]["kb_dir"] = str(tmp_path_factory.mktemp("kb"))
    s = RAGService(cfg)
    yield s


@pytest.fixture(scope="module")
def jobs(svc):
    j = AdminJobs(svc)
    yield j
    j.close()


def test_token_and_pdf_checks():
    assert not token_ok(TOKEN, "")                       # panel mati
    assert not token_ok("pendek", "pendek")              # token terlalu pendek
    assert not token_ok("salah-salah-salah-salah", TOKEN)
    assert not token_ok("", TOKEN)
    assert token_ok(TOKEN, TOKEN)
    assert is_pdf(b"%PDF-1.7\n...") and not is_pdf(b"<html>")


def test_upload_chunks_embeds_and_indexes(svc, jobs, tmp_path):
    p = tmp_path / "up.pdf"
    data = _pdf()
    p.write_bytes(data)
    job = jobs.submit_upload("fakultas/teknik", p, "panduan_kp.pdf", title="Panduan Kerja Praktik FT",
                             category="peraturan")
    assert jobs.wait_idle(120)
    assert job.status == "selesai", job.message
    r = job.result
    assert r["n_chunks"] > 0 and r["n_pages"] == 3 and r["replaced"] is False
    assert job.total == job.done == r["n_chunks"]             # kemajuan embedding dilaporkan
    assert not p.exists()                                     # berkas sementara dibersihkan
    kb = svc.kb("fakultas/teknik")
    assert kb.stats()["index_stale"] is False and svc.snapshot("fakultas/teknik").size == r["n_chunks"]
    doc = kb.get_document(r["doc_id"])
    assert doc["title"] == "Panduan Kerja Praktik FT" and doc["category"] == "peraturan"
    assert kb.file_of(doc["file_path"]) is not None           # PDF asli tersimpan untuk penampil
    hits = svc.retrieve("Berapa lama kerja praktik di Fakultas Teknik?", ["fakultas/teknik"])
    assert hits and hits[0]["doc_id"] == r["doc_id"] and hits[0]["kb_label"] == "Fakultas Teknik"

    # unggah ulang berkas yang sama persis -> menggantikan, bukan dobel
    p.write_bytes(data)
    again = jobs.submit_upload("fakultas/teknik", p, "panduan_kp.pdf", category="peraturan")
    assert jobs.wait_idle(120) and again.status == "selesai" and again.result["replaced"] is True
    assert kb.stats()["n_documents"] == 1


def test_scanned_pdf_is_rejected_without_leftovers(svc, jobs, tmp_path):
    kb = svc.kb("fakultas/hukum")
    p = tmp_path / "scan.pdf"
    p.write_bytes(_blank_pdf())
    job = jobs.submit_upload("fakultas/hukum", p, "scan.pdf")
    assert jobs.wait_idle(60)
    assert job.status == "gagal" and "scan" in job.message
    assert kb.stats()["n_documents"] == 0 and not any(kb.files_dir.iterdir())


def test_delete_removes_document_file_and_index(svc, jobs, tmp_path):
    p = tmp_path / "hapus.pdf"
    p.write_bytes(_pdf(2, "Kalender akademik Fakultas Psikologi semester gasal dimulai pada bulan Agustus. "))
    up = jobs.submit_upload("fakultas/psikologi", p, "kalender.pdf", category="kalender")
    assert jobs.wait_idle(120) and up.status == "selesai"
    kb = svc.kb("fakultas/psikologi")
    path = kb.file_of(kb.get_document(up.result["doc_id"])["file_path"])
    job = jobs.submit_delete("fakultas/psikologi", up.result["doc_id"])
    assert jobs.wait_idle(60) and job.status == "selesai", job.message
    assert kb.stats()["n_documents"] == 0 and not path.exists()
    assert svc.snapshot("fakultas/psikologi") is None or svc.snapshot("fakultas/psikologi").size == 0
    with pytest.raises(KeyError):
        jobs.submit_delete("fakultas/psikologi", 999)


def test_prodi_upload_creates_collection_and_move(svc, jobs, tmp_path):
    name = "prodi/mipa/ilmu-komputer"
    assert not svc.has_collection(name)
    p = tmp_path / "magang.pdf"
    p.write_bytes(_pdf(2, "Mahasiswa wajib magang minimal dua bulan di perusahaan teknologi informasi. "))
    up = jobs.submit_upload(name, p, "magang.pdf", category="lainnya")
    assert jobs.wait_idle(120) and up.status == "selesai", up.message
    assert svc.has_collection(name) and svc.snapshot(name).size == up.result["n_chunks"]
    assert name in svc.scope("mipa") and name not in svc.scope("mipa", "fisika")

    mv = jobs.submit_move(name, up.result["doc_id"], "fakultas/mipa")
    assert jobs.wait_idle(120) and mv.status == "selesai", mv.message
    assert mv.result["ke"] == "fakultas/mipa"
    assert svc.kb(name).stats()["n_documents"] == 0 and svc.snapshot(name) is None or svc.snapshot(name).size == 0
    fak = svc.kb("fakultas/mipa")
    assert fak.stats()["n_documents"] == 1 and svc.snapshot("fakultas/mipa").size == fak.stats()["n_chunks"]
    back = jobs.submit_move("fakultas/mipa", mv.result["doc_id"], name)
    assert jobs.wait_idle(120) and back.status == "selesai", back.message
    assert svc.kb(name).stats()["n_documents"] == 1 and fak.stats()["n_documents"] == 0


def test_copy_to_several_prodi(svc, jobs, tmp_path):
    src = "fakultas/isipol"
    p = tmp_path / "dept.pdf"
    p.write_bytes(_pdf(2, "Panduan departemen: mahasiswa wajib mengikuti seminar proposal sebelum menulis skripsi. "))
    up = jobs.submit_upload(src, p, "dept.pdf", category="kurikulum")
    assert jobs.wait_idle(120) and up.status == "selesai", up.message
    doc_id = up.result["doc_id"]
    a, b = "prodi/isipol/ilmu-komunikasi", "prodi/isipol/sosiologi"

    job = jobs.submit_copy(src, doc_id, [a, b])
    assert jobs.wait_idle(120) and job.status == "selesai", job.message
    assert job.result == {"ke": [a, b], "dilewati": {}, "n_chunks_indeks": job.result["n_chunks_indeks"]}
    for name in (a, b):
        assert svc.kb(name).stats()["n_documents"] == 1 and svc.snapshot(name).size == up.result["n_chunks"]
    assert svc.kb(src).get_document(doc_id) is not None                # asal tetap ada

    c = "prodi/isipol/politik-dan-pemerintahan"
    again = jobs.submit_copy(src, doc_id, [a, c])                       # a sudah ada -> dilewati
    assert jobs.wait_idle(120) and again.status == "selesai", again.message
    assert again.result["ke"] == [c] and again.result["dilewati"] == {a: "sudah ada"}

    none = jobs.submit_copy(src, doc_id, [a, b])
    assert jobs.wait_idle(60) and none.status == "gagal" and "sudah ada di semua" in none.message


# ---------------------------------------------------------------- HTTP
@pytest.fixture()
def client(svc, jobs, monkeypatch):
    monkeypatch.setattr(app_mod, "svc", svc)
    monkeypatch.setattr(app_mod, "jobs", jobs)
    monkeypatch.setattr(app_mod, "ADMIN_TOKEN", TOKEN)
    monkeypatch.setattr(app_mod, "_admin_fail", {})
    return TestClient(app_mod.app)  # tanpa "with": lifespan (memuat KB asli) tidak dijalankan


H = {"Authorization": f"Bearer {TOKEN}"}


def test_admin_disabled_without_token(client, monkeypatch):
    monkeypatch.setattr(app_mod, "ADMIN_TOKEN", "")
    r = client.get("/api/admin/status", headers=H)
    assert r.status_code == 503 and "ADMIN_TOKEN" in r.json()["detail"]
    assert client.get("/admin").status_code == 200            # halamannya tetap ada, API-nya yang menolak


def test_admin_http_flow(client):
    assert client.get("/api/admin/status").status_code == 401
    assert client.get("/api/admin/status", headers={"Authorization": "Bearer salah-salah-salah-salah"}).status_code == 401
    st = client.get("/api/admin/status", headers=H).json()
    names = [k["name"] for k in st["koleksi"]]
    assert names[0] == "ugm" and "fakultas/sekolah-vokasi" in names
    assert "peraturan" in st["kategori"]

    bad = client.post("/api/admin/unggah?kb=fakultas/geografi&nama=x.pdf", content=b"<html>bukan pdf</html>", headers=H)
    assert bad.status_code == 400 and "PDF" in bad.json()["detail"]
    assert client.post("/api/admin/unggah?kb=../ugm", content=_pdf(1), headers=H).status_code == 400
    assert client.post("/api/admin/unggah?kb=ugm&kategori=ngawur", content=_pdf(1), headers=H).status_code == 400

    r = client.post("/api/admin/unggah?kb=fakultas/geografi&nama=../../etc/kurikulum geo.pdf&kategori=kurikulum",
                    content=_pdf(2, "Kurikulum Departemen Geografi Lingkungan mewajibkan mata kuliah kartografi. "),
                    headers=H)
    assert r.status_code == 200
    job_id = r.json()["job"]["id"]
    end = time.time() + 120
    while time.time() < end:
        job = next(j for j in client.get("/api/admin/tugas", headers=H).json()["jobs"] if j["id"] == job_id)
        if job["finished"]:
            break
        time.sleep(0.2)
    assert job["status"] == "selesai", job["message"]
    docs = client.get("/api/admin/dokumen?kb=fakultas/geografi", headers=H).json()["documents"]
    assert len(docs) == 1 and docs[0]["has_pdf"] and docs[0]["category"] == "kurikulum"
    assert "/" not in docs[0]["file_path"] and ".." not in docs[0]["file_path"]

    d = client.delete(f"/api/admin/dokumen/{docs[0]['id']}?kb=fakultas/geografi", headers=H)
    assert d.status_code == 200
    assert client.delete("/api/admin/dokumen/12345?kb=fakultas/geografi", headers=H).status_code == 404


def test_admin_prodi_http(client):
    st = client.get("/api/admin/status", headers=H).json()
    mipa = next(f for f in st["fakultas"] if f["slug"] == "mipa")
    assert {"slug": "ilmu-komputer", "nama": "Ilmu Komputer"} in mipa["prodi"]
    empty = client.get("/api/admin/dokumen?kb=prodi/teknik/teknik-sipil", headers=H).json()
    assert empty["documents"] == [] and not app_mod.svc.has_collection("prodi/teknik/teknik-sipil")  # tidak dibuat
    assert client.delete("/api/admin/dokumen/1?kb=prodi/teknik/teknik-sipil", headers=H).status_code == 404
    assert client.post("/api/admin/indeks?kb=prodi/teknik/teknik-sipil", headers=H).status_code == 404
    assert client.get("/api/admin/dokumen?kb=prodi/teknik/tidak-ada", headers=H).status_code == 400
    assert client.post("/api/admin/pindah/1?kb=ugm&ke=prodi/teknik/tidak-ada", headers=H).status_code == 400
    assert client.post("/api/admin/pindah/1?kb=ugm&ke=ugm", headers=H).status_code == 400
    assert client.post("/api/admin/pindah/99999?kb=ugm&ke=fakultas/teknik", headers=H).status_code == 404


def test_admin_copy_http(client):
    assert client.post("/api/admin/salin/1?kb=ugm", headers=H).status_code == 422          # tanpa tujuan
    assert client.post("/api/admin/salin/1?kb=ugm&ke=ugm", headers=H).status_code == 400   # asal = tujuan
    assert client.post("/api/admin/salin/1?kb=ugm&ke=prodi/teknik/tidak-ada", headers=H).status_code == 400
    assert client.post("/api/admin/salin/99999?kb=ugm&ke=fakultas/teknik", headers=H).status_code == 404
    assert client.post("/api/admin/salin/1?kb=ugm&ke=fakultas/teknik").status_code == 401  # tanpa token


def test_upload_size_limit(client, monkeypatch):
    monkeypatch.setitem(app_mod.ADMIN, "max_upload_mb", 0)
    r = client.post("/api/admin/unggah?kb=ugm", content=_pdf(1), headers=H)
    assert r.status_code == 413


def test_repeated_wrong_tokens_are_locked_out(client):
    bad = {"Authorization": "Bearer salah-salah-salah-salah"}
    codes = [client.get("/api/admin/status", headers=bad).status_code for _ in range(11)]
    assert codes[:10] == [401] * 10 and codes[10] == 429
    assert client.get("/api/admin/status", headers=H).status_code == 429   # termasuk token benar, sementara


def test_contact_email_for_help_button(client, monkeypatch):
    assert client.get("/api/health").json()["kontak"]["email"].endswith("@mail.ugm.ac.id")
    monkeypatch.setattr(app_mod, "CONTACT_EMAIL", "")
    assert client.get("/api/health").json()["kontak"]["email"] is None   # tombol Bantuan disembunyikan
    html = client.get("/").text
    assert 'id="btn-help"' in html and "@" not in html.split("<body>")[1]  # alamat tidak ditulis di HTML
