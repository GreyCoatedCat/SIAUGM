"""SIA UGM — server web publik (FastAPI): antarmuka chat + API + penampil dokumen sumber.

    GET  /                                     antarmuka chat (web/static/index.html)
    GET  /fakultas/{slug}                      antarmuka chat dengan fakultas terpilih
    GET  /fakultas/{slug}/{prodi}              ... dan program studi terpilih (slug prodi, lihat rag/fakultas.py)
    POST /api/chat                             tanya-jawab {question, fakultas?, prodi?}, stream NDJSON: meta -> token* -> done | error
    GET  /api/health                           status server, model, dan knowledge base
    GET  /api/fakultas                         daftar fakultas + prodi + jumlah dokumennya
    GET  /api/dokumen?fakultas=&prodi=         daftar dokumen dalam cakupan pencarian (lihat rag/fakultas.py)
    GET  /api/dokumen/{id}?kb=                 info satu dokumen
    GET  /api/dokumen/{id}/halaman/{n}.png?kb= render halaman PDF asli
    GET  /api/dokumen/{id}/pdf?kb=             berkas PDF asli (dibuka di tab baru)
    GET  /api/sumber/{chunk_id}?kb=            potongan sumber + lokasi sorotannya di PDF

Panel admin (aktif bila ADMIN_TOKEN di .env diisi, minimal 16 karakter; header Authorization: Bearer <token>):
    GET    /admin                              halaman panel admin
    GET    /api/admin/status                   cek token + daftar koleksi, fakultas & prodi, kategori, tugas
    GET    /api/admin/dokumen?kb=              dokumen di satu koleksi
    POST   /api/admin/unggah?kb=&nama=&judul=&kategori=&url=   isi body = berkas PDF -> tugas latar
    DELETE /api/admin/dokumen/{id}?kb=         hapus dokumen (+ indeks ulang) -> tugas latar
    POST   /api/admin/pindah/{id}?kb=&ke=      pindahkan dokumen ke koleksi lain (+ indeks ulang keduanya) -> tugas latar
    POST   /api/admin/salin/{id}?kb=&ke=&ke=   salin dokumen ke satu/lebih koleksi (+ indeks ulang tujuan) -> tugas latar
    POST   /api/admin/indeks?kb=               bangun ulang indeks koleksi -> tugas latar
    GET    /api/admin/tugas                    status tugas (unggah, chunking, embedding, ...)

Parameter ``kb`` = nama koleksi asal (``ugm`` bila kosong, ``fakultas/<slug>``, atau ``prodi/<slug>/<prodi>``); nilainya ikut
dikirim di setiap sumber jawaban. ID dokumen/chunk hanya unik di dalam satu koleksi.

Jalankan:  python app.py      (atau: uvicorn app:app --host 0.0.0.0 --port 7860)
"""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import logging
import os
import re
import tempfile
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag import sumber
from rag.admin import CATEGORIES, AdminJobs, MIN_TOKEN_LEN, is_pdf, token_ok
from rag.config import ROOT, load_config
from rag.fakultas import collection_of
from rag.service import RAGService
from rag.store import KnowledgeBase

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("siaugm")
CFG = load_config()


def _raise_open_file_limit(target: int = 65536) -> None:
    """Batas bawaan Docker 1.024 berkas terbuka per proses; naikkan batas lunak ke batas keras (maks
    ``target``) agar kebocoran kecil tidak langsung membuat semua berkas statis & database gagal dibuka."""
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        want = target if hard == resource.RLIM_INFINITY else min(target, hard)
        if soft < want:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
    except (ImportError, ValueError, OSError):
        pass


_raise_open_file_limit()
LIMITS = CFG.get("limits") or {}
VIEWER = CFG.get("viewer") or {}
SERVER = CFG.get("server") or {}
# Jumlah proxy tepercaya di depan aplikasi (Caddy di docker-compose = 1). IP pengunjung = entri ke-N dari
# kanan X-Forwarded-For: entri di sebelah kirinya dikirim klien sendiri dan bisa dipalsukan untuk mengakali
# batas pemakaian per IP dan penguncian token admin. 0 = aplikasi langsung menerima koneksi pengunjung.
TRUSTED_PROXY_HOPS = max(0, int(os.environ.get("TRUSTED_PROXY_HOPS", SERVER.get("trusted_proxy_hops", 1))))
STATIC = ROOT / "web" / "static"
svc: RAGService | None = None
jobs: AdminJobs | None = None
_ready = threading.Event()
ADMIN = CFG.get("admin") or {}
ADMIN_TOKEN = os.environ.get("ADMIN_TOKEN", "").strip()  # .env sudah dibaca oleh load_config()
# Alamat untuk tombol "Bantuan"; kosong = tombolnya disembunyikan.
CONTACT_EMAIL = str((CFG.get("kontak") or {}).get("email") or "").strip()


# ---------------------------------------------------------------- pembatas pemakaian
class RateLimiter:
    """Jendela geser per alamat IP (per menit & per hari) + batas global per menit."""

    def __init__(self, per_minute: int, per_day: int, global_per_minute: int) -> None:
        self.per_minute, self.per_day, self.global_per_minute = per_minute, per_day, global_per_minute
        self._ip: dict[str, tuple[deque, deque]] = {}
        self._global: deque = deque()
        self._lock = threading.Lock()

    @staticmethod
    def _trim(q: deque, older_than: float) -> None:
        while q and q[0] < older_than:
            q.popleft()

    def check(self, ip: str) -> str | None:
        """None bila boleh lanjut, atau pesan penolakan."""
        now = time.time()
        with self._lock:
            if len(self._ip) > 20000:  # buang IP yang sudah lama tidak aktif
                for k in [k for k, (_, d) in self._ip.items() if not d or d[-1] < now - 86400]:
                    del self._ip[k]
            minute, day = self._ip.setdefault(ip, (deque(), deque()))
            self._trim(minute, now - 60)
            self._trim(day, now - 86400)
            self._trim(self._global, now - 60)
            if self.per_day and len(day) >= self.per_day:
                return "Batas pertanyaan harian untuk perangkat ini sudah tercapai. Coba lagi besok."
            if self.per_minute and len(minute) >= self.per_minute:
                wait = int(60 - (now - minute[0])) + 1
                return f"Terlalu banyak pertanyaan dalam waktu singkat. Coba lagi dalam {wait} detik."
            if self.global_per_minute and len(self._global) >= self.global_per_minute:
                return "Server sedang ramai. Coba lagi dalam satu menit."
            minute.append(now)
            day.append(now)
            self._global.append(now)
        return None


limiter = RateLimiter(
    int(LIMITS.get("per_ip_per_minute", 6)), int(LIMITS.get("per_ip_per_day", 60)),
    int(LIMITS.get("global_per_minute", 30)),
)


def client_ip(request: Request) -> str:
    hops = [h.strip() for h in request.headers.get("x-forwarded-for", "").split(",") if h.strip()]
    if TRUSTED_PROXY_HOPS and hops:
        return hops[-min(TRUSTED_PROXY_HOPS, len(hops))]
    peer = request.scope.get("client")
    return peer[0] if peer else "?"


# ---------------------------------------------------------------- aplikasi
@asynccontextmanager
async def lifespan(app: FastAPI):
    global svc, jobs
    svc = RAGService(CFG)
    jobs = AdminJobs(svc)
    if not svc.llm.configured:
        log.warning("Belum ada API key layanan AI (GEMINI_API_KEY / HELIPOD_AI_KEY) — chat menolak permintaan.")
    else:
        log.info("LLM: %s", " -> ".join(p.describe() for p in svc.llm.active))
    if ADMIN_TOKEN and len(ADMIN_TOKEN) < MIN_TOKEN_LEN:
        log.warning("ADMIN_TOKEN terlalu pendek (minimal %d karakter); panel admin dimatikan.", MIN_TOKEN_LEN)

    def warm() -> None:
        try:
            if (CFG.get("server") or {}).get("warmup", True):
                t = time.perf_counter()
                info = svc.warmup()
                log.info("Model siap dalam %.1fs %s", time.perf_counter() - t, info)
        finally:
            _ready.set()

    threading.Thread(target=warm, name="warmup", daemon=True).start()
    yield
    jobs.close()
    await svc.close()


app = FastAPI(title="SIA UGM — Asisten Informasi Akademik", version="1.0.0", lifespan=lifespan,
              docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


# Semua aset dari server sendiri (tanpa CDN). Gaya inline diizinkan untuk kotak sorotan di penampil PDF;
# skrip tidak: XSS tidak bisa menjalankan skrip sisipan untuk mencuri token admin dari sessionStorage.
_CSP = ("default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
        "connect-src 'self'; font-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; "
        "frame-ancestors 'none'")


def _is_public_host(host: str | None) -> bool:
    if not host or host == "localhost" or host.endswith(".localhost"):
        return False
    try:
        ipaddress.ip_address(host.strip("[]"))
        return False
    except ValueError:
        return True


@app.middleware("http")
async def security_headers(request: Request, call_next):
    resp = await call_next(request)
    h = resp.headers
    h.setdefault("X-Content-Type-Options", "nosniff")
    h.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    h.setdefault("X-Frame-Options", "DENY")
    h.setdefault("Cross-Origin-Opener-Policy", "same-origin")
    h.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=(), payment=()")
    if h.get("content-type", "").startswith("text/html"):
        h.setdefault("Content-Security-Policy", _CSP)
    # HSTS hanya untuk domain sungguhan lewat HTTPS (bukan localhost/IP saat uji coba).
    if request.url.scheme == "https" and _is_public_host(request.url.hostname):
        h.setdefault("Strict-Transport-Security", "max-age=31536000")
    return resp


def S() -> RAGService:
    if svc is None:
        raise HTTPException(503, "Server belum siap")
    return svc


_PAGES = {"index.html": ("app.css", "app.js"), "admin.html": ("app.css", "admin.css", "admin.js")}
_page_cache: dict[str, dict[str, Any]] = {}


def _page_html(page: str) -> str:
    """Halaman HTML dengan ?v=<hash> pada CSS/JS, agar browser tidak memakai versi lama setelah update."""
    assets = _PAGES[page]
    files = [STATIC / page] + [STATIC / a for a in assets]
    key = tuple(f.stat().st_mtime_ns for f in files)
    cache = _page_cache.setdefault(page, {})
    if cache.get("key") != key:
        html = files[0].read_text(encoding="utf-8")
        for name, f in zip(assets, files[1:]):
            v = hashlib.sha256(f.read_bytes()).hexdigest()[:10]
            html = html.replace(f'"/static/{name}"', f'"/static/{name}?v={v}"')
        cache.update(key=key, html=html)
    return cache["html"]


@app.get("/", include_in_schema=False)
def index():
    return HTMLResponse(_page_html("index.html"), headers={"Cache-Control": "no-cache"})


@app.get("/fakultas/{slug}", include_in_schema=False)
def index_fakultas(slug: str):
    if slug not in {f["slug"] for f in S().fakultas}:
        raise HTTPException(404, "Fakultas tidak ditemukan")
    return index()


@app.get("/fakultas/{slug}/{prodi}", include_in_schema=False)
def index_prodi(slug: str, prodi: str):
    try:
        S().prodi_focus(slug, prodi)
    except ValueError:
        raise HTTPException(404, "Program studi tidak ditemukan") from None
    return index()


@app.get("/api/health")
def health():
    s = S()
    stats = [s.kb(n).stats() for n in s.scope()]
    return {
        "status": "ok" if _ready.is_set() else "starting",
        "llm": {"configured": s.llm.configured, "model": s.llm.model, "fallback_models": s.llm.fallback_models,
                "penyedia": [p.name for p in s.llm.active]},
        "documents": sum(st["n_documents"] for st in stats),
        "chunks": sum(st["n_chunks"] for st in stats),
        "fakultas_berisi": sum(1 for st in stats[1:] if st["n_documents"]),
        "limits": {"max_question_chars": int(LIMITS.get("max_question_chars", 600))},
        "kontak": {"email": CONTACT_EMAIL or None},
    }


@app.get("/api/fakultas")
def list_fakultas():
    s = S()
    return {"fakultas": [{**f, "n_documents": s.kb(collection_of(f["slug"])).stats()["n_documents"]}
                         for f in s.fakultas]}


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    fakultas: str | None = Field(None, max_length=64)
    prodi: str | None = Field(None, max_length=96)


@app.post("/api/chat")
async def chat(req: ChatRequest, request: Request):
    s = S()
    q = " ".join(req.question.split())
    max_chars = int(LIMITS.get("max_question_chars", 600))
    if not q:
        return JSONResponse({"error": "Pertanyaan kosong."}, status_code=400)
    if len(q) > max_chars:
        return JSONResponse({"error": f"Pertanyaan terlalu panjang (maksimal {max_chars} karakter)."}, status_code=400)
    try:
        collections = s.scope(req.fakultas or None, req.prodi or None)
        prodi = s.prodi_focus(req.fakultas, req.prodi)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    if not s.llm.configured:
        return JSONResponse({"error": "Server belum dikonfigurasi (API key layanan AI belum diisi)."}, status_code=503)
    if not _ready.is_set():
        return JSONResponse({"error": "Server baru dinyalakan dan sedang memuat model. Coba lagi sebentar."},
                            status_code=503)
    denied = limiter.check(client_ip(request))
    if denied:
        return JSONResponse({"error": denied}, status_code=429)

    async def ndjson():
        async for ev in s.answer_stream(q, collections=collections, prodi=prodi):
            if ev["type"] == "done":
                log.info("chat %s selesai %.0f ms, sumber dikutip=%s, ditolak=%s, token=%s", ev["request_id"],
                         ev["total_ms"], ev["cited"], ev["refused"], ev["llm"].get("completion_tokens"))
            yield json.dumps(ev, ensure_ascii=False) + "\n"

    return StreamingResponse(ndjson(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


# ---------------------------------------------------------------- dokumen sumber
def _kb(name: str | None) -> KnowledgeBase:
    s = S()
    name = name or s.default_collection
    if not s.is_public_collection(name) or not s.has_collection(name):
        raise HTTPException(404, "Koleksi tidak ditemukan")
    return s.kb(name)


def _describe(kb: KnowledgeBase, doc: dict[str, Any], path: Path | None) -> dict[str, Any]:
    return {**sumber.describe_doc(doc, path), "kb": kb.name, "fakultas": S().kb_label(kb.name)}


def _doc_or_404(doc_id: int, kb_name: str | None) -> tuple[KnowledgeBase, dict[str, Any], Path | None]:
    kb = _kb(kb_name)
    doc = kb.get_document(doc_id)
    if doc is None:
        raise HTTPException(404, "Dokumen tidak ditemukan")
    return kb, doc, kb.file_of(doc.get("file_path"))


@app.get("/api/dokumen")
def list_documents(fakultas: str | None = None, prodi: str | None = None):
    s = S()
    try:
        names = s.scope(fakultas or None, prodi or None)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    out: list[dict[str, Any]] = []
    copies: dict[str, list[str]] = {}  # salinan dokumen yang sama di beberapa koleksi -> tampil sekali
    for name in names:
        kb = s.kb(name)
        for d in kb.list_documents():
            key = d.get("sha256") or d.get("doc_key")
            if key in copies:
                copies[key].append(kb.name)
                continue
            copies[key] = [kb.name]
            info = _describe(kb, d, kb.file_of(d.get("file_path")))
            info["n_chunks"] = d.get("n_chunks")
            info["_key"] = key
            out.append(info)
    for info in out:
        kbs = copies[info.pop("_key")]
        if len(kbs) > 1:
            info["fakultas"] = s.merged_label(kbs)
    return {"documents": out}


@app.get("/api/dokumen/{doc_id}")
def get_document(doc_id: int, kb: str | None = None):
    k, doc, path = _doc_or_404(doc_id, kb)
    info = _describe(k, doc, path)
    info["page_ratios"] = sumber.page_ratios(path) if info["has_pdf"] else []
    return info


# Render halaman memakai CPU yang sama dengan retrieval chat; scroll cepat di penampil tidak boleh
# membuat puluhan render berjalan bersamaan.
_render_sem = asyncio.Semaphore(int(VIEWER.get("max_concurrent_render", 2)))


@app.get("/api/dokumen/{doc_id}/halaman/{page}.png")
async def page_png(doc_id: int, page: int, w: int | None = None, kb: str | None = None):
    _, _, path = _doc_or_404(doc_id, kb)
    if not sumber.is_pdf(path):
        raise HTTPException(404, "Dokumen ini tidak memiliki berkas PDF")
    width = int(w or VIEWER.get("page_width", 1000))
    width = max(320, min(width, int(VIEWER.get("max_page_width", 1600))))
    width = (width // 80) * 80  # bulatkan agar cache efektif
    try:
        async with _render_sem:
            png = await run_in_threadpool(sumber.render_page, path, page, width)
    except IndexError as exc:
        raise HTTPException(404, str(exc)) from exc
    return Response(png, media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/dokumen/{doc_id}/pdf")
def document_pdf(doc_id: int, kb: str | None = None):
    _, doc, path = _doc_or_404(doc_id, kb)
    if not sumber.is_pdf(path):
        raise HTTPException(404, "Dokumen ini tidak memiliki berkas PDF")
    name = "".join(c if c.isalnum() or c in " ._-" else "_" for c in doc["title"])[:100].strip() or "dokumen"
    return FileResponse(path, media_type="application/pdf", filename=f"{name}.pdf",
                        content_disposition_type="inline", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/sumber/{chunk_id}")
async def source_chunk(chunk_id: int, kb: str | None = None):
    k = _kb(kb)
    row = k.get_chunk(chunk_id)
    if row is None:
        raise HTTPException(404, "Potongan sumber tidak ditemukan")
    path = k.file_of(row.get("file_path"))
    info = _describe(k, row, path)
    info["page_ratios"] = await run_in_threadpool(sumber.page_ratios, path) if info["has_pdf"] else []
    highlights: dict[int, list] = {}
    if info["has_pdf"]:
        highlights = await run_in_threadpool(
            sumber.chunk_boxes, path, chunk_id, row["text"], row["page_start"], row["page_end"], info["n_pages"]
        )
    return {
        **info,
        "chunk_id": chunk_id,
        "page_start": row["page_start"],
        "page_end": row["page_end"],
        "focus_page": sumber.focus_page(highlights, row["page_start"]),
        "text": row["text"],
        "highlights": {str(pg): v for pg, v in highlights.items()},
    }


# ---------------------------------------------------------------- panel admin
_admin_fail: dict[str, deque] = {}
_SAFE_NAME = re.compile(r"[^\w.\- ()]+", re.UNICODE)


def require_admin(request: Request) -> None:
    if not ADMIN_TOKEN or len(ADMIN_TOKEN) < MIN_TOKEN_LEN:
        raise HTTPException(503, f"Panel admin belum diaktifkan. Isi ADMIN_TOKEN (minimal {MIN_TOKEN_LEN} karakter) "
                                 "di .env lalu jalankan ulang server.")
    ip, now = client_ip(request), time.time()
    fails = _admin_fail.setdefault(ip, deque())
    while fails and fails[0] < now - 900:
        fails.popleft()
    if len(fails) >= 10:
        raise HTTPException(429, "Terlalu banyak percobaan token yang salah. Coba lagi 15 menit lagi.")
    auth = request.headers.get("authorization", "")
    if not token_ok(auth[7:].strip() if auth[:7].lower() == "bearer " else "", ADMIN_TOKEN):
        fails.append(now)
        raise HTTPException(401, "Token admin salah.")


def J() -> AdminJobs:
    if jobs is None:
        raise HTTPException(503, "Server belum siap")
    return jobs


def _admin_kb(kb: str | None) -> str:
    name = kb or S().default_collection
    if not S().is_public_collection(name):
        raise HTTPException(400, "Koleksi tidak dikenal.")
    return name


def _admin_existing_kb(kb: str | None) -> str:
    name = _admin_kb(kb)
    if not S().has_collection(name):
        raise HTTPException(404, "Koleksi ini belum berisi dokumen.")
    return name


def _collections() -> list[dict[str, Any]]:
    s = S()
    out = []
    for name in s.scope():
        st = s.kb(name).stats()
        out.append({"name": name, "label": s.kb_label(name) or "Universitas (semua fakultas)",
                    "n_documents": st["n_documents"], "n_chunks": st["n_chunks"], "index_stale": st["index_stale"]})
    return out


@app.get("/admin", include_in_schema=False)
def admin_page():
    return HTMLResponse(_page_html("admin.html"), headers={"Cache-Control": "no-store", "X-Robots-Tag": "noindex"})


@app.get("/api/admin/status", dependencies=[Depends(require_admin)])
def admin_status():
    fakultas = [{k: f[k] for k in ("slug", "nama", "label", "prodi")} for f in S().fakultas]
    return {"koleksi": _collections(), "fakultas": fakultas, "kategori": CATEGORIES, "jobs": J().jobs(),
            "max_upload_mb": int(ADMIN.get("max_upload_mb", 60))}


@app.get("/api/admin/tugas", dependencies=[Depends(require_admin)])
def admin_jobs():
    return {"jobs": J().jobs(), "koleksi": _collections()}


@app.get("/api/admin/dokumen", dependencies=[Depends(require_admin)])
def admin_documents(kb: str | None = None):
    name = _admin_kb(kb)
    if not S().has_collection(name):  # koleksi prodi yang belum pernah diisi
        return {"kb": name, "documents": []}
    k = S().kb(name)
    docs = [{**d, "has_pdf": k.file_of(d.get("file_path")) is not None} for d in k.list_documents()]
    return {"kb": k.name, "documents": docs[::-1]}


@app.post("/api/admin/unggah", dependencies=[Depends(require_admin)])
async def admin_upload(request: Request, kb: str | None = None, nama: str = "dokumen.pdf", judul: str = "",
                       kategori: str = "", url: str = ""):
    name = _admin_kb(kb)
    if kategori and kategori not in CATEGORIES:
        raise HTTPException(400, "Kategori tidak dikenal.")
    url = url.strip()
    if url and not re.match(r"^https?://\S+$", url):
        raise HTTPException(400, "URL sumber harus diawali http:// atau https://.")
    filename = _SAFE_NAME.sub("_", Path(nama).name).strip() or "dokumen.pdf"
    if not filename.lower().endswith(".pdf"):
        filename += ".pdf"
    limit = int(ADMIN.get("max_upload_mb", 60)) * 1024 * 1024
    fd, tmp = tempfile.mkstemp(prefix="siaugm-unggah-", suffix=".pdf")
    size, head = 0, b""
    try:
        with os.fdopen(fd, "wb") as f:
            async for part in request.stream():
                size += len(part)
                if size > limit:
                    raise HTTPException(413, f"Berkas terlalu besar (maksimal {limit // 1048576} MB).")
                if len(head) < 1024:
                    head += part[: 1024 - len(head)]
                f.write(part)
        if not size:
            raise HTTPException(400, "Berkas kosong.")
        if not is_pdf(head):
            raise HTTPException(400, "Berkas bukan PDF.")
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    job = J().submit_upload(name, Path(tmp), filename, title=" ".join(judul.split())[:300] or None,
                            category=kategori or None, source_url=url or None)
    log.info("admin: unggah %s (%d KB) ke %s -> tugas %s", filename, size // 1024, name, job.id)
    return {"job": job.view()}


@app.delete("/api/admin/dokumen/{doc_id}", dependencies=[Depends(require_admin)])
def admin_delete(doc_id: int, kb: str | None = None):
    name = _admin_existing_kb(kb)
    try:
        job = J().submit_delete(name, doc_id)
    except KeyError:
        raise HTTPException(404, "Dokumen tidak ditemukan") from None
    log.info("admin: hapus %s#%d -> tugas %s", name, doc_id, job.id)
    return {"job": job.view()}


@app.post("/api/admin/pindah/{doc_id}", dependencies=[Depends(require_admin)])
def admin_move(doc_id: int, ke: str, kb: str | None = None):
    name, target = _admin_existing_kb(kb), _admin_kb(ke)
    if target == name:
        raise HTTPException(400, "Koleksi asal dan tujuan sama.")
    try:
        job = J().submit_move(name, doc_id, target)
    except KeyError:
        raise HTTPException(404, "Dokumen tidak ditemukan") from None
    log.info("admin: pindah %s#%d -> %s, tugas %s", name, doc_id, target, job.id)
    return {"job": job.view()}


@app.post("/api/admin/salin/{doc_id}", dependencies=[Depends(require_admin)])
def admin_copy(doc_id: int, ke: list[str] = Query(...), kb: str | None = None):
    name = _admin_existing_kb(kb)
    targets = list(dict.fromkeys(_admin_kb(t) for t in ke))
    if not targets or len(targets) > 40:
        raise HTTPException(400, "Pilih 1–40 koleksi tujuan.")
    if name in targets:
        raise HTTPException(400, "Koleksi asal tidak bisa menjadi tujuan salinan.")
    try:
        job = J().submit_copy(name, doc_id, targets)
    except KeyError:
        raise HTTPException(404, "Dokumen tidak ditemukan") from None
    log.info("admin: salin %s#%d -> %s, tugas %s", name, doc_id, ", ".join(targets), job.id)
    return {"job": job.view()}


@app.post("/api/admin/indeks", dependencies=[Depends(require_admin)])
def admin_reindex(kb: str | None = None):
    return {"job": J().submit_reindex(_admin_existing_kb(kb)).view()}


if __name__ == "__main__":
    import uvicorn

    # X-Forwarded-Proto dari proxy dipakai untuk skema (https); IP pengunjung dihitung client_ip().
    uvicorn.run("app:app", host=SERVER.get("host", "0.0.0.0"), port=int(SERVER.get("port", 7860)),
                proxy_headers=TRUSTED_PROXY_HOPS > 0, forwarded_allow_ips="*", server_header=False)
