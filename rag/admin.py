"""Panel admin: antrean tugas unggah PDF / hapus / pindahkan / salin dokumen / bangun ulang indeks.

Satu thread pekerja memproses tugas berurutan, jadi pembangunan indeks tidak pernah berjalan
bersamaan. Unggahan: PDF -> ekstraksi teks + cleaning + chunking (rag/ingest.py) -> embedding
chunk baru -> indeks koleksi ditukar secara atomik, sehingga chatbot langsung memakai dokumen
baru tanpa restart.

Status tugas disimpan di memori (hilang saat server restart); dokumen dan indeks tersimpan di
disk. Bila server mati di tengah tugas, koleksinya ditandai "indeks belum mutakhir" di panel dan
bisa dibangun ulang dari sana.
"""

from __future__ import annotations

import hmac
import logging
import queue
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from .ingest import ingest_bytes

log = logging.getLogger(__name__)

STAGES = {
    "antre": "Menunggu giliran",
    "ekstrak": "Membaca PDF dan memotong teks",
    "embed": "Membuat embedding",
    "hapus": "Menghapus dokumen",
    "pindah": "Memindahkan dokumen",
    "salin": "Menyalin dokumen",
    "selesai": "Selesai",
    "gagal": "Gagal",
}
MIN_TOKEN_LEN = 16
CATEGORIES = {
    "peraturan": "Peraturan", "kalender": "Kalender akademik", "ukt": "UKT & registrasi", "beasiswa": "Beasiswa",
    "penerimaan": "Penerimaan mahasiswa", "kurikulum": "Kurikulum", "berita": "Berita", "lainnya": "Lainnya",
}


def token_ok(given: str | None, expected: str | None) -> bool:
    """Bandingkan token admin secara constant-time. Token kosong/terlalu pendek = panel mati."""
    if not expected or len(expected) < MIN_TOKEN_LEN or not given:
        return False
    return hmac.compare_digest(given.encode("utf-8"), expected.encode("utf-8"))


def is_pdf(head: bytes) -> bool:
    return head.lstrip()[:5] == b"%PDF-"


class JobError(RuntimeError):
    """Kegagalan yang pesannya aman ditampilkan apa adanya di panel."""


@dataclass
class Job:
    id: str
    kind: str          # unggah | hapus | indeks | pindah | salin
    kb: str
    name: str          # nama berkas / judul dokumen
    status: str = "antre"
    done: int = 0
    total: int = 0
    message: str = ""
    result: dict[str, Any] = field(default_factory=dict)
    created: float = field(default_factory=time.time)
    finished: float | None = None

    def view(self) -> dict[str, Any]:
        return {**asdict(self), "label": STAGES.get(self.status, self.status)}


class AdminJobs:
    def __init__(self, svc, *, keep: int = 60) -> None:
        self.svc = svc
        self.keep = keep
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._q: queue.Queue[tuple[Job, Callable[[Job], None]] | None] = queue.Queue()
        self._thread = threading.Thread(target=self._run, name="admin-jobs", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------ antrean
    def _submit(self, kind: str, kb: str, name: str, fn: Callable[[Job], None]) -> Job:
        job = Job(id=uuid.uuid4().hex[:10], kind=kind, kb=kb, name=name)
        with self._lock:
            self._jobs[job.id] = job
            while len(self._jobs) > self.keep:  # buang tugas lama yang sudah selesai
                old = next((j for j in self._jobs.values() if j.finished), None)
                if old is None:
                    break
                del self._jobs[old.id]
        self._q.put((job, fn))
        return job

    def jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [j.view() for j in reversed(self._jobs.values())]

    def get(self, job_id: str) -> Job | None:
        return self._jobs.get(job_id)

    def busy(self) -> bool:
        return any(not j.finished for j in list(self._jobs.values()))

    def wait_idle(self, timeout: float = 60) -> bool:
        """Untuk tes: tunggu sampai semua tugas selesai."""
        end = time.monotonic() + timeout
        while self.busy():
            if time.monotonic() > end:
                return False
            time.sleep(0.05)
        return True

    def close(self) -> None:
        self._q.put(None)

    def _run(self) -> None:
        while True:
            item = self._q.get()
            if item is None:
                return
            job, fn = item
            try:
                fn(job)
                job.status = "selesai"
            except JobError as exc:
                job.status, job.message = "gagal", str(exc)
            except Exception as exc:  # noqa: BLE001
                log.exception("tugas admin %s (%s) gagal", job.id, job.kind)
                job.status, job.message = "gagal", f"Kesalahan server: {exc}"
            finally:
                job.finished = time.time()

    # ------------------------------------------------------------ jenis tugas
    def _reindex(self, job: Job, kb: str | None = None) -> None:
        job.status = "embed"
        job.done = job.total = 0

        def progress(done: int, total: int) -> None:
            job.done, job.total = done, total

        meta = self.svc.rebuild(kb or job.kb, progress=progress)
        job.result["n_chunks_indeks"] = int(meta.get("n_chunks", 0))

    def submit_upload(self, kb: str, path: Path, filename: str, *, title: str | None = None,
                      category: str | None = None, source_url: str | None = None) -> Job:
        """``path`` = berkas sementara berisi PDF; dihapus setelah diproses."""

        def run(job: Job) -> None:
            try:
                data = Path(path).read_bytes()
            finally:
                Path(path).unlink(missing_ok=True)
            job.status = "ekstrak"
            res = ingest_bytes(self.svc.ensure_collection(kb), data, filename, chunk_cfg=self.svc.chunk_cfg,
                               title=title or None, category=category or None, source_url=source_url or None,
                               content_type="application/pdf")
            if res["status"] != "ok":
                raise JobError("PDF ini tidak memiliki teks yang bisa dibaca (kemungkinan hasil scan), "
                               "jadi tidak bisa dipotong menjadi chunk.")
            job.name = res["title"]
            job.result = {k: res.get(k) for k in ("doc_id", "title", "n_chunks", "n_pages", "replaced", "warnings")}
            self._reindex(job)

        return self._submit("unggah", kb, filename, run)

    def submit_delete(self, kb: str, doc_id: int) -> Job:
        doc = self.svc.kb(kb).get_document(doc_id)
        if doc is None:
            raise KeyError(doc_id)

        def run(job: Job) -> None:
            job.status = "hapus"
            n = self.svc.kb(kb).delete_document(doc_id)
            job.result = {"doc_id": doc_id, "n_chunks_dihapus": n}
            self._reindex(job)

        return self._submit("hapus", kb, doc["title"], run)

    def submit_move(self, kb: str, doc_id: int, target: str) -> Job:
        """Pindahkan dokumen (mis. dari koleksi fakultas ke koleksi prodinya), lalu indeks kedua koleksi."""
        doc = self.svc.kb(kb).get_document(doc_id)
        if doc is None:
            raise KeyError(doc_id)

        def run(job: Job) -> None:
            job.status = "pindah"
            dst = self.svc.ensure_collection(target)
            try:
                new_id = self.svc.kb(kb).move_document(doc_id, dst)
            except KeyError:
                raise JobError("Dokumen sudah tidak ada di koleksi asal.") from None
            except FileExistsError:
                raise JobError("Dokumen yang sama sudah ada di koleksi tujuan.") from None
            job.result = {"doc_id": new_id, "ke": target}
            self._reindex(job, kb)
            self._reindex(job, target)

        return self._submit("pindah", kb, doc["title"], run)

    def submit_copy(self, kb: str, doc_id: int, targets: list[str]) -> Job:
        """Salin dokumen ke beberapa koleksi sekaligus (mis. panduan departemen ke tiap prodinya), lalu
        indeks tiap koleksi tujuan. Tujuan yang sudah berisi dokumen yang sama dilewati."""
        doc = self.svc.kb(kb).get_document(doc_id)
        if doc is None:
            raise KeyError(doc_id)

        def run(job: Job) -> None:
            job.status = "salin"
            copied: list[str] = []
            skipped: dict[str, str] = {}
            for target in targets:
                try:
                    self.svc.kb(kb).copy_document(doc_id, self.svc.ensure_collection(target))
                    copied.append(target)
                except FileExistsError:
                    skipped[target] = "sudah ada"
                except KeyError:
                    raise JobError("Dokumen sudah tidak ada di koleksi asal.") from None
            job.result = {"ke": copied, "dilewati": skipped}
            if not copied:
                raise JobError("Dokumen ini sudah ada di semua koleksi tujuan.")
            for target in copied:
                self._reindex(job, target)

        return self._submit("salin", kb, doc["title"], run)

    def submit_reindex(self, kb: str) -> Job:
        return self._submit("indeks", kb, "Bangun ulang indeks", self._reindex)
