"""Ingestion (khusus admin): file / hasil scraper -> parsing -> cleaning -> chunking -> simpan ke KB.

Berkas asli selalu disalin ke ``data/kb/<koleksi>/files/`` agar penampil sumber
bisa menampilkan halaman PDF aslinya.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from pathlib import Path
from typing import Any, Callable, Iterable

from .config import ROOT
from .loaders import SUPPORTED_EXT, ParsedDocument, parse_bytes, parse_pdf, sha256_bytes
from .store import KnowledgeBase
from .text import chunk_pages

log = logging.getLogger(__name__)


def _safe_filename(name: str) -> str:
    name = Path(name).name
    name = re.sub(r"[^A-Za-z0-9._\-]+", "_", name).strip("._") or "dokumen"
    return name[:120]


def ingest_parsed(
    kb: KnowledgeBase,
    parsed: ParsedDocument,
    *,
    doc_key: str,
    chunk_cfg: dict[str, int],
    source_url: str | None = None,
    category: str | None = None,
    file_path: str | None = None,
    sha256: str | None = None,
    extra_meta: dict | None = None,
    chunks: list | None = None,
) -> dict[str, Any]:
    chunks = chunk_pages(parsed.pages, **chunk_cfg) if chunks is None else chunks
    if not chunks:
        return {"status": "skipped", "title": parsed.title, "reason": "tidak ada teks yang bisa diekstrak",
                "warnings": parsed.warnings}
    doc_id = kb.add_document(
        doc_key=doc_key,
        title=parsed.title,
        chunks=chunks,
        source_url=source_url,
        source_type=parsed.source_type,
        category=category,
        file_path=file_path,
        sha256=sha256,
        n_pages=int(parsed.meta.get("n_pages_total") or len(parsed.pages)),
        n_chars=parsed.n_chars,
        meta={**parsed.meta, **(extra_meta or {}), "warnings": parsed.warnings},
    )
    return {"status": "ok", "doc_id": doc_id, "title": parsed.title, "n_chunks": len(chunks),
            "n_chars": parsed.n_chars, "warnings": parsed.warnings}


def _store_copy(kb: KnowledgeBase, data: bytes | None, src: Path | None, sha: str, filename: str) -> str:
    """Simpan salinan berkas asli di files/ dan kembalikan NAMA berkasnya (relatif)."""
    name = f"{sha[:12]}_{_safe_filename(filename)}"
    dest = kb.files_dir / name
    if not dest.exists():
        if data is not None:
            dest.write_bytes(data)
        elif src is not None:
            shutil.copy2(src, dest)
    return name


def ingest_bytes(
    kb: KnowledgeBase,
    data: bytes,
    filename: str,
    *,
    chunk_cfg: dict[str, int],
    title: str | None = None,
    category: str | None = None,
    source_url: str | None = None,
    content_type: str | None = None,
) -> dict[str, Any]:
    sha = sha256_bytes(data)
    parsed = parse_bytes(data, filename, content_type=content_type, url=source_url, title=title)
    chunks = chunk_pages(parsed.pages, **chunk_cfg)
    doc_key = f"url:{source_url}" if source_url else f"sha:{sha[:24]}"
    replaced = kb.has_doc_key(doc_key)
    # Salinan berkas hanya disimpan bila ada teksnya (PDF hasil scan tanpa teks tidak meninggalkan sampah).
    file_path = _store_copy(kb, data, None, sha, filename) if chunks else None
    res = ingest_parsed(kb, parsed, doc_key=doc_key, chunk_cfg=chunk_cfg, source_url=source_url,
                        category=category, file_path=file_path, sha256=sha, chunks=chunks)
    res.update(filename=filename, n_pages=int(parsed.meta.get("n_pages_total") or len(parsed.pages)),
               replaced=replaced and res["status"] == "ok")
    return res


def ingest_clean_json(kb: KnowledgeBase, path: str | Path, *, chunk_cfg: dict[str, int]) -> dict[str, Any]:
    """Ingest dokumen hasil scraper (data/scrape/clean/*.json) beserta salinan berkas mentahnya."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    parsed = ParsedDocument(
        title=d["title"],
        pages=[(p.get("page"), p["text"]) for p in d.get("pages", [])],
        source_type=d.get("source_type", "html"),
        warnings=d.get("warnings", []),
        meta={"fetched_at": d.get("fetched_at"), "n_pages_total": (d.get("stats") or {}).get("n_pages_total")},
    )
    file_path = None
    raw = Path(d["raw_path"]) if d.get("raw_path") else None
    if raw is not None and not raw.is_absolute():
        raw = ROOT / raw
    if raw is not None and raw.is_file():
        file_path = _store_copy(kb, None, raw, d.get("sha256") or sha256_bytes(raw.read_bytes()), raw.name)
    res = ingest_parsed(kb, parsed, doc_key=d.get("doc_key") or f"url:{d.get('url')}", chunk_cfg=chunk_cfg,
                        source_url=d.get("url"), category=d.get("category"), sha256=d.get("sha256"),
                        file_path=file_path)
    res["path"] = str(path)
    return res


def rechunk_pdfs(
    kb: KnowledgeBase, *, chunk_cfg: dict[str, int], dry_run: bool = False,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Proses ulang semua dokumen PDF dari salinan aslinya di files/ dengan aturan cleaning &
    chunking saat ini. Hanya dokumen yang chunk-nya berubah yang diganti (id dokumen tetap).
    Jalankan rebuild indeks sesudahnya."""
    say = log_fn or log.info
    changed: list[int] = []
    for d in kb.list_documents():
        path = kb.file_of(d.get("file_path"))
        if d.get("source_type") != "pdf" or path is None:
            continue
        parsed = parse_pdf(path.read_bytes(), path.name)
        new = chunk_pages(parsed.pages, **chunk_cfg)
        old = kb.doc_chunks(d["id"], limit=1_000_000)
        same = [(c["text"], c["page_start"], c["page_end"]) for c in old] == [
            (c.text, c.page_start, c.page_end) for c in new]
        if same:
            continue
        changed.append(d["id"])
        say(f"  doc {d['id']}: {len(old)} -> {len(new)} chunk  {d['title'][:70]}")
        if not dry_run and new:
            kb.replace_chunks(d["id"], new, n_chars=parsed.n_chars)
    return {"changed": changed, "dry_run": dry_run}


def iter_input_files(paths: Iterable[str | Path]) -> list[Path]:
    out: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            out.extend(sorted(f for f in p.rglob("*")
                              if f.is_file() and (f.suffix.lower() in SUPPORTED_EXT or f.suffix == ".json")))
        elif p.is_file():
            out.append(p)
    return out


def ingest_paths(
    kb: KnowledgeBase,
    paths: Iterable[str | Path],
    *,
    chunk_cfg: dict[str, int],
    category: str | None = None,
    log_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    say = log_fn or log.info
    files = iter_input_files(paths)
    results = []
    for f in files:
        try:
            if f.suffix == ".json":
                res = ingest_clean_json(kb, f, chunk_cfg=chunk_cfg)
            else:
                res = ingest_bytes(kb, f.read_bytes(), f.name, chunk_cfg=chunk_cfg, category=category)
        except Exception as exc:  # noqa: BLE001
            res = {"status": "error", "path": str(f), "error": str(exc)}
        say(f"[{res['status']}] {res.get('title') or f.name}: {res.get('n_chunks', res.get('error', ''))}")
        results.append(res)
    return {
        "files": len(files),
        "ok": sum(r["status"] == "ok" for r in results),
        "n_chunks": sum(r.get("n_chunks", 0) for r in results),
        "results": results,
    }
