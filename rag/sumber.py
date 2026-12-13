"""Penampil sumber: render halaman PDF asli + lokasi potongan (chunk) yang dikutip.

Teks chunk berasal dari ekstraksi + cleaning PDF (spasi dirapikan, header/footer
berulang dibuang, kata terpotong tanda hubung disambung), jadi posisinya dicari
ulang di halaman: kata-kata halaman (PyMuPDF ``get_text("words")``) disejajarkan
dengan kata-kata chunk memakai ``difflib.SequenceMatcher``. Kata yang cocok
digabung per baris menjadi kotak sorotan (koordinat relatif 0..1 terhadap halaman).
"""

from __future__ import annotations

import re
import threading
import unicodedata
from collections import OrderedDict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from .pdftext import page_text

try:
    import pymupdf
except ImportError:  # PyMuPDF versi lama
    import fitz as pymupdf  # type: ignore

_WORD_RE = re.compile(r"[\w]+", re.UNICODE)
_BREADCRUMB_RE = re.compile(r"^\[Bagian:[^\n]*\]\n")
_SOLID_BLOCK = 5    # blok cocok >= 5 kata selalu dipercaya
_NEAR_TOKENS = 12   # blok lebih pendek hanya dipakai bila berjarak <= 12 kata dari blok cocok lain


def _norm_tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower()
    return _WORD_RE.findall(text)


class _LRU:
    def __init__(self, size: int) -> None:
        self.size = size
        self._d: OrderedDict = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            if key in self._d:
                self._d.move_to_end(key)
                return self._d[key]
        return None

    def put(self, key, val) -> None:
        with self._lock:
            self._d[key] = val
            self._d.move_to_end(key)
            while len(self._d) > self.size:
                self._d.popitem(last=False)


_PAGES = _LRU(48)       # PNG halaman (bytes)
_BOXES = _LRU(512)      # kotak sorotan per chunk
_COUNTS = _LRU(256)     # jumlah halaman per berkas
_RATIOS = _LRU(64)      # rasio tinggi/lebar tiap halaman per berkas


def page_count(path: Path) -> int:
    key = (str(path), path.stat().st_mtime)
    n = _COUNTS.get(key)
    if n is None:
        with pymupdf.open(str(path)) as doc:
            n = len(doc)
        _COUNTS.put(key, n)
    return n


def page_ratios(path: Path) -> list[float]:
    """Tinggi/lebar tiap halaman (urut). Penampil memakainya untuk menyiapkan tempat setiap halaman
    sebelum gambarnya dimuat, agar posisi scroll tidak melompat saat halaman di atasnya selesai dimuat."""
    key = (str(path), path.stat().st_mtime)
    got = _RATIOS.get(key)
    if got is None:
        with pymupdf.open(str(path)) as doc:
            got = [round(pg.rect.height / max(pg.rect.width, 1.0), 4) for pg in doc]
        _RATIOS.put(key, got)
    return got


def render_page(path: Path, page: int, width: int) -> bytes:
    """PNG halaman `page` (1-based) dengan lebar `width` piksel."""
    key = (str(path), path.stat().st_mtime, page, width)
    png = _PAGES.get(key)
    if png is not None:
        return png
    with pymupdf.open(str(path)) as doc:
        if not 1 <= page <= len(doc):
            raise IndexError(f"halaman {page} di luar rentang 1..{len(doc)}")
        pg = doc[page - 1]
        zoom = width / max(pg.rect.width, 1.0)
        pix = pg.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
        png = pix.tobytes("png")
    _PAGES.put(key, png)
    return png


def _page_boxes(pg, chunk_tokens: list[str]) -> list[list[float]]:
    words = page_text(pg, "words", sort=True)  # (x0, y0, x1, y1, kata, blok, baris, no_kata)
    toks: list[str] = []
    owner: list[int] = []
    for wi, w in enumerate(words):
        for t in _norm_tokens(w[4]):
            toks.append(t)
            owner.append(wi)
    if not toks or not chunk_tokens:
        return []
    sm = SequenceMatcher(None, toks, chunk_tokens, autojunk=False)
    matched = [False] * len(toks)
    blocks = [b for b in sm.get_matching_blocks() if b.size >= 3]
    # Blok pendek yang menyendiri di halaman biasanya frasa umum yang kebetulan sama
    # (mis. "Universitas Gadjah Mada" di daftar tembusan), bukan bagian chunk.
    if len(blocks) > 1:
        def near(b, o) -> bool:
            return o is not b and max(o.a - (b.a + b.size), b.a - (o.a + o.size)) <= _NEAR_TOKENS

        blocks = [b for b in blocks if b.size >= _SOLID_BLOCK or any(near(b, o) for o in blocks)]
    for b in blocks:
        for i in range(b.a, b.a + b.size):
            matched[i] = True
    # tutup celah kecil (kata yang berubah karena cleaning) di antara dua blok cocok
    idx = [i for i, m in enumerate(matched) if m]
    for a, b in zip(idx, idx[1:]):
        if 1 < b - a <= 4:
            for i in range(a + 1, b):
                matched[i] = True
    hit_words = sorted({owner[i] for i, m in enumerate(matched) if m})
    if not hit_words:
        return []
    W, H = float(pg.rect.width), float(pg.rect.height)
    lines: dict[tuple[int, int], list[float]] = {}
    for wi in hit_words:
        x0, y0, x1, y1, _, blk, ln, _ = words[wi]
        key = (blk, ln)
        if key in lines:
            r = lines[key]
            r[0], r[1], r[2], r[3] = min(r[0], x0), min(r[1], y0), max(r[2], x1), max(r[3], y1)
        else:
            lines[key] = [x0, y0, x1, y1]
    boxes = [[round(r[0] / W, 4), round(r[1] / H, 4), round(r[2] / W, 4), round(r[3] / H, 4)]
             for r in sorted(lines.values(), key=lambda r: (r[1], r[0]))]
    return boxes


def chunk_boxes(path: Path, chunk_id: int, text: str, page_start: int | None, page_end: int | None,
                n_pages: int) -> dict[int, list[list[float]]]:
    """{halaman: [[x0, y0, x1, y1], ...]} lokasi teks chunk di PDF (koordinat relatif)."""
    if not page_start:
        return {}
    key = (str(path), path.stat().st_mtime, chunk_id)
    got = _BOXES.get(key)
    if got is not None:
        return got
    # Awalan "[Bagian: BAB › Pasal]" adalah konteks sintetis, bukan teks di halaman itu; bila ikut
    # dicocokkan, judul bagian di tempat lain pada halaman bisa ikut tersorot.
    tokens = _norm_tokens(_BREADCRUMB_RE.sub("", text, count=1))
    out: dict[int, list[list[float]]] = {}
    lo = max(1, int(page_start))
    hi = min(n_pages, int(page_end or page_start))
    with pymupdf.open(str(path)) as doc:
        for p in range(lo, hi + 1):
            boxes = _page_boxes(doc[p - 1], tokens)
            if boxes:
                out[p] = boxes
    _BOXES.put(key, out)
    return out


def focus_page(highlights: dict[int, list[list[float]]], default: int | None) -> int | None:
    """Halaman yang dibuka pertama: yang sorotannya paling luas, yaitu tempat sebagian besar isi
    chunk berada. Chunk lintas halaman sering hanya punya 1–2 baris (sisa overlap) di halaman
    awalnya, jadi `page_start` belum tentu halaman yang relevan. Seri -> halaman paling awal."""
    if not highlights:
        return default

    def area(p: int) -> float:
        return sum((b[2] - b[0]) * (b[3] - b[1]) for b in highlights[p])

    return max(sorted(highlights), key=area)


def is_pdf(path: Path | None) -> bool:
    if path is None or path.suffix.lower() != ".pdf":
        return False
    with path.open("rb") as f:
        return f.read(5) == b"%PDF-"


def describe_doc(doc: dict[str, Any], path: Path | None) -> dict[str, Any]:
    pdf = is_pdf(path)
    return {
        "doc_id": doc["doc_id"] if "doc_id" in doc else doc["id"],  # baris chunk punya keduanya
        "title": doc["title"],
        "category": doc.get("category"),
        "source_url": doc.get("source_url"),
        "source_type": doc.get("source_type"),
        "has_pdf": pdf,
        "n_pages": page_count(path) if pdf else None,
    }
