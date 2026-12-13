"""Ekstraksi teks halaman PDF yang tahan terhadap font bermetrik rusak.

Beberapa PDF (mis. Buku Panduan Akademik S1 FKG) memakai font yang nilai ascender/descender-nya
tidak wajar: kotak tiap kata setinggi ±6x ukuran hurufnya. Akibatnya, saat diekstrak dengan
``sort=True``, baris-baris yang kotaknya saling tumpang tindih dianggap satu baris. Kata di ujung
baris jadi lengket ("yangdilaksanakan"), judul tercampur dengan paragraf ("KULIAHKuliah"), dan kotak
sorotan di penampil menutupi sekitar 4 baris sekaligus.

Opsi ``TOOLS.set_small_glyph_heights`` di PyMuPDF memakai ukuran font sebagai tinggi glyph. Opsi ini
memperbaiki halaman semacam itu, tetapi merusak halaman normal: sel tabel dua baris jadi lengket
("GeografiRegional"). Karena itu opsi hanya dinyalakan untuk halaman yang kotak hurufnya memang
terlalu tinggi. Opsi tersebut berlaku global untuk seluruh proses, jadi setiap ekstraksi teks
berjalan di bawah satu kunci.
"""

from __future__ import annotations

import threading

try:
    import pymupdf
except ImportError:  # PyMuPDF versi lama
    import fitz as pymupdf  # type: ignore

_LOCK = threading.Lock()
_TALL = 2.5         # kotak span > 2,5x ukuran font = metrik font rusak
_TALL_SHARE = 0.2   # halaman dianggap rusak bila >= 20% karakternya begitu


def tall_glyphs(page) -> bool:
    """True bila sebagian besar teks halaman punya kotak glyph jauh lebih tinggi dari ukuran fontnya.
    Pada KB saat ini, halaman rusak bernilai 0,2–0,99 dan halaman normal 0,00–0,01."""
    tall = total = 0
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", ()):
            for span in line["spans"]:
                n = len(span["text"].strip())
                if not n:
                    continue
                total += n
                if span["bbox"][3] - span["bbox"][1] > _TALL * max(span["size"], 1.0):
                    tall += n
    return total > 0 and tall / total >= _TALL_SHARE


def page_text(page, kind: str = "text", **kwargs):
    """``page.get_text(kind, **kwargs)``, dengan tinggi glyph = ukuran font bila metrik fontnya rusak."""
    with _LOCK:
        small = tall_glyphs(page)
        if small:
            pymupdf.TOOLS.set_small_glyph_heights(True)
        try:
            return page.get_text(kind, **kwargs)
        finally:
            if small:
                pymupdf.TOOLS.set_small_glyph_heights(False)
