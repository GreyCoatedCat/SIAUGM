"""Tokenisasi (untuk BM25) dan chunking teks dokumen."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Iterable, Iterator, Sequence

# Stopword Bahasa Indonesia (ringkas). Kata bermakna seperti "tidak" sengaja
# tetap dibuang karena BM25 hanya dipakai untuk mencocokkan kata kunci.
STOPWORDS = frozenset(
    """
    ada adalah agar akan aku anda apa apabila apakah atas atau bagaimana bagi bahwa
    banyak beberapa belum berapa bisa boleh dalam dan dapat dari demikian dengan di
    dia hal harus hanya ia ialah ini itu jika juga kah kami kamu kapan karena ke
    kepada ketika lah maka masih mau melalui mengapa menjadi mereka nya oleh pada
    para saat saja sama sampai saya se sebagai sebelum sedang sehingga sejak selama
    semua seperti serta setelah siapa suatu sudah supaya tanpa telah tentang
    terhadap tersebut tetapi tidak untuk yaitu yakni yang
    """.split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


def normalize_for_index(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower()


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    toks = _TOKEN_RE.findall(normalize_for_index(text))
    if remove_stopwords:
        toks = [t for t in toks if t not in STOPWORDS]
    return toks


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

HEADING_RE = re.compile(
    r"^(?:BAB\s+[IVXLCDM\d]+\b|Pasal\s+\d+[A-Za-z]?\b|Bagian\s+(?:Ke)?\w+\b|Paragraf\s+\d+\b)",
    re.IGNORECASE,
)
_SENT_RE = re.compile(r"(?<=[.!?;])\s+")


@dataclass
class TextChunk:
    text: str
    page_start: int | None
    page_end: int | None
    n_words: int


@dataclass
class _Unit:
    text: str
    page: int | None
    n: int
    heading: bool
    level: int = 0  # 1 = BAB / "A. JUDUL", 2 = judul bernomor (1.5.8 ...) / huruf kapital, 3 = Pasal
    num: tuple[int, ...] | None = None  # nomor judul bernomor, mis. (1, 5, 8)


_BAB_RE = re.compile(r"^BAB\s+[IVXLCDM\d]+\b", re.IGNORECASE)
_LETTER_SECTION_RE = re.compile(r"^[A-H]\.\s+\S")
_PASAL_ONLY_RE = re.compile(r"^Pasal\s+\d+[A-Za-z]?$")
# Judul bernomor bertingkat: "1.5.8 MEMBANGUN DESA", "1.5.8.1 Latar Belakang", "2.3.10. Manajemen ...".
# Tanpa angka berawalan nol, agar jam (08.00) & ribuan (1.500.000) tidak ikut terbaca sebagai judul.
_NUMBERED_RE = re.compile(r"^((?!0)\d{1,2}(?:\.(?!0)\d{1,2}){1,4})\.?\s+([A-Za-z(].*)$")
_ROMAN_RE = re.compile(r"^[IVXLC]{1,6}$")


def _upper_ratio(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 5:
        return 0.0
    return sum(c.isupper() for c in letters) / len(letters)


def section_number(text: str) -> tuple[int, ...] | None:
    """Nomor judul bernomor bertingkat ("1.5.8.1 Latar Belakang" -> (1, 5, 8, 1)); None bila bukan judul."""
    m = _NUMBERED_RE.match(text)
    if not m or len(text) > 120 or len(text.split()) > 16 or text.endswith((".", ";", ",")):
        return None
    return tuple(int(x) for x in m.group(1).split("."))


def _looks_like_title(text: str) -> bool:
    """Saring baris kapital yang bukan judul: baris tabel ("TOTAL 100 906 20 SKS", "1 2 3 4 5 CS AIE ..."),
    kepala/kaki halaman bernomor ("54 PANDUAN AKADEMIK", "PANDUAN AKADEMIK 55")."""
    toks = text.split()
    words = [t for t in toks if sum(c.isalpha() for c in t) >= 3]
    numbers = [t for t in toks if any(c.isdigit() for c in t)]
    if toks[0][0].isdigit() or (len(toks) >= 3 and toks[-1].isdigit()) or len(numbers) >= 2:
        return False
    if len(words) >= 2:
        return True
    # "SEMESTER VII", "SEMESTER 1": satu kata + nomor
    return len(toks) == 2 and len(words) == 1 and (_ROMAN_RE.match(toks[1]) is not None or toks[1].isdigit())


def heading_level(text: str) -> int:
    """Deteksi judul bagian untuk konteks chunk (0 = bukan judul)."""
    if len(text) <= 120 and _BAB_RE.match(text):
        return 1
    if len(text) <= 150 and _LETTER_SECTION_RE.match(text) and _upper_ratio(text) > 0.8:
        return 1
    if _PASAL_ONLY_RE.match(text):
        return 3
    if section_number(text):
        return 2
    if (len(text) <= 80 and len(text.split()) >= 2 and not text.endswith((".", ";", ",", ":"))
            and _upper_ratio(text) > 0.85 and _looks_like_title(text)):
        return 2
    return 0


def _split_long(text: str, max_words: int) -> list[str]:
    out: list[str] = []
    buf: list[str] = []
    n = 0
    for sent in _SENT_RE.split(text):
        words = sent.split()
        if not words:
            continue
        if len(words) > max_words:
            if buf:
                out.append(" ".join(buf))
                buf, n = [], 0
            for i in range(0, len(words), max_words):
                out.append(" ".join(words[i : i + max_words]))
            continue
        if buf and n + len(words) > max_words:
            out.append(" ".join(buf))
            buf, n = [], 0
        buf.append(sent)
        n += len(words)
    if buf:
        out.append(" ".join(buf))
    return out


def _units(pages: Iterable[tuple[int | None, str]], max_words: int) -> Iterator[_Unit]:
    for page, text in pages:
        for para in re.split(r"\n+", text or ""):
            para = " ".join(para.split())
            if not para:
                continue
            n = len(para.split())
            heading = bool(HEADING_RE.match(para))
            if n <= max_words:
                level = heading_level(para)
                yield _Unit(para, page, n, heading, level, section_number(para) if level == 2 else None)
            else:
                for j, piece in enumerate(_split_long(para, max_words)):
                    yield _Unit(piece, page, len(piece.split()), heading and j == 0)


def chunk_pages(
    pages: Sequence[tuple[int | None, str]],
    chunk_words: int = 180,
    overlap_words: int = 40,
    min_words: int = 20,
) -> list[TextChunk]:
    """Gabungkan paragraf menjadi chunk ~chunk_words kata dengan overlap.

    - Paragraf utuh dipertahankan bila muat; paragraf panjang dipecah per kalimat.
    - Satu chunk tidak pernah memuat dua bagian: setiap judul bagian (BAB, "A. JUDUL", judul bernomor
      "1.5.8 ...", judul huruf kapital) memulai chunk baru. Sisa bagian sebelumnya yang terlalu kecil
      (< min_words) ditempelkan ke chunk bagian itu, bukan ke bagian berikutnya. Pasal memulai chunk
      baru bila chunk sudah cukup terisi. Overlap tidak pernah melintasi batas bagian.
    - Setiap chunk diberi awalan "[Bagian: ...]" berisi judul yang diwarisi (BAB › 1.5.8 ... ›
      1.5.8.1 ... › Pasal) agar potongan tetap bermakna sendiri.
    - Nomor halaman awal/akhir dicatat untuk sitasi.
    """
    groups: list[tuple[list[_Unit], int]] = []  # (units, jumlah unit overlap di depan)
    ctx_before: dict[int, tuple] = {}  # id(unit) -> (l1, l2-teks, l3) sebelum unit tsb
    l1: str | None = None
    l2: list[tuple[tuple[int, ...] | None, str]] = []  # tumpukan judul tingkat 2: (nomor, teks)
    l3: str | None = None
    cur: list[_Unit] = []
    cur_n = 0
    carried = 0  # unit overlap yang dibawa dari chunk sebelumnya
    last_major = -1  # indeks group terakhir sebelum batas BAB/"A. JUDUL" (tidak boleh digabung melewatinya)

    def flush(section_end: bool) -> None:
        nonlocal cur, cur_n, carried
        new_units = cur[carried:]
        content = sum(x.n for x in new_units if not x.level)
        if not content:
            return
        # Ekor kecil sebuah bagian (tanpa judul: lanjutan bagian yang sama) ikut chunk bagian itu sendiri.
        # Bagian pendek yang punya judul sendiri tetap jadi chunk kecil, tidak ditempel ke bagian lain.
        tail_only = not any(x.level for x in new_units)
        if section_end and tail_only and content < min_words and groups and len(groups) - 1 > last_major:
            prev_units, prev_carried = groups[-1]
            groups[-1] = (prev_units + new_units, prev_carried)
        else:
            groups.append((list(cur), carried))

    for u in _units(pages, chunk_words):
        if u.level == 2 and l1 is None and u.num is None:
            u.level = 0  # huruf kapital sebelum ada BAB/bagian utama (judul dokumen, nama pejabat)
        ctx_before[id(u)] = (l1, tuple(t for _, t in l2), l3)
        has_content = any(not x.level for x in cur[carried:])
        if u.level in (1, 2) and has_content:  # batas bagian
            flush(section_end=True)
            if u.level == 1:
                last_major = len(groups) - 1
            cur, cur_n, carried = [], 0, 0
        elif u.level in (1, 2) and carried:  # overlap dari bagian sebelumnya tidak boleh ikut ke bagian baru
            cur = cur[carried:]
            cur_n, carried = sum(x.n for x in cur), 0
        elif u.heading and has_content and cur_n >= 0.4 * chunk_words:  # Pasal pada chunk yang cukup terisi
            flush(section_end=False)
            cur, cur_n, carried = [], 0, 0
        elif cur and has_content and cur_n + u.n > chunk_words:  # chunk penuh: lanjut dengan overlap
            flush(section_end=False)
            tail: list[_Unit] = []
            tw = 0
            for x in reversed(cur):
                if tw + x.n > overlap_words:
                    break
                tail.append(x)
                tw += x.n
            tail.reverse()
            cur, cur_n, carried = tail, tw, len(tail)
            if cur_n + u.n > chunk_words:
                cur, cur_n, carried = [], 0, 0
        if u.level == 1:
            l1, l2, l3 = u.text, [], None
        elif u.level == 2:
            if u.num:  # simpan induknya saja: 1.5.8.1 di bawah 1.5.8, bukan di bawah 1.5.7
                l2 = [(n, t) for n, t in l2 if n and len(n) < len(u.num) and u.num[: len(n)] == n]
            else:
                l2 = [(n, t) for n, t in l2 if n][-2:]
            l2 = (l2 + [(u.num, u.text)])[-3:]
            l3 = None
        elif u.level == 3:
            l3 = u.text
        cur.append(u)
        cur_n += u.n
    flush(section_end=True)

    chunks: list[TextChunk] = []
    for units, _ in groups:
        pages_ = [u.page for u in units if u.page is not None]
        # konteks = keadaan judul sebelum unit isi pertama, dikurangi judul yang tertulis di chunk
        j = next((i for i, u in enumerate(units) if not u.level), len(units) - 1)
        c1, c2, c3 = ctx_before.get(id(units[j]), (None, (), None))
        written = {u.text for u in units[:j]}
        parts = [x for x in [c1, *c2, c3] if x and x not in written]
        body = "\n".join(u.text for u in units)
        chunks.append(
            TextChunk(
                text=f"[Bagian: {' › '.join(parts)}]\n{body}" if parts else body,
                page_start=min(pages_) if pages_ else None,
                page_end=max(pages_) if pages_ else None,
                n_words=sum(u.n for u in units),
            )
        )
    return chunks
