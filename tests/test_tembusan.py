"""Daftar "Tembusan:" tidak boleh ikut jadi isi chunk, dan penampil membuka halaman isi chunk."""

from rag import sumber
from rag.cleaning import strip_tembusan
from rag.config import load_config
from rag.store import KnowledgeBase


def _p(*paras: str) -> str:
    return "\n\n".join(paras)


def test_block_removed_but_signature_and_next_section_kept():
    page = _p(
        "KETIGA : Keputusan ini mulai berlaku pada tanggal ditetapkan.",
        "Ditetapkan di Yogyakarta pada tanggal 5 Maret 2026",
        "Tembusan:",
        "1. Universitas Gadjah Mada:",
        "a. Ketua Senat Akademik",
        "b. Dekan Fakultas/Sekolah",
        "2. Pimpinan PT Bank Mandiri (Persero) Cabang Yogyakarta UGM",
        "LAMPIRAN KEPUTUSAN REKTOR UNIVERSITAS GADJAH MADA",
        "1. Isi lampiran tetap ada",
    )
    assert strip_tembusan([page]) == [_p(
        "KETIGA : Keputusan ini mulai berlaku pada tanggal ditetapkan.",
        "Ditetapkan di Yogyakarta pada tanggal 5 Maret 2026",
        "LAMPIRAN KEPUTUSAN REKTOR UNIVERSITAS GADJAH MADA",
        "1. Isi lampiran tetap ada",
    )]


def test_block_continues_on_next_page_only_if_numbering_continues():
    p1 = _p("Isi terakhir.", "Tembusan Yth.:", "1. Rektor", "2. Universitas Gadjah Mada:", "a. Dekan")
    p2 = _p("b. Direktur", "3. Pimpinan PT Bank Jateng", "1. Daftar isi lampiran (nomor tidak meneruskan)",
            "2. Butir lampiran berikutnya")
    assert strip_tembusan([p1, p2]) == [
        "Isi terakhir.",
        _p("1. Daftar isi lampiran (nomor tidak meneruskan)", "2. Butir lampiran berikutnya"),
    ]


def test_numbered_content_without_header_is_untouched():
    pages = [_p("Pasal 13", "1. Masa studi paling lama 7 tahun.", "2. Mahasiswa paruh waktu sama."),
             _p("3. Lanjutan pasal di halaman berikut.")]
    assert strip_tembusan(pages) == pages


def test_knowledge_base_has_no_tembusan_chunks():
    cfg = load_config()
    kb = KnowledgeBase(cfg["paths"]["kb_dir"], cfg["kb"]["default_collection"])
    n = kb._conn().execute("SELECT COUNT(*) FROM chunks WHERE text LIKE '%Tembusan%'").fetchone()[0]
    assert n == 0


def test_focus_page_prefers_page_with_most_highlight():
    small = [[0.1, 0.1, 0.3, 0.12]]                              # 1 baris sisa overlap
    big = [[0.1, y, 0.9, y + 0.02] for y in (0.1, 0.2, 0.3, 0.4)]  # isi utama
    assert sumber.focus_page({3: small, 4: big}, 3) == 4
    assert sumber.focus_page({5: big, 6: big}, 5) == 5          # seri -> halaman awal
    assert sumber.focus_page({}, 7) == 7
