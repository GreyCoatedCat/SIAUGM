"""Chunking: satu chunk tidak memuat dua bagian, judul bernomor dikenali, daftar isi & teks dobel dibersihkan."""

import pytest

from rag.cleaning import clean_pdf_pages, fix_doubled_text, strip_toc
from rag.text import chunk_pages, heading_level, section_number

PI = "Proyek independen adalah kegiatan mandiri mahasiswa yang dibimbing dosen pembimbing. " * 12
KKN = "Kuliah Kerja Nyata dilaksanakan di desa untuk membantu masyarakat selama delapan minggu. " * 6
DAFTAR = "Mahasiswa mendaftar KKN melalui portal Simaster lalu mengikuti pembekalan dari DPL. " * 5


def _doc() -> str:
    return (f"BAB I. PENDAHULUAN\n1.5.7 STUDI/PROYEK INDEPENDEN\n{PI}\nGambar 1.3 Mekanisme MBKM Proyek Independen\n"
            f"1.5.8 MEMBANGUN DESA/KULIAH KERJA NYATA TEMATIK\n1.5.8.1 Latar Belakang\n{KKN}\n"
            f"1.5.8.2 Mekanisme Pelaksanaan\n{DAFTAR}")


def test_sections_never_share_a_chunk():
    chunks = chunk_pages([(1, _doc())], chunk_words=180)
    for c in chunks:
        assert not ("Proyek independen adalah" in c.text and "Kuliah Kerja Nyata dilaksanakan" in c.text)
    pi = next(c for c in chunks if "Proyek independen adalah" in c.text)
    assert "Gambar 1.3 Mekanisme MBKM Proyek Independen" in pi.text      # ekor kecil ikut bagiannya
    mek = next(c for c in chunks if "portal Simaster" in c.text)
    assert mek.text.startswith("[Bagian: BAB I. PENDAHULUAN › 1.5.8 MEMBANGUN DESA/KULIAH KERJA NYATA TEMATIK]")
    assert "1.5.7" not in mek.text and "1.5.8.1" not in mek.text.split("\n")[0]


@pytest.mark.parametrize("text,level,num", [
    ("1.5.8 MEMBANGUN DESA/KULIAH KERJA NYATA TEMATIK", 2, (1, 5, 8)),
    ("1.5.8.1 Latar Belakang", 2, (1, 5, 8, 1)),
    ("2.3.10. Manajemen Pelaksanaan Kurikulum", 2, (2, 3, 10)),
    ("SEMESTER VII", 2, None),
    ("DEPARTEMEN FISIKA", 2, None),
    ("TOTAL 100 906 20 SKS", 0, None),           # baris tabel
    ("1 2 3 4 5 CS AIE SD DA IE DE", 0, None),   # kepala tabel
    ("54 PANDUAN AKADEMIK", 0, None),            # kepala halaman bernomor
    ("PANDUAN AKADEMIK 55", 0, None),
    ("08.00 WIB Registrasi ulang", 0, None),     # jam, bukan nomor bagian
    ("1.500.000 Biaya pendaftaran", 0, None),    # ribuan
    ("1.2 Mahasiswa wajib menempuh KKN.", 0, None),  # butir kalimat
])
def test_heading_detection(text, level, num):
    assert heading_level(text) == level
    assert section_number(text) == num


def test_table_of_contents_and_doubled_text_are_cleaned():
    toc = "1.5.7.3 Mekanisme Pelaksanaan ........ 19 1.5.8 Membangun Desa/Kuliah Kerja Nyata Tematik ....... 20"
    assert strip_toc(f"{toc}\n\nIsi bab. Lihat halaman 3 ... dan 1.000.000 pengguna.") == \
        "Isi bab. Lihat halaman 3 ... dan 1.000.000 pengguna."
    assert fix_doubled_text("D. KULIAHKuliah KERJAKerja NYATANyata (KKN)(KKN) oleh UGM") == \
        "D. Kuliah Kerja Nyata (KKN) oleh UGM"
    pages = clean_pdf_pages([f"DAFTAR ISI\n{toc}", "BAB I\nIsi bab pertama yang sebenarnya."])
    assert "........" not in "".join(pages) and "Isi bab pertama" in pages[1]


def test_short_titled_section_is_not_glued_to_previous_section():
    text = (f"BAB IV. PENILAIAN\n4.1. Prosedur\n{DAFTAR}\n4.2. Tujuan\nMenjamin mutu penilaian.\n"
            f"4.3. Pelaksanaan\n{KKN}")
    chunks = chunk_pages([(1, text)], chunk_words=180)
    for c in chunks:
        body = c.text.split("\n", 1)[1] if c.text.startswith("[Bagian:") else c.text
        heads = [ln for ln in body.split("\n") if section_number(ln)]
        assert len(heads) <= 1, c.text
    assert any(c.text.startswith("4.2. Tujuan") or "4.2. Tujuan\nMenjamin" in c.text for c in chunks)


def test_overlap_does_not_leak_into_next_section():
    long_section = "Kalimat isi bagian satu yang cukup panjang untuk mengisi potongan. " * 30
    text = f"BAB I. UMUM\n1.1 BAGIAN SATU\n{long_section}\n1.2 BAGIAN DUA\n{KKN}"
    chunks = chunk_pages([(1, text)], chunk_words=120, overlap_words=30)
    dua = [c for c in chunks if "1.2 BAGIAN DUA" in c.text]
    assert dua and all("bagian satu yang cukup" not in c.text for c in dua)
