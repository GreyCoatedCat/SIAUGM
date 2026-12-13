"""Halaman dengan font bermetrik rusak diekstrak dengan tinggi glyph = ukuran font, halaman lain tidak."""

import pymupdf

from rag import pdftext


class FakePage:
    def __init__(self, ratio):
        self.ratio, self.flag_seen = ratio, None

    def get_text(self, kind, **kw):
        if kind == "dict":
            h = 11 * self.ratio
            return {"blocks": [{"lines": [{"spans": [{"text": "Kuliah Kerja Nyata", "size": 11.0,
                                                       "bbox": (85, 474, 300, 474 + h)}]}]}, {"type": 1}]}
        self.flag_seen = pymupdf.TOOLS.set_small_glyph_heights()
        return "teks"


def test_tall_glyph_page_uses_small_glyph_heights_and_restores_flag():
    rusak, normal = FakePage(6.1), FakePage(1.2)
    assert pdftext.tall_glyphs(rusak) and not pdftext.tall_glyphs(normal)
    assert pdftext.page_text(rusak, "text", sort=True) == "teks" and rusak.flag_seen is True
    assert pdftext.page_text(normal, "words") == "teks" and normal.flag_seen is False
    assert pymupdf.TOOLS.set_small_glyph_heights() is False


def test_real_pdf_words_have_normal_height(tmp_path):
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 100), "Kuliah Kerja Nyata (KKN) merupakan kegiatan intrakurikuler", fontsize=11)
    assert not pdftext.tall_glyphs(page)
    words = pdftext.page_text(page, "words", sort=True)
    assert words and all(w[3] - w[1] < 20 for w in words)
