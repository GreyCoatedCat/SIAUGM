"""Knowledge base per fakultas.

    data/fakultas.yaml               daftar fakultas + prodi (sumber: ugm.ac.id)
    data/kb/ugm/                     dokumen tingkat universitas — berlaku untuk semua fakultas
    data/kb/fakultas/<slug>/         dokumen khusus satu fakultas (koleksi "fakultas/<slug>")
    data/kb/prodi/<slug>/<prodi>/    dokumen khusus satu program studi (koleksi "prodi/<slug>/<prodi>"),
                                     mis. panduan magang prodi; dibuat saat dokumen pertamanya diunggah

Cakupan pencarian (lihat RAGService.scope):
    tanpa fakultas             universitas + semua fakultas + semua prodi
    fakultas F                 universitas + F + semua prodi di F
    fakultas F, prodi P        universitas + F + P (dokumen prodi lain di F tidak dicari)

Dokumen fakultas (mis. buku panduan akademik) biasanya membahas semua prodinya sekaligus, jadi prodi
terpilih juga dipakai untuk mengutamakan bagian dokumen fakultas yang menyebut prodi itu (lihat
:class:`ProdiFocus`) dan disebutkan ke model agar jawabannya untuk prodi itu.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import Any

import yaml

PREFIX = "fakultas/"
PRODI_PREFIX = "prodi/"
_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9\-]{0,40}$")


def collection_of(slug: str) -> str:
    return PREFIX + slug


def slug_of(collection: str) -> str | None:
    return collection[len(PREFIX):] if collection.startswith(PREFIX) else None


def prodi_collection_of(fakultas: str, prodi: str) -> str:
    return f"{PRODI_PREFIX}{fakultas}/{prodi}"


def prodi_of(collection: str) -> tuple[str, str] | None:
    """'prodi/mipa/ilmu-komputer' -> ('mipa', 'ilmu-komputer'); None untuk koleksi lain."""
    if not collection.startswith(PRODI_PREFIX):
        return None
    parts = collection[len(PRODI_PREFIX):].split("/")
    return (parts[0], parts[1]) if len(parts) == 2 else None


def slugify(name: str) -> str:
    """'Bahasa, Sastra, dan Budaya Jawa' -> 'bahasa-sastra-dan-budaya-jawa' (dipakai di URL)."""
    return "-".join(_words(name).split())


def load_registry(path: str | Path) -> list[dict[str, Any]]:
    """Baca daftar fakultas; berkas tidak ada = tidak ada fakultas."""
    p = Path(path)
    if not p.exists():
        return []
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for f in data.get("fakultas") or []:
        slug = str(f.get("slug") or "").strip()
        nama = " ".join(str(f.get("nama") or "").split())
        if not _SLUG_RE.match(slug) or not nama:
            raise ValueError(f"{p.name}: slug/nama fakultas tidak valid: {f!r}")
        if slug in seen:
            raise ValueError(f"{p.name}: slug ganda: {slug}")
        seen.add(slug)
        label = " ".join(str(f.get("label") or f"Fakultas {nama}").split())  # mis. "Sekolah Vokasi"
        prodi: list[dict[str, str]] = []
        for x in f.get("prodi") or []:
            p_nama = " ".join(str(x).split())
            p_slug = slugify(p_nama)
            if not p_slug or any(q["slug"] == p_slug for q in prodi):
                raise ValueError(f"{p.name}: nama prodi kosong/ganda di {slug}: {x!r}")
            prodi.append({"slug": p_slug, "nama": p_nama})
        out.append({"slug": slug, "nama": nama, "label": label, "prodi": prodi})
    return out


# ---------------------------------------------------------------- prodi terpilih
def _words(text: str) -> str:
    """Huruf kecil tanpa aksen, hanya kata alfanumerik dipisah satu spasi."""
    t = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode().lower()
    return " ".join(re.findall(r"[0-9a-z]+", t))


# Nama prodi satu kata ("Manajemen", "Sejarah", "Fisika") juga dipakai sebagai kata biasa, jadi untuk
# prodi LAIN baru dianggap disebut bila didahului salah satu kata ini.
_PRODI_PREFIX = ("program studi", "prodi", "departemen", "jurusan", "sarjana terapan", "sarjana", "s1", "d4")
_COMPACT_MIN = 12  # nama sepanjang ini juga dicocokkan tanpa spasi ("Sumberdaya" = "Sumber Daya")


class ProdiFocus:
    """Program studi terpilih: nama untuk prompt + penilai potongan dokumen.

    :meth:`factor` memberi pengali skor rerank: ``boost`` bila potongan menyebut prodi terpilih,
    ``other`` bila hanya menyebut prodi lain di fakultas yang sama, 1 bila tidak menyebut prodi apa pun.
    Frasa "Fakultas <nama>" dibuang dulu agar "Fakultas Kedokteran" tidak terbaca sebagai prodi
    Kedokteran dan "Fakultas Matematika dan ..." tidak terbaca sebagai prodi Matematika.
    """

    def __init__(self, fakultas: dict[str, Any], prodi: dict[str, str]) -> None:
        self.slug = prodi["slug"]
        self.nama = prodi["nama"]
        self.fakultas = fakultas["label"]
        self.collection = prodi_collection_of(fakultas["slug"], prodi["slug"])  # dokumen milik prodi ini
        self._noise = [w for w in {_words(f"fakultas {fakultas['nama']}"), _words(fakultas["label"])} if w]
        self._own = self._pattern(prodi["nama"], strict=False)
        self._others = [self._pattern(p["nama"], strict=True) for p in fakultas["prodi"] if p["slug"] != self.slug]

    @property
    def ranks(self) -> bool:
        """Hanya fakultas dengan lebih dari satu prodi yang perlu diurutkan menurut prodi."""
        return bool(self._others)

    @staticmethod
    def _pattern(nama: str, *, strict: bool) -> tuple[list[str], str | None]:
        w = _words(nama)
        if strict and " " not in w:
            phrases = [f" {pre} {w} " for pre in _PRODI_PREFIX]
        else:
            phrases = [f" {w} "]
        compact = w.replace(" ", "")
        return phrases, compact if len(compact) >= _COMPACT_MIN else None

    @staticmethod
    def _hit(pattern: tuple[list[str], str | None], text: str, compact: str) -> bool:
        phrases, c = pattern
        return any(p in text for p in phrases) or (c is not None and c in compact)

    def factor(self, text: str, *, boost: float, other: float) -> float:
        t = f" {_words(text)} "
        for n in self._noise:
            t = t.replace(f" {n} ", " ")
        compact = t.replace(" ", "")
        if self._hit(self._own, t, compact):
            return boost
        if any(self._hit(o, t, compact) for o in self._others):
            return other
        return 1.0

