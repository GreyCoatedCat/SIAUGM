"""Bahasa tidak baku (gaya chat) -> bahasa baku, hanya untuk pencarian.

Mahasiswa sering bertanya dengan singkatan dan bahasa sehari-hari: "syarat cuti kuliah apa aja ya kak",
"brp sks minimal biar bisa ikut kkn", "krsan smt ganjil kpn". Dokumen UGM ditulis dengan bahasa baku,
sehingga kata seperti "brp", "smt", atau "matkul" tidak cocok dengan apa pun di BM25 dan menurunkan skor
reranker. Pertanyaan semacam itu bisa jatuh di bawah ambang dan ditolak tanpa sempat ditanyakan ke model.

Modul ini hanya mengubah teks yang dipakai untuk pencarian. Model bahasa tetap membaca pertanyaan asli.
"""

from __future__ import annotations

import re

# Kata/frasa tidak baku -> baku. Kunci huruf kecil dan dicocokkan per kata utuh (tidak di dalam kata lain).
# Frasa yang lebih panjang dicocokkan lebih dulu ("sidang skripsi" sebelum "sidang"). Istilah yang juga
# dipakai dokumen ("online", "plagiat", "sidang") tidak dibuang, padanan bakunya ditambahkan di sampingnya.
SLANG: dict[str, str] = {
    # kata tanya
    "gmn": "bagaimana", "gimana": "bagaimana", "gmana": "bagaimana", "bgmn": "bagaimana", "bagaimanakah": "bagaimana",
    "kpn": "kapan", "kapankah": "kapan", "brp": "berapa", "brapa": "berapa", "berapakah": "berapa",
    "knp": "mengapa", "kenapa": "mengapa", "napa": "mengapa", "ngapain": "apa", "apaan": "apa", "apa aja": "apa saja",
    "dmn": "di mana", "dimana": "di mana", "mana aja": "mana saja",
    # kata umum
    "yg": "yang", "dgn": "dengan", "dg": "dengan", "utk": "untuk", "untk": "untuk", "tuk": "untuk",
    "krn": "karena", "karna": "karena", "klo": "kalau", "kalo": "kalau", "kl": "kalau",
    "gak": "tidak", "ga": "tidak", "gk": "tidak", "nggak": "tidak", "ngga": "tidak", "enggak": "tidak",
    "engga": "tidak", "tdk": "tidak", "ndak": "tidak", "kagak": "tidak",
    "udah": "sudah", "udh": "sudah", "sdh": "sudah", "blm": "belum", "belom": "belum",
    "aja": "saja", "aj": "saja", "bgt": "sangat", "banget": "sangat", "jg": "juga", "jga": "juga",
    "tp": "tetapi", "tapi": "tetapi", "jd": "jadi", "jdi": "jadi", "dpt": "dapat", "dapet": "dapat",
    "bs": "bisa", "bsa": "bisa", "sm": "sama", "ama": "sama", "dr": "dari", "dri": "dari", "pd": "pada",
    "sy": "saya", "gue": "saya", "gua": "saya", "gw": "saya", "aku": "saya",
    "tau": "tahu", "ketauan": "ketahuan", "mo": "mau", "mw": "mau", "pengen": "ingin", "pgn": "ingin", "pingin": "ingin",
    "bikin": "membuat", "biar": "agar", "ikut": "mengikuti", "ambil": "mengambil", "bayar": "bayar pembayaran",
    "cepet": "cepat", "telat": "terlambat", "dikit": "sedikit", "liburan": "libur",
    "thn": "tahun", "taun": "tahun", "tgl": "tanggal", "bln": "bulan", "sblm": "sebelum", "stlh": "setelah",
    "lg": "lagi", "skrg": "sekarang", "skrng": "sekarang", "kyk": "seperti", "kayak": "seperti",
    "gitu": "begitu", "gini": "begini", "ato": "atau", "emg": "memang", "emang": "memang", "tu": "itu", "tuh": "itu",
    "nanya": "bertanya", "nanyain": "menanyakan",
    # awalan ng-/nge- dan akhiran -in yang sering dipakai di pertanyaan akademik
    "ngajuin": "mengajukan", "ngajukan": "mengajukan", "diajuin": "diajukan", "ngisi": "mengisi", "ngambil": "mengambil",
    "ngulang": "mengulang", "ngurus": "mengurus", "ngumpulin": "mengumpulkan", "ngerjain": "mengerjakan",
    "nambah": "menambah", "ngecek": "mengecek", "ngikut": "mengikuti", "ngikutin": "mengikuti",
    "daftarin": "mendaftarkan", "batalin": "membatalkan", "dibatalin": "dibatalkan", "nyusun": "menyusun",
    "nulis": "menulis", "pindahin": "memindahkan", "nyontek": "menyontek",
    # istilah kampus
    "matkul": "mata kuliah", "makul": "mata kuliah", "mk": "mata kuliah",
    "smt": "semester", "smstr": "semester", "sem": "semester",
    "mhs": "mahasiswa", "maba": "mahasiswa baru",
    "dospem": "dosen pembimbing", "dosbing": "dosen pembimbing", "dosbim": "dosen pembimbing",
    "doswal": "dosen pembimbing akademik", "dosen wali": "dosen pembimbing akademik",
    "jurusan": "jurusan program studi", "ospek": "ospek PPSMB", "semester pendek": "semester pendek semester antara",
    "sidang skripsi": "sidang skripsi ujian pendadaran", "sidang tesis": "sidang ujian tesis", "sidang": "sidang ujian pendadaran",
    "skripsian": "skripsi", "krsan": "pengisian KRS", "krs-an": "pengisian KRS",
    "uas": "UAS ujian akhir semester", "uts": "UTS ujian tengah semester",
    "absen": "absen presensi kehadiran", "absensi": "absensi presensi kehadiran",
    "kuliah online": "kuliah online daring", "online": "online daring", "offline": "offline luring",
    "plagiat": "plagiat plagiarisme", "remed": "remedial", "remedi": "remedial", "remidi": "remedial", "remidial": "remedial",
    "di do": "dikeluarkan putus studi", "di-do": "dikeluarkan putus studi", "kena do": "dikeluarkan putus studi",
    "drop out": "drop out putus studi", "cuti kuliah": "cuti kuliah akademik",
    "s1": "S1 sarjana", "s2": "S2 magister", "s3": "S3 doktor", "d4": "D4 sarjana terapan",
    "ilkom": "ilmu komputer", "kp": "KP kerja praktik", "pkl": "PKL praktik kerja lapangan", "wisudaan": "wisuda",
}

# Sapaan dan partikel yang tidak membawa makna untuk pencarian.
FILLERS: tuple[str, ...] = (
    "aku mau tanya", "aku mau nanya", "saya mau tanya", "saya ingin bertanya", "gue mau nanya", "mau tanya", "mau nanya", "boleh tanya", "izin bertanya", "ijin bertanya", "numpang tanya", "mohon info",
    "kalau mau", "kalo mau", "klo mau", "mau", "pengen", "pingin",
    "kak", "kakak", "mimin", "dong", "donk", "sih", "nih", "deh", "ya", "yah", "yaa", "kok", "loh", "lho",
    "lah", "gan", "bro", "sis", "bang", "hehe", "wkwk", "wkwkwk", "pls", "please", "tolong", "halo", "hai",
    "hi", "permisi", "nya",
)

# Kata berakhiran "nya" yang bukan kata dasar + "-nya".
_NYA_KEEP = frozenset({"tanya", "bertanya", "ditanya", "menanya", "hanya", "punya", "bunya", "sesungguhnya", "biasanya"})
# Kata berakhiran "ku"/"mu" yang bukan kata dasar + "-ku"/"-mu" (dari kosakata dokumen: berlaku, perilaku,
# pemangku, mengaku, bertemu, ...). Kata dasar < 3 huruf (buku, ilmu, tamu) tidak pernah dipotong.
_KU_KEEP_END = ("laku", "ngku", "ngaku", "paku", "temu", "tamu", "ilmu", "ramu", "luku")
_KU_KEEP = frozenset({"sadiku", "najmu", "kafumu", "wassalamu"})

_REPEAT_RE = re.compile(r"([a-z])\1{2,}", re.IGNORECASE)          # "kapaaan" -> "kapan"
_MIN_RE = re.compile(r"(?<!\w)min(?!\w)", re.IGNORECASE)           # "min" = minimal / sapaan admin
_MAX_RE = re.compile(r"(?<!\w)(?:maks|max)(?!\w)", re.IGNORECASE)
_NYA_RE = re.compile(r"\b([a-z]{4,})nya\b", re.IGNORECASE)          # "mekanismenya" -> "mekanisme"
# Kata milik orang pertama/kedua: "kapan liburku", "dospemku", "KRS-ku", "ukt ku". Dokumen menulis kata
# dasarnya ("libur semester"), jadi "liburku" tidak cocok dengan apa pun dan pertanyaannya ditolak.
_KU_RE = re.compile(r"\b([a-z]{3,})(?:ku|mu)\b", re.IGNORECASE)
_ACRO_CLITIC_RE = re.compile(r"\b(ipk|ip|ukt|krs|khs|kkn|sks|ktm|uas|uts|ta|kp)(?:ku|mu|nya)\b", re.IGNORECASE)
_HYPHEN_CLITIC_RE = re.compile(r"(?<=\w)-(?:ku|mu|nya)(?![\w-])", re.IGNORECASE)
_LONE_CLITIC_RE = re.compile(r"(?<=\w)\s+(?:ku|mu)(?![\w-])")       # huruf kecil saja: "KU" bisa singkatan
# Dokumen menyebut "mahasiswa", bukan "saya": "apakah saya bisa cuti" 0,11 -> "apakah mahasiswa bisa cuti" 0,90.
# "saya" di akhir kalimat ("kapan libur saya") adalah kepemilikan dan dibuang.
_SAYA_END_RE = re.compile(r"\s+saya(?=[\s?!.,]*$)", re.IGNORECASE)
_SAYA_RE = re.compile(r"(?<![\w-])saya(?![\w-])", re.IGNORECASE)
# Pertanyaan waktu ("kapan libur", "kapan wisuda") dicari sebagai jadwal: kalender akademik berbentuk tabel
# tanggal-kegiatan, dan reranker baru menilainya relevan bila ada kata "jadwal" ("kapan libur": tanpa konteks;
# "kapan jadwal libur semester": 0,69; "kapan wisuda" 0,36 -> "kapan jadwal wisuda" 0,79).
_LIBUR_RE = re.compile(r"(?<!hari )\blibur(?:an)?(?:\s+kuliah)?\b(?!\s+(?:sem\w*|nasional))", re.IGNORECASE)
_MULAI_KULIAH_RE = re.compile(r"\b(?:(?:mulai|masuk)\s+kuliah|kuliah\s+(?:mulai|masuk|dimulai)(?:\s+lagi)?)\b",
                              re.IGNORECASE)
_EVENT = (r"libur|wisuda|yudisium|perkuliahan|kuliah|pengisian|krs|kkn|uas|uts|ujian|registrasi|heregistrasi"
          r"|pembayaran|bayar|ppsmb|ospek|pendaftaran|semester")
_KAPAN_RE = re.compile(rf"\b(kapan)\s+(?!jadwal\b)(?=(?:{_EVENT})\b)", re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")
_NEG = r"(?:ga|gak|gk|nggak|ngga|enggak|engga|tdk|tidak)"
# "boleh ga ambil matkul prodi lain" -> "apakah boleh ambil ...": "ga" di sini penanda pertanyaan ya/tidak,
# bukan "tidak boleh". Begitu juga "ga" di akhir klausa ("sks nya dikonversi ga").
_YESNO_RE = re.compile(rf"(?<![\w-])(boleh|bisa|harus|wajib|perlu|dapat|ada|sudah|udah)\s+{_NEG}(?![\w-])", re.IGNORECASE)
_YESNO_END_RE = re.compile(rf"\s+{_NEG}\s*(?=[?!.,]|$)", re.IGNORECASE)
# Kata tanya di akhir ("wisuda syarat apa saja", "magang ilkom bagaimana alurnya") dipindah ke depan:
# reranker menilai kalimat tanya baku jauh lebih relevan (0,12 -> 0,24; 0,15 -> 0,41).
_Q = r"(bagaimana|apa saja|apa|kapan|berapa|di mana|mengapa)"
_N = r"(cara|prosedur|syarat|alur|mekanisme|ketentuan|aturan|tahapan|jadwal|biaya|batas|persyaratan)"
_TAIL_RES = (
    re.compile(rf"^(?P<x>.+?)[,\s]+{_N.replace('(', '(?P<n>', 1)}\s+{_Q.replace('(', '(?P<q>', 1)}(?P<p>[?.!]*)$", re.IGNORECASE),
    re.compile(rf"^(?P<x>.+?)[,\s]+{_Q.replace('(', '(?P<q>', 1)}\s+{_N.replace('(', '(?P<n>', 1)}(?P<p>[?.!]*)$", re.IGNORECASE),
    re.compile(rf"^(?P<x>.+?)[,\s]+{_Q.replace('(', '(?P<q>', 1)}(?P<p>[?.!]*)$", re.IGNORECASE),
)
_LEAD_Q_RE = re.compile(rf"^(?:apakah\s+|{_Q}\b)", re.IGNORECASE)
_LEAD_IF_RE = re.compile(r"^(?:kalau|jika|apabila|misal|misalnya)\s+", re.IGNORECASE)
# Semua dokumen milik UGM, jadi "di UGM" / "menurut ketentuan resmi" tidak membawa informasi. Frasa ini justru
# membuat reranker menilai tinggi SK rektor yang berulang kali menyebut "Universitas Gadjah Mada": "Apa definisi
# semester antara menurut ketentuan resmi Universitas Gadjah Mada?" -> SK keringanan UKT (0,96).
_UGM_RE = re.compile(
    r"(?:\s*\b(?:di|pada|dari|ke|bagi)\s+)?(?:\b(?:menurut|berdasarkan|sesuai)\s+(?:ketentuan|aturan|peraturan)"
    r"(?:\s+(?:resmi|akademik|yang berlaku))*\s*)?\b(?:universitas gadjah mada|gadjah mada university|ugm)\b"
    r"|\b(?:menurut|berdasarkan|sesuai)\s+(?:ketentuan|aturan|peraturan)(?:\s+(?:resmi|akademik|yang berlaku))+\b"
    r"|\b(?:dalam|pada)\s+ketentuan\s+akademik\b",
    re.IGNORECASE,
)


def _alternation(words) -> re.Pattern:
    parts = sorted({w.lower() for w in words}, key=len, reverse=True)
    return re.compile(r"(?<![\w-])(?:" + "|".join(re.escape(p).replace(r"\ ", r"\s+") for p in parts) + r")(?![\w-])",
                      re.IGNORECASE)


_SLANG_RE = _alternation(SLANG)
_FILLER_RE = _alternation(FILLERS)


def _min(match: re.Match) -> str:
    """"min" di awal/akhir kalimat adalah sapaan untuk admin ("kpn ya min"); di tengah artinya minimal
    ("ipk min brp")."""
    s = match.string
    before = s[: match.start()].strip()
    after = s[match.end():].strip(" ?!.,")
    return " " if not before or not after else "minimal"


def _ku(match: re.Match) -> str:
    w = match.group(0).lower()
    return match.group(0) if w in _KU_KEEP or w.endswith(_KU_KEEP_END) else match.group(1)


def _strip_clitics(t: str) -> str:
    t = _HYPHEN_CLITIC_RE.sub("", t)
    t = _LONE_CLITIC_RE.sub("", t)
    t = _ACRO_CLITIC_RE.sub(r"\1", t)
    return _KU_RE.sub(_ku, t)


def _question_first(t: str) -> str:
    if _LEAD_Q_RE.match(t):
        return t
    for rx in _TAIL_RES:
        m = rx.match(t)
        if m:
            x = _LEAD_IF_RE.sub("", m.group("x").strip(" ,"))
            itu = re.search(r"\s+itu$", x, re.IGNORECASE)
            if itu:  # "semester antara itu apa" -> "apa itu semester antara"
                x = x[: itu.start()]
            n = m.groupdict().get("n")
            q = m.group("q").lower()
            head = " ".join(w for w in (q, "itu" if itu and q == "apa" else None, n) if w)
            return f"{head} {x}{m.group('p')}"
    return t


def normalize(text: str) -> str:
    """Teks pencarian dalam bahasa baku. Huruf besar/kecil kata yang tidak diganti dipertahankan."""
    t = _REPEAT_RE.sub(r"\1", text)
    t = _strip_clitics(t)  # sebelum kamus: "dospemku" -> "dospem" -> "dosen pembimbing"
    t = _FILLER_RE.sub(" ", t)
    t = _MIN_RE.sub(_min, t)
    t = _MAX_RE.sub("maksimal", t)
    t = _YESNO_RE.sub(lambda m: f"apakah {m.group(1)}", t)
    t = _YESNO_END_RE.sub("", t)
    t = _SLANG_RE.sub(lambda m: SLANG[_SPACE_RE.sub(" ", m.group(0).lower())], t)
    t = _NYA_RE.sub(lambda m: m.group(0) if m.group(0).lower() in _NYA_KEEP else m.group(1), t)
    t = _LIBUR_RE.sub("libur semester", t)
    t = _MULAI_KULIAH_RE.sub("perkuliahan semester dimulai", t)
    t = _UGM_RE.sub(" ", t)
    t = _SPACE_RE.sub(" ", t).strip()
    t = re.sub(r"\s+([?!.,])", r"\1", t).lstrip(" ,.;:!?")
    # Seluruh kalimat dulu ("pindah jurusan, caranya gmn" -> "bagaimana cara pindah jurusan"); bila tidak
    # cocok, tiap klausa ("evaluasi 2 thn pertama tu gmn, bisa di DO ga").
    q = _question_first(t)
    if q == t and ", " in t:
        q = ", ".join(_question_first(c) if len(c.split()) >= 3 else c for c in t.split(", "))
    # Setelah kata tanya dipindah ke depan, agar "ukt saya berapa" -> "berapa ukt saya" -> "berapa ukt".
    q = _SAYA_END_RE.sub("", q)
    q = _SAYA_RE.sub("mahasiswa", q)
    q = re.sub(r"\b(mahasiswa)\s+mahasiswa\b", r"\1", q, flags=re.IGNORECASE)
    q = re.sub(r"^(mahasiswa)\s+apakah\s+", r"apakah \1 ", q, flags=re.IGNORECASE)  # "aku boleh ga ..."
    q = _KAPAN_RE.sub(r"\1 jadwal ", q)
    return q or text
