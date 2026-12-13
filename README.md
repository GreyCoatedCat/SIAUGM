---
title: SIA UGM
emoji: 🎓
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# SIA UGM — Asisten Informasi Akademik UGM

Chatbot tanya-jawab seputar akademik UGM yang **hanya menjawab dari dokumen resmi**: peraturan rektor, kalender
akademik, UKT, beasiswa, penerimaan, dan kurikulum. Setiap jawaban memberi nomor rujukan **[1]**, **[2]**, dan
seterusnya. Klik nomor itu untuk membuka **halaman PDF aslinya**, dengan bagian yang dikutip disorot kuning.

> Proyek mahasiswa, **bukan layanan resmi UGM**. Selalu cek ulang jawaban ke dokumen sumbernya.

Versi ini turunan dari proyek mata kuliah HPC
([github.com/GreyCoatedCat/SIA_UGM](https://github.com/GreyCoatedCat/SIA_UGM)). Bagian benchmark, akselerasi
CUDA/OpenMP, dan LLM lokal dibuang. Yang tersisa hanya chatbot, dengan Google Gemini sebagai penyusun jawaban,
supaya bisa di-hosting tanpa GPU.

## Fitur

- **Jawaban berdasar dokumen.** Retrieval hibrida memakai vektor e5-small dan BM25, digabung dengan RRF, lalu
  diurutkan ulang dengan reranker cross-encoder. Kalau tidak ada potongan dokumen yang cukup relevan, Gemini
  **tidak dipanggil** dan chatbot menjawab "tidak ditemukan".
- **Penampil sumber PDF**:
  - Nomor rujukan dan kartu sumber membuka halaman PDF asli, dengan lokasi kutipan disorot.
  - Semua halaman bisa di-scroll berurutan seperti PDF biasa, atau dilompati lewat ‹ › dan nomor halaman, serta
    diperbesar. Gambar halaman dimuat sambil di-scroll (hanya di sekitar layar), jadi dokumen ratusan halaman
    tetap ringan.
  - Ada tautan ke PDF lengkap dan ke situs resmi UGM.
  - Sumber berupa halaman web menampilkan kutipan teksnya beserta tautan aslinya.
- **Daftar dokumen**: semua dokumen di knowledge base bisa dijelajahi dari tombol *Dokumen*.
- **Knowledge base per fakultas**: dokumen universitas ada di `data/kb/ugm/`, dokumen khusus fakultas di
  `data/kb/fakultas/<slug>/` (18 fakultas + Sekolah Vokasi, lihat `data/fakultas.yaml`). Pengguna memilih fakultas di kotak
  pertanyaan, atau langsung membuka `/fakultas/<slug>` (mis. `/fakultas/teknik`). Setelah fakultas dipilih, muncul
  pilihan **Program Studi** di sebelahnya (`/fakultas/<slug>/<prodi>`, mis. `/fakultas/pertanian/akuakultur`).
- **Aman untuk publik**:
  - batas pertanyaan per IP (per menit dan per hari) serta batas global per menit;
  - batas panjang pertanyaan;
  - API key hanya disimpan di server;
  - antarmuka tanpa CDN atau pelacak pihak ketiga.
- Antarmuka ringan (HTML/JS biasa) yang responsif di ponsel.

## Cara kerja

```
pertanyaan ─► embedding e5-small ─► vektor top-50 ┐
          └─► BM25 top-50 ───────────────────────┴─► RRF (20 kandidat) ─► reranker ─► ambang 0,10
                                                                                          │
                     jawaban + [n] ◄── Gemini (stream) ◄── 5 potongan teratas ◄───────────┘
```

Knowledge base yang disertakan berisi 15 dokumen dan 1.922 potongan (chunk), lengkap dengan indeks dan salinan
berkas aslinya di `files/` masing-masing koleksi:

- `data/kb/ugm/`: 14 dokumen tingkat universitas, 314 chunk.
- `data/kb/fakultas/mipa/`: Buku Kurikulum 2021 Program Sarjana FMIPA, 1.608 chunk.
- 18 folder fakultas/sekolah lainnya di `data/kb/fakultas/` masih kosong.

### Universitas dan fakultas

| Pilihan | Koleksi yang dicari |
|---|---|
| *Semua* (`/`) | `ugm` + semua `fakultas/*` + semua `prodi/*` |
| Fakultas MIPA (`/fakultas/mipa`) | `ugm` + `fakultas/mipa` + semua `prodi/mipa/*` |
| MIPA, prodi Ilmu Komputer (`/fakultas/mipa/ilmu-komputer`) | `ugm` + `fakultas/mipa` + `prodi/mipa/ilmu-komputer` |

Dokumen universitas (peraturan rektor, kalender akademik, UKT, …) selalu ikut dicari karena berlaku untuk semua
fakultas. Koleksi yang masih kosong dilewati. Semua koleksi yang dicari diperingkat bersama seolah satu korpus
(skor cosine dibandingkan langsung, BM25 memakai IDF gabungan), jadi koleksi yang tidak relevan tidak mendapat
jatah kandidat dan biaya rerank tetap 20 kandidat berapa pun jumlah fakultas yang sudah berisi dokumen. Supaya
aturan universitas tidak tergeser dokumen fakultas yang jauh lebih banyak, 5 kandidat teratas koleksi `ugm`
selalu ikut di-rerank, dan konteks untuk Gemini berisi minimal 2 potongan universitas bila ada yang skornya
≥ 0,30. Potongan dari dokumen fakultas diberi label nama fakultasnya, baik di kartu sumber maupun di prompt Gemini.
Dokumen prodi diberi label "Program Studi <nama>".

### Program studi

Ada dua jenis dokumen yang berkaitan dengan prodi:

- **Dokumen milik satu prodi** (panduan magang prodi, kurikulum prodi, …) masuk ke koleksi
  `prodi/<fakultas>/<prodi>`, mis. `data/kb/prodi/mipa/ilmu-komputer/`. Koleksinya dibuat otomatis saat dokumen
  pertamanya diunggah. Bila prodi lain dipilih, dokumen ini tidak dicari.
- **Dokumen fakultas** (buku panduan akademik fakultas) biasanya membahas semua prodinya sekaligus, jadi tetap di
  koleksi fakultas.
- **Dokumen departemen** yang hanya berlaku untuk beberapa prodi (mis. panduan DTEDI Sekolah Vokasi untuk empat
  prodinya) bisa disalin ke koleksi tiap prodi dengan `python -m tools.kb salin`. Bila "Semua prodi" dipilih,
  pencarian dan daftar dokumen hanya mengambil satu salinan (potongan yang judul & isinya kembar dibuang) dengan
  label gabungan, mis. "Program Studi Teknologi Rekayasa Elektro, …, Teknologi Rekayasa Perangkat Lunak".
  Bagian yang hanya menyebut prodi lain tetap diturunkan (×0,3) untuk prodi terpilih.

Bila pengguna memilih prodi:

1. **Dokumen milik prodi itu.**
   - 5 kandidat teratasnya selalu ikut di-rerank.
   - Skornya = maks(skor biasa, 0,6 × skor "pertanyaan (Program Studi X)" terhadap "judul (Program Studi X) +
     isi"), karena penanya memang bertanya dalam konteks prodinya.
   - Sampai 2 potongannya yang sudah masuk konteks tidak ditukar dengan potongan universitas.
2. **Dokumen fakultas** (hanya bila fakultasnya punya lebih dari satu prodi).
   - 15 kandidat dicari dengan pertanyaan asli, ditambah 10 dengan pertanyaan + nama prodi.
   - Reranker menilai terhadap **pertanyaan asli**. Potongan yang menyebut prodi terpilih dikali 1,5, dan potongan
     yang hanya menyebut prodi lain di fakultas yang sama dikali 0,3.
3. **Ke Gemini.** Nama prodi dikirim sebagai `PROGRAM STUDI PENANYA`, agar jawaban memakai ketentuan prodi itu dan
   menyebutkan bila ketentuannya tidak tercantum.

Mengapa dibedakan begitu? Reranker (mMiniLM) lemah untuk sebagian istilah. Panduan magang Ilmu Komputer hanya diberi
0,02 untuk "Bagaimana mekanisme magang?", sedangkan bagian kurikulum fakultas tentang mekanisme KKN 0,80. Kalau
pertanyaannya diberi "(Program Studi Ilmu Komputer)", panduan magang naik ke 0,89. Sebaliknya, potongan apa pun yang
menyebut nama prodi ikut melambung. Pertanyaan soal cuti akademik, misalnya, malah mendapat tabel kurikulum prodi
dengan skor 0,98. Karena itu konteks prodi hanya dipakai untuk menilai dokumen milik prodi itu sendiri, dan bobotnya
0,6.

Pencocokan nama prodi di dokumen fakultas:

- Frasa "Fakultas <nama>" dibuang dulu, agar "Fakultas Kedokteran" atau "Fakultas Matematika dan …" tidak
  terbaca sebagai prodi.
- Nama prodi lain yang hanya satu kata ("Manajemen", "Fisika") baru dihitung bila didahului "Program Studi",
  "Departemen", dan sejenisnya.

Hasil uji:

| Uji | Sebelum | Sesudah |
|---|---|---|
| Panduan akademik Pertanian, 9 prodi × 8 pertanyaan tanpa menyebut prodi: konteks memuat bagian prodi terpilih | 28% | 72% |
| … potongan milik prodi lain per pertanyaan | 2,1 | 0,3 |
| Dua panduan Ilmu Komputer (magang, double degree/exchange), 10 pertanyaan dengan prodi Ilmu Komputer: panduan masuk konteks | 7/10 | 9/10 |
| … panduan di peringkat 1 | 6/10 | 7/10 |
| Prodi Fisika ikut mendapat panduan Ilmu Komputer | 3/10 | 0/10 |
| 20 pertanyaan universitas dengan prodi Ilmu Komputer: potongan panduan prodi yang ikut masuk konteks | 0,05 | 0,1 |

Pada 80 pertanyaan umum universitas dengan prodi acak, potongan teratas tetap sama di 76 pertanyaan.

## Menjalankan di komputer sendiri

Butuh Python 3.12 dan RAM sekitar 2 GB. GPU tidak diperlukan.

1. Siapkan virtualenv dan pasang dependensinya. Torch versi CPU dipasang lebih dulu karena jauh lebih kecil:

   ```bash
   python -m venv .venv && source .venv/bin/activate
   ```

   ```bash
   pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
   ```

   ```bash
   pip install -r requirements.txt
   ```

2. Buat API key gratis di [Google AI Studio](https://aistudio.google.com/apikey), lalu salin `.env.example` dan
   isi `GEMINI_API_KEY`:

   ```bash
   cp .env.example .env
   ```

3. Jalankan server, lalu buka http://localhost:7860.

   ```bash
   python app.py
   ```

   Saat pertama jalan, model embedding dan reranker (±1 GB) diunduh dari Hugging Face.

Cek cepat dari terminal tanpa membuka browser:

```bash
python -m tools.kb ask "Kapan semester gasal 2026/2027 dimulai?"
```

## Konfigurasi

| Variabel lingkungan | Fungsi |
|---|---|
| `GEMINI_API_KEY` | API key Gemini (juga dibaca dari `GOOGLE_API_KEY`). Wajib, kecuali `HELIPOD_AI_KEY` diisi. |
| `GEMINI_MODEL` | Opsional. Default `gemini-flash-latest`, yang selalu mengikuti versi Flash terbaru. Isi nama versi persis (mis. `gemini-3.8-flash`) jika ingin perilaku yang tidak berubah. |
| `GEMINI_FALLBACK_MODELS` | Opsional. Model cadangan dipisah koma (default `gemini-flash-lite-latest,gemini-3-flash-preview`). Dipakai otomatis bila model utama gagal sebelum menjawab, misalnya kuota habis atau "high demand" (503). Isi kosong untuk mematikan. |
| `HELIPOD_AI_KEY` | Opsional. API key [Helipod](https://helipod.io) (gateway AI Indonesia, bayar Rupiah) untuk **Qwen sebagai cadangan Gemini**. Tanpa `GEMINI_API_KEY`, Qwen menjadi penyedia utama. |
| `QWEN_MODEL` | Opsional. Default `qwen3.7-flash`. |
| `PORT` | Opsional. Port server (default 7860). |

Pengaturan lain ada di [`config.yaml`](config.yaml). Bisa ditimpa lewat `config.local.yaml`, yang tidak di-commit.

- `limits`: batas pertanyaan per IP dan global. Sesuaikan dengan kuota API key: tier gratis Gemini punya batas
  permintaan per menit dan per hari.
- `retrieval.min_rerank_score`: ambang relevansi. Makin tinggi, makin sering chatbot menjawab "tidak ditemukan".
- `retrieval.istilah`: istilah sehari-hari atau salah ketik yang diganti istilah dokumen UGM sebelum pencarian,
  mis. `ganjil: gasal`, `liburan: libur`, `sememster: semester`. Model tetap membaca pertanyaan asli. Contoh
  dampaknya: "Aku mau tanya libur semester ganjil kapan" skornya 0,066 (di bawah ambang, dijawab "tidak
  ditemukan"), dengan penggantian menjadi 0,344 dan terjawab. Tambahkan istilah lain bila ada pertanyaan serupa
  yang gagal.
- `retrieval.nonformal`: pertanyaan gaya chat dibakukan dulu untuk pencarian (`rag/nonformal.py`). Cakupannya:
  - kamus singkatan dan slang, misalnya brp, gmn, smt, matkul, dospem, krsan, "di DO";
  - sapaan dan partikel dibuang (kak, min, sih, ya, "aku mau tanya");
  - "min" diartikan minimal bila letaknya di tengah kalimat;
  - "boleh ga …" diubah jadi "apakah boleh …";
  - kata tanya di akhir dipindah ke depan ("wisuda syaratnya apa aja" → "apa saja syarat wisuda");
  - frasa "di UGM" / "menurut ketentuan resmi" dibuang, karena justru menaikkan skor SK rektor yang tidak relevan;
  - bentuk milik pribadi dijadikan umum: "liburku", "dospemku", "KRS-ku", "ukt ku" → kata dasarnya (kata seperti
    berlaku, perilaku, pemangku, buku, ilmu tidak dipotong); "saya" di akhir kalimat dibuang, selain itu diganti
    "mahasiswa" ("apakah saya bisa cuti": skor 0,11 → 0,90);
  - "kapan" + acara kalender (libur, wisuda, KRS, UAS, perkuliahan, …) dicari sebagai "kapan jadwal …", karena
    kalender akademik berbentuk tabel tanggal-kegiatan ("kapan libur": tanpa konteks → "kapan jadwal libur
    semester": 0,69).

  Pertanyaan tentang data pribadi (nilai, IPK, tagihan UKT, dosen wali) tidak bisa dijawab dari dokumen. Aturan 11
  di `rag/prompts.py` meminta model mengatakan bahwa ia tidak punya akses ke data pribadi, menyarankan SIMASTER,
  lalu menyampaikan ketentuan umum yang relevan.

  Model tetap membaca pertanyaan asli. Uji 30 pertanyaan gaya chat: yang ditolak turun dari 8 menjadi 2, dan
  konteks #1 yang sama dengan versi baku naik dari 50% menjadi 80%. Pertanyaan baku tidak berubah (49 dari 50 sama
  persis).
- `retrieval.rewrite`: bila skor pencarian tetap di bawah `below` (0,35), LLM menulis ulang pertanyaan ke bahasa
  baku, lalu pencarian diulang. Ini ditujukan untuk slang yang maknanya perlu dipahami, misalnya "keluar dr
  kampus" → mengundurkan diri, atau "kuliah online" → pembelajaran daring.
  - `prefer: cadangan` memakai Qwen (±1 detik, ±230 token). Gemini gratis hanya 5 permintaan/menit, dan kuota
    itu lebih baik dipakai untuk menjawab.
  - Dua potongan teratas dari pencarian asli tetap ikut konteks, karena skor tinggi dari hasil tulis-ulang
    belum tentu benar.
  - Pertanyaan yang skornya sudah kuat tidak memanggil LLM tambahan.
- `models.llm.slow_notice_s`, `first_token_timeout_s`: bila Gemini belum mulai menjawab setelah 8 detik (atau
  pindah ke model cadangan karena limit/sibuk), chat menampilkan `grounding.wait_message`. Setelah 40 detik
  permintaan dihentikan dan chat menampilkan `grounding.unavailable_message` beserta dokumen rujukannya.
- `retrieval.rerank_candidates`: jumlah kandidat yang di-rerank (penentu utama beban CPU per pertanyaan).
- `retrieval.reserve_default`, `reserve_default_context`, `min_reserve_score`: jatah untuk dokumen universitas
  di kandidat rerank dan di konteks Gemini.
- `retrieval.prodi_*`: cara prodi terpilih memengaruhi urutan potongan (lihat [Program studi](#program-studi)).
  Hanya berlaku bila reranker aktif.
- `kontak.email`: tujuan tombol **Bantuan** di bilah atas, misalnya untuk meminta dokumen yang belum ada di
  knowledge base. Kosongkan untuk menyembunyikan tombolnya. Alamatnya dikirim lewat `/api/health`, tidak ditulis
  di HTML.
- [`data/fakultas.yaml`](data/fakultas.yaml): daftar fakultas dan prodinya (71 Sarjana + 22 Sarjana Terapan, sumber:
  [admissions.ugm.ac.id](https://admissions.ugm.ac.id/v26/program/sarjana-dan-sarjana-terapan/), tahun akademik 2025/2026;
  + 1 Magister Terapan di Sekolah Vokasi). Tulis nama prodi persis seperti di dokumen resmi, karena nama itu dipakai
  untuk mencari bagian dokumen yang membahas prodi tersebut. Folder untuk fakultas baru dibuat otomatis saat server
  dijalankan ulang.
- `models.llm.thinking_level`: tingkat *thinking* Gemini (`low` = cepat dan hemat). Jika model menolak
  parameter ini, permintaan otomatis diulang tanpa parameter tersebut.
- `models.llm_cadangan`: penyedia cadangan berformat API OpenAI, default Qwen 3.7 Flash lewat Helipod (±Rp4 per
  pertanyaan). Alibaba Cloud langsung (region Singapura) juga bisa; contohnya ada di komentar `config.yaml`.
  Urutannya: model Gemini utama, model cadangan Gemini, lalu Qwen. Pindah ke Qwen terjadi bila semua model Gemini
  gagal (kuota habis, sibuk, API key salah) atau Gemini belum mulai menjawab setelah `models.llm.switch_after_s`
  (15 detik). Penyedia yang baru gagal dilewati selama `cooldown_s` (60 detik). Perpindahan hanya terjadi sebelum
  token pertama keluar, jadi jawaban tidak pernah tercampur dari dua model. Penyedia lain berformat sama
  (DeepSeek, Groq, OpenRouter) bisa dipakai dengan mengganti `base_url`, `model`, dan `api_key_env`.
  `enable_thinking: false` mematikan mode "berpikir" Qwen agar jawaban lebih cepat mulai. Bila gateway menolak
  parameter itu (atau `stream_options`), permintaan diulang tanpanya. Teks "berpikir" tidak pernah tampil, termasuk
  bila gateway menyelipkannya di awal jawaban dalam tag `<think>`.

## Deploy

### Hugging Face Spaces (disarankan, gratis)

Tier CPU gratis (2 vCPU, 16 GB RAM) cukup untuk proyek ini. Header di atas README ini sudah berisi konfigurasi
Space (SDK Docker, port 7860).

1. Buat Space baru di https://huggingface.co/new-space, pilih SDK **Docker** (template *Blank*).
2. Di **Settings → Variables and secrets**, tambahkan *secret* `GEMINI_API_KEY` (dan `HELIPOD_AI_KEY` untuk
   cadangan Qwen, serta `ADMIN_TOKEN` bila panel admin dipakai). Jangan menaruh keduanya di berkas mana pun yang diunggah.
3. Unggah isi folder ini. Cara paling mudah adalah lewat CLI, yang otomatis menangani berkas biner (PDF, `.npy`,
   SQLite):

   ```bash
   pip install -U huggingface_hub && hf auth login
   ```

   ```bash
   hf upload NAMA_AKUN/NAMA_SPACE . . --repo-type=space --exclude ".venv/*" ".env" "config.local.yaml" \
     "backup-kb/*" "data/scrape/*" "**/__pycache__/*" ".pytest_cache/*"
   ```

   Repo Space publik bisa dilihat siapa saja, jadi semua yang diunggah ikut terbuka: kode, `config.yaml`
   (termasuk `kontak.email`), dan `data/kb`. Cadangan di `backup-kb/` dan `.env` sudah dikecualikan perintah di
   atas.

   Space akan mem-build `Dockerfile` (±5 menit), lalu aplikasi bisa dibuka di `https://NAMA_AKUN-NAMA_SPACE.hf.space`.

### VPS sendiri (Docker Compose + HTTPS otomatis)

`docker-compose.yml` menjalankan aplikasi di belakang [Caddy](https://caddyserver.com), yang mengurus sertifikat
HTTPS Let's Encrypt secara otomatis. Cukup isi `GEMINI_API_KEY` dan `DOMAIN` di `.env`, lalu:

```bash
docker compose up -d --build
```

Langkah lengkapnya ada di **[DEPLOY-VPS.md](DEPLOY-VPS.md)**: kebutuhan VPS, DNS, firewall, swap, update, dan
cara mengatasi masalah umum.

### Layanan lain (Cloud Run, Railway, Fly.io, …)

Pakai `Dockerfile` yang sama dan beri memori **minimal 2 GB**. Proses aplikasi memakai ±1,1–1,4 GB karena ada dua
model PyTorch, jadi paket hosting 512 MB atau 1 GB tidak cukup.

```bash
docker build -t siaugm .
```

```bash
docker run -p 7860:7860 --env-file .env siaugm
```

`--env-file` membaca API key dari `.env`, jadi kuncinya tidak tercatat di riwayat shell. Aplikasi menghitung IP
pengunjung dari proxy terdepan (`server.trusted_proxy_hops`, default 1), yang dipakai untuk batas pemakaian dan
penguncian token admin. Bila container langsung terbuka ke internet tanpa reverse proxy, set
`TRUSTED_PROXY_HOPS=0`. Bila ada dua lapis proxy yang sama-sama menambahkan IP (mis. load balancer Google Cloud),
set `2`.

## Mengelola knowledge base (admin)

### Panel admin di browser

Isi `ADMIN_TOKEN` di `.env` (acak, minimal 16 karakter), jalankan ulang server, lalu buka `/admin`. Token bisa
dibuat dengan:

```bash
python3 -c "import secrets; print(secrets.token_urlsafe(24))"
```

Di panel itu:

- **Unggah PDF** ke koleksi universitas, salah satu fakultas, atau salah satu program studi. Prodi dipilih di
  sebelah fakultas; "Semua prodi" berarti dokumen tingkat fakultas. Satu atau banyak berkas sekaligus (seret ke
  kotak unggah), maksimal 60 MB per berkas (`admin.max_upload_mb`).
- **Proses otomatis di server.** Teks diekstrak dan dibersihkan, lalu dipotong menjadi chunk. Chunk baru di-embed
  dan indeks koleksi ditukar. Kemajuan tiap berkas tampil di panel, dan chatbot langsung memakai dokumen baru
  tanpa restart.
- **Dokumen yang sama diganti.** Mengunggah ulang PDF yang identik, atau dengan URL sumber yang sama, menggantikan
  versi lama.
- **PDF hasil scan ditolak.** PDF tanpa lapisan teks tidak bisa di-chunk karena tidak ada OCR.
- **Lihat, salin, pindahkan, dan hapus dokumen** per koleksi.
  - Menu *Pindahkan…* memindahkan dokumen (beserta PDF-nya) ke universitas, ke tingkat fakultas, atau ke salah
    satu prodi di fakultas yang sama, lalu indeks kedua koleksi dibangun ulang. Contohnya panduan magang Ilmu
    Komputer yang telanjur diunggah ke tingkat fakultas MIPA.
  - Tombol *Salin…* membuka daftar tujuan bercentang, untuk menyalin satu dokumen ke beberapa koleksi sekaligus,
    misalnya panduan departemen ke tiap prodinya. Dokumen asalnya tetap ada; pindahkan atau hapus sendiri bila
    tidak diperlukan. Tujuan yang sudah berisi dokumen itu dilewati.
- **Bangun ulang indeks** bila koleksi ditandai belum mutakhir, misalnya server mati di tengah proses.

Tanpa `ADMIN_TOKEN`, semua endpoint `/api/admin/*` menolak permintaan. Sepuluh kali token salah dari satu IP dalam 15
menit membuat IP itu ditolak sementara. Di VPS, `/admin` bisa dibatasi ke IP tertentu dengan `ADMIN_ALLOW_IPS`
(lihat DEPLOY-VPS.md). Embedding di CPU berjalan ±5 chunk/detik per 2 vCPU. Untuk menambah puluhan PDF tebal
sekaligus, ingest di laptop dengan GPU lewat CLI di bawah, lalu sinkronkan dengan `sync-kb.sh`.

### Sinkronisasi laptop ↔ VPS (`sync-kb.sh`)

Setelah VPS menerima unggahan lewat `/admin`, `data/kb` di VPS adalah data utama. Untuk ingest besar di laptop:

```bash
./sync-kb.sh tarik user@IP_VPS
```

```bash
python -m tools.kb --fakultas teknik ingest folder_pdf/ --category kurikulum
```

```bash
./sync-kb.sh dorong user@IP_VPS
```

Skrip menampilkan berkas yang akan berubah dan meminta konfirmasi. Setelah itu skrip menghentikan aplikasi
sebentar, baik di VPS maupun container lokal yang me-mount `data/kb`, agar SQLite tidak sedang ditulis.
Isi sisi tujuan dicadangkan ke `backup-kb/` (5 terakhir), disalin dengan `rsync --delete`, lalu aplikasi
dinyalakan lagi, juga bila penyalinan gagal. `--dry-run` hanya menampilkan perubahan. Folder proyek di VPS
selain `~/siaugm` ditulis sebagai `user@IP_VPS:/path`. Jangan unggah lewat `/admin` di antara `tarik` dan
`dorong`.

### Lewat command line

```bash
pip install -r requirements-admin.txt
```

```bash
python -m scraper --ingest ugm
```

Perintah di atas mengunduh ulang dokumen dari `scraper/seeds.yaml`, membersihkan teksnya, lalu memasukkannya ke
KB dan membangun indeks. Perintah lain yang tersedia:

```bash
python -m tools.kb ingest berkas.pdf --category peraturan
```

```bash
python -m tools.kb docs
```

```bash
python -m tools.kb delete 42
```

Untuk dokumen satu prodi, tambahkan `--prodi` (slug = nama prodi huruf kecil dengan `-`):

```bash
python -m tools.kb --fakultas mipa --prodi ilmu-komputer ingest panduan_magang.pdf --category lainnya
```

```bash
python -m tools.kb --fakultas mipa pindah 3 --ke prodi/mipa/ilmu-komputer
```

Untuk dokumen departemen yang berlaku di beberapa prodi, salin ke tiap prodi (asalnya tetap ada; hapus atau
pindahkan sendiri bila tidak diperlukan lagi); di panel admin, pakai tombol *Salin…*:

```bash
python -m tools.kb --fakultas sekolah-vokasi salin 2 --ke prodi/sekolah-vokasi/teknologi-rekayasa-internet
```

Setiap dokumen yang di-ingest otomatis disalin ke `files/` di koleksinya, sehingga penampil PDF langsung bisa
menampilkannya.

Tanpa opsi, perintah di atas bekerja pada koleksi universitas (`data/kb/ugm/`). Untuk dokumen yang hanya berlaku
di satu fakultas (kurikulum, panduan akademik, kalender fakultas, …), tambahkan `--fakultas` dengan slug dari
`data/fakultas.yaml`:

```bash
python -m tools.kb --fakultas teknik ingest panduan_akademik_ft.pdf --category peraturan
```

```bash
python -m tools.kb --fakultas teknik ask "Berapa SKS minimal untuk kerja praktik?"
```

`python -m tools.kb list` menampilkan isi semua koleksi. Dokumen yang salah koleksi bisa dipindah beserta
berkas aslinya, lalu indeks kedua koleksi dibangun ulang. Nomor dokumen bisa dilihat dengan `docs`:

```bash
python -m tools.kb pindah 40 --ke fakultas/mipa
```

**Aturan chunking** (`rag/text.py`, ±180 kata per potongan, overlap 40 kata): satu potongan tidak pernah memuat dua
bagian dokumen. Setiap judul bagian (BAB, "A. JUDUL", judul bernomor seperti "1.5.8 Membangun Desa/KKN" atau
"1.5.8.1 Latar Belakang", judul huruf kapital) memulai potongan baru, dan label `[Bagian: …]` disusun mengikuti
nomor induknya. Baris tabel dan kepala halaman ("TOTAL 100 906 20 SKS", "54 PANDUAN AKADEMIK") tidak dianggap judul.
Daftar isi dibuang (`rag/cleaning.py`).

Beberapa PDF memakai font bermetrik rusak, misalnya Panduan Akademik S1 FKG, FaPet, dan Teknik Geologi. Di PDF
seperti ini, kotak setiap kata tercatat setinggi ±6 kali ukuran hurufnya. Akibatnya, saat diekstrak, baris-baris
saling bertumpuk:
- kata di ujung baris jadi lengket ("yangdilaksanakan");
- judul tercampur paragraf ("KULIAHKuliah");
- sorotan di penampil menutupi 4 baris sekaligus.

`rag/pdftext.py` mendeteksi halaman semacam ini lalu mengekstraknya dengan tinggi glyph = ukuran font. Halaman
normal tidak diubah, karena opsi itu justru membuat sel tabel dua baris jadi lengket.

Aturan ini mengganti versi lama yang sering menggabungkan akhir satu bagian dengan awal bagian berikutnya (15%
potongan). Contohnya, "Bagaimana mekanisme KKN?" pernah dijawab dengan alur Proyek Independen karena keduanya
berada di satu potongan. Uji 50 pertanyaan dari judul bagian di 15 dokumen:

| Chunking | Jawaban di 5 besar | Peringkat 1 | Potongan campur per konteks |
|---|---|---|---|
| Lama | 84% | 64% | 2,5 |
| Baru (180 kata) | 86% | 68% | 0,0 |

Potongan 140 atau 120 kata justru sedikit lebih buruk (82%, 62–64%).

Saat aturan cleaning atau chunking di `rag/` berubah, proses ulang PDF yang sudah ada dari salinan aslinya. Pakai
`--dry-run` dulu untuk melihat dokumen mana saja yang berubah. Hanya dokumen yang chunk-nya berbeda yang diganti,
lalu indeks diperbarui:

```bash
python -m tools.kb rechunk --dry-run
```

```bash
python -m tools.kb rechunk
```

Teks PDF dibersihkan sebelum di-chunk: header/footer berulang dan nomor halaman dibuang, baris terpotong
disambung, dan daftar **"Tembusan:"** di akhir surat/keputusan dibuang. Daftar itu hanya berisi penerima salinan,
bukan isi dokumen.

## Struktur

```
app.py               server FastAPI: antarmuka + API + penampil dokumen + pembatas pemakaian + API admin
rag/admin.py         antrean tugas panel admin (unggah -> chunking -> embedding -> indeks, hapus, pindah, indeks ulang)
rag/                 pipeline RAG: store (SQLite), indeks vektor/BM25, model, klien Gemini + cadangan (models/chain.py,
                     models/openai_compat.py), sumber.py (render & sorotan PDF), pdftext.py (ekstraksi teks
                     PDF yang tahan font bermetrik rusak), nonformal.py (pembakuan pertanyaan gaya chat)
web/static/          antarmuka (index.html, app.css, app.js, logo) + panel admin (admin.html/.css/.js)
data/kb/ugm/         knowledge base universitas: kb.sqlite, index/, files/ (PDF & HTML asli)
data/kb/fakultas/    satu knowledge base per fakultas (struktur sama), mis. data/kb/fakultas/teknik/
data/kb/prodi/       knowledge base per prodi, dibuat saat diisi, mis. data/kb/prodi/mipa/ilmu-komputer/
data/fakultas.yaml   daftar fakultas & prodi UGM
scraper/, tools/     alat admin: scraping dokumen resmi & CLI knowledge base
tests/               uji otomatis (pytest)
Dockerfile           image aplikasi (dipakai juga oleh Hugging Face Spaces)
docker-compose.yml   deploy VPS: aplikasi + Caddy (HTTPS); panduan di DEPLOY-VPS.md
sync-kb.sh           sinkronisasi data/kb laptop ↔ VPS (tarik/dorong) dengan cadangan otomatis
```

## Catatan

- **Bukan layanan resmi UGM.** Jawaban bisa keliru. Dokumen sumber selalu ditampilkan supaya pengguna bisa
  memeriksanya sendiri.
- Pertanyaan dan potongan dokumen dikirim ke Google Gemini (atau ke Qwen lewat Helipod bila Gemini tidak
  tersedia) untuk menyusun jawaban. Di tier gratis, Google dapat memakai data tersebut untuk meningkatkan
  layanannya, jadi jangan masukkan data pribadi. Kebijakan privasi Helipod tidak menyebut apakah isi permintaan
  disimpan.
- PDF di `data/kb/ugm/files/` adalah salinan dokumen publik dari situs-situs UGM. Tautan ke sumber aslinya selalu
  ditampilkan.
- Percakapan bersifat satu-giliran: setiap pertanyaan dijawab sendiri-sendiri tanpa mengingat pertanyaan
  sebelumnya.
- Batas pemakaian disimpan di memori proses. Jika server dijalankan lebih dari satu instance, batasnya berlaku per
  instance.
