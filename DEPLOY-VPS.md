# Deploy ke VPS sendiri

Panduan ini memakai `docker-compose.yml` dan `Caddyfile` di folder ini. Susunannya:

```
Pengunjung ──HTTPS──▶ Caddy (port 80/443) ──▶ app (port 7860, tidak terbuka ke internet)
                     sertifikat Let's Encrypt
                     diurus otomatis
```

Caddy juga mengganti header `X-Forwarded-For` dengan IP asli pengunjung. Karena itu, batas pemakaian per-IP di
aplikasi tidak bisa diakali dengan memalsukan header tersebut.

## 1. Yang dibutuhkan

| | Minimal | Catatan |
|---|---|---|
| RAM | **2 GB** | Proses aplikasi memakai ±1,1–1,4 GB: dua model fp32 ±0,95 GB, sisanya PyTorch. VPS 1 GB masih bisa jalan dengan swap 2 GB, tapi jawaban akan lambat setiap kali bagian model yang ter-swap dimuat lagi. |
| CPU | 2 vCPU | Pencarian dokumen ±3–5 detik per pertanyaan dengan 2 vCPU. Hampir semua waktu itu habis di reranker. |
| Disk kosong | 15 GB | Image Docker ±4 GB setelah diekstrak, ditambah ruang untuk proses build. |
| OS | Ubuntu 22.04/24.04 atau Debian 12 | Arsitektur x86_64 (amd64). VPS ARM belum diuji. |
| Domain | 1 subdomain | Boleh subdomain gratis, misalnya dari DuckDNS (`namamu.duckdns.org`). |
| API key | Gemini | Buat di https://aistudio.google.com/apikey. Opsional: key [Helipod](https://helipod.io) untuk cadangan Qwen. |

## 2. Arahkan domain ke VPS

Di pengelola DNS domainmu, buat record **A** yang mengarah ke IP publik VPS. Tambahkan juga **AAAA** jika VPS
punya IPv6. Cek dari laptop:

```bash
dig +short siaugm.contoh.com
```

Hasilnya harus IP VPS. Bila pengelola DNS punya fitur **Proxy** (mis. "Proxied" di DNSCloud.ID atau awan oranye di
Cloudflare), **matikan** untuk record ini (DNS saja): selama menyala, DNS menjawab IP server proxy, Caddy gagal
mengambil sertifikat, dan semua pengunjung terlihat ber-IP sama sehingga batas per IP tidak bekerja.

Pastikan juga VPS punya **IPv4 publik sendiri (IP dedicated)**, bukan IP bersama/NAT yang hanya memberi beberapa
port (alamat seperti `IP:20171`). Tanpa port 80/443 sendiri, HTTPS otomatis tidak bisa jalan.

Lakukan langkah ini **sebelum** menjalankan Caddy. Kalau DNS belum benar, Caddy gagal
mengambil sertifikat. Caddy akan terus mencoba ulang, tapi Let's Encrypt membatasi jumlah percobaan yang gagal.

## 3. Siapkan VPS

Masuk ke VPS (`ssh user@IP_VPS`), lalu jalankan perintah berikut.

Perbarui sistem:

```bash
sudo apt update && sudo apt upgrade -y
```

Pasang Docker dan Docker Compose dari repositori Ubuntu:

```bash
sudo apt install -y docker.io docker-compose-v2 rsync
```

Izinkan user biasa menjalankan Docker. Setelah ini, **logout lalu login lagi**:

```bash
sudo usermod -aG docker $USER
```

Buka firewall hanya untuk SSH, HTTP, dan HTTPS (termasuk HTTP/3 di UDP 443):

```bash
sudo ufw allow OpenSSH && sudo ufw allow 80/tcp && sudo ufw allow 443/tcp && sudo ufw allow 443/udp && sudo ufw enable
```

Jika penyedia VPS punya firewall sendiri (*security group* atau *cloud firewall*), buka port 80 dan 443 di
sana juga.

Buat swap 2 GB. Langkah ini sangat disarankan, terutama untuk VPS 1–2 GB:

```bash
sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile && echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

## 4. Salin proyek ke VPS

Dari **laptop**, di folder `SIAUGM`. Berkas `.env` dan cadangan `backup-kb/` sengaja tidak ikut dikirim:

```bash
rsync -av --exclude .venv --exclude .env --exclude config.local.yaml --exclude backup-kb --exclude '__pycache__' --exclude .pytest_cache ./ user@IP_VPS:~/siaugm/
```

Kalau proyek ini sudah ada di GitHub, `git clone` di VPS juga bisa. Folder `data/kb/` (knowledge base, ±130 MB)
tidak ikut git (lihat `.gitignore`), jadi kirim terpisah setelah clone: `./sync-kb.sh dorong user@IP_VPS`.

Aplikasi di container berjalan sebagai UID 1000 dan menulis ke `data/kb/` (dokumen yang diunggah lewat panel
admin). Di VPS, berikan folder itu ke UID tersebut:

```bash
cd ~/siaugm && sudo chown -R 1000:1000 data/kb
```

## 5. Isi `.env` di VPS

Buat berkas `~/siaugm/.env`:

```bash
cd ~/siaugm && nano .env
```

Isinya:

```
GEMINI_API_KEY=isi-api-key-kamu
HELIPOD_AI_KEY=isi-api-key-helipod
DOMAIN=siaugm.contoh.com
ADMIN_TOKEN=isi-token-acak-minimal-16-karakter
```

`DOMAIN` wajib: tanpa baris ini `docker compose up` berhenti dengan pesan "required variable DOMAIN is missing".

`HELIPOD_AI_KEY` opsional: Qwen 3.7 Flash lewat [Helipod](https://helipod.io) (bayar Rupiah) dipakai sebagai
cadangan bila Gemini gagal atau belum menjawab setelah 15 detik. Pasang batas belanja bulanan untuk key itu di
dashboard Helipod.

`ADMIN_TOKEN` mengaktifkan panel unggah PDF di `https://domain-kamu/admin`. Buat token acak dengan
`python3 -c "import secrets; print(secrets.token_urlsafe(24))"`. Kosongkan bila panel tidak dipakai.

Opsional: batasi panel admin ke IP tertentu, misalnya IP rumah atau kantor. Pisahkan dengan spasi; boleh
memakai CIDR. IP lain akan mendapat 404 untuk `/admin` dan `/api/admin/*`:

```
ADMIN_ALLOW_IPS=203.0.113.7 10.8.0.0/24
```

Jangan pakai ini bila IP internetmu berganti-ganti, karena panel bisa terkunci sendiri. Ubah nilainya lalu
`docker compose up -d caddy`.

Lalu batasi aksesnya hanya untuk user kamu:

```bash
chmod 600 .env
```

Variabel opsional lain ada di `.env.example`, misalnya `GEMINI_MODEL` dan `GEMINI_FALLBACK_MODELS`.

## 6. Jalankan

```bash
docker compose up -d --build
```

Build pertama makan waktu 5–15 menit, karena harus mengunduh PyTorch CPU, paket Python, dan dua model (±1,5 GB
total). Caddy baru menyala setelah aplikasi selesai memuat model dan dinyatakan *healthy*.

Untuk memeriksa hasilnya:

- Status container. `app` harus `(healthy)` dan `caddy` harus `Up`:

  ```bash
  docker compose ps
  ```

- Log Caddy. Cari pesan `certificate obtained successfully`:

  ```bash
  docker compose logs caddy | grep -i certificate
  ```

- Cek dari laptop:

  ```bash
  curl https://siaugm.contoh.com/api/health
  ```

Lalu buka `https://siaugm.contoh.com` di browser.

### Jika VPS lambat atau kecil: build di laptop, kirim image-nya

Dari laptop:

```bash
docker build -t siaugm:latest . && docker save siaugm:latest | gzip | ssh user@IP_VPS 'gunzip | docker load'
```

Di VPS, jalankan tanpa `--build`:

```bash
docker compose up -d
```

Laptop dan VPS harus sama-sama x86_64. Image dari Mac M1/M2/M3 (ARM) tidak bisa langsung dipakai di VPS x86.

## 7. Operasional sehari-hari

Semua perintah dijalankan dari folder `~/siaugm` di VPS.

- **Lihat log aplikasi** (durasi jawaban, nomor sumber yang dikutip, perpindahan ke Qwen, error Gemini/Qwen):

  ```bash
  docker compose logs -f --tail 100 app
  ```

- **Tambah dokumen:** buka `https://domain-kamu/admin`, masuk dengan `ADMIN_TOKEN`, pilih koleksi (universitas,
  fakultas, atau program studi), lalu unggah PDF. Dokumen yang salah tempat bisa dipindah (*Pindahkan…*) atau
  disalin ke beberapa prodi (*Salin…*). Server otomatis mengekstrak teks, memotongnya menjadi chunk, membuat
  embedding, dan memperbarui indeks. Chatbot langsung memakai dokumen baru tanpa restart. Embedding di CPU VPS
  berjalan ±5 chunk/detik per 2 vCPU (PDF 200 halaman ≈ 600 chunk ≈ 2 menit); selama itu jawaban chat sedikit
  lebih lambat.

- **Perbarui kode:** kirim ulang folder dengan `rsync` (atau `git pull`), lalu build ulang. Hanya layer kode
  yang di-build ulang, jadi prosesnya cepat. **Kecualikan `data/kb`** setelah ada dokumen yang diunggah lewat
  panel admin, agar tidak tertimpa salinan dari laptop:

  ```bash
  rsync -av --exclude .venv --exclude .env --exclude config.local.yaml --exclude backup-kb --exclude '__pycache__' --exclude .pytest_cache --exclude data/kb ./ user@IP_VPS:~/siaugm/
  ```

  ```bash
  docker compose up -d --build
  ```

- **Cadangkan knowledge base** (berisi dokumen yang diunggah lewat panel admin). Dari laptop:

  ```bash
  ./sync-kb.sh tarik user@IP_VPS
  ```

  Isi `data/kb` laptop menjadi sama dengan VPS; versi laptop sebelumnya disimpan di `backup-kb/`. Atau
  langsung di VPS:

  ```bash
  tar czf kb-$(date +%F).tar.gz data/kb
  ```

- **Ingest banyak PDF di laptop (GPU), lalu kirim ke VPS:** `./sync-kb.sh tarik user@IP_VPS`, lalu ingest di
  laptop, lalu `./sync-kb.sh dorong user@IP_VPS`. Skrip menghentikan app di VPS sebentar selama penyalinan dan
  mencadangkan `data/kb` VPS ke `~/siaugm/backup-kb/` sebelum ditimpa. Jangan unggah lewat `/admin` di antara
  `tarik` dan `dorong`.

- **Ubah batas pemakaian** (bagian `limits:` di `config.yaml`) atau model: edit `config.yaml`, lalu jalankan
  perintah build ulang di atas. `config.local.yaml` tidak ikut masuk ke image.

- **Restart aplikasi:**

  ```bash
  docker compose restart app
  ```

- **Hentikan semua container:**

  ```bash
  docker compose down
  ```

  Jangan tambahkan `-v`. Opsi itu menghapus volume `caddy_data` yang berisi sertifikat HTTPS.

- **Bersihkan image lama** setelah beberapa kali update, supaya disk tidak penuh:

  ```bash
  docker image prune -f
  ```

Container otomatis menyala lagi setelah VPS reboot (`restart: unless-stopped`).

## 8. Keamanan dan biaya

- **Jangan pernah commit `.env`.** Berkas ini sudah tercantum di `.gitignore` dan `.dockerignore`.
- **Batasi API key Gemini.** Di Google Cloud Console (APIs & Services → Credentials), set *API restrictions*
  hanya ke **Generative Language API**. Jika billing diaktifkan, pasang *budget alert*.
- **Batas pemakaian bawaan aplikasi:** 6 pertanyaan per menit dan 60 per hari per IP, 30 per menit untuk semua
  pengunjung, dan maksimal 4 panggilan Gemini bersamaan. Atur di `config.yaml` sesuai kuota API key-mu.
- **Panel admin:** isi `ADMIN_ALLOW_IPS` dengan IP rumah/kampus/VPN-mu bila memungkinkan, agar `/admin` bahkan
  tidak terlihat dari IP lain. Token admin disimpan browser hanya selama tab terbuka (`sessionStorage`).
- **Header keamanan:** aplikasi mengirim Content-Security-Policy (skrip hanya dari server sendiri),
  `X-Frame-Options: DENY`, `nosniff`, dan HSTS untuk domain HTTPS. Dokumentasi API otomatis (`/docs`,
  `/openapi.json`) dimatikan.
- **IP pengunjung** diambil dari `X-Forwarded-For` yang ditulis Caddy (`server.trusted_proxy_hops: 1`). Nilai yang
  dikirim pengunjung sendiri diganti Caddy, jadi batas per IP dan penguncian token admin tidak bisa diakali.
- **Log** hanya berisi alamat permintaan, IP, waktu, dan durasi jawaban; isi pertanyaan pengunjung tidak dicatat.
  Log dirotasi otomatis (3 × 10 MB per container).
- **Hanya port 22, 80, dan 443 yang terbuka.** Port aplikasi (7860) tidak dipublikasikan.

  Docker menulis aturan firewall sendiri dan melewati `ufw`. Jadi jangan menambahkan `ports:` ke service `app`.

- **SSH:** login pakai SSH key, lalu matikan login dengan password. Caranya: set `PasswordAuthentication no` di
  `/etc/ssh/sshd_config`.

## 9. Masalah umum

| Gejala | Penyebab dan solusi |
|---|---|
| Browser menampilkan error sertifikat / Caddy log `challenge failed` | DNS belum mengarah ke VPS, atau port 80/443 tertutup (cek juga firewall di panel penyedia VPS). Perbaiki, lalu `docker compose restart caddy`. |
| `app` terus *restarting* / *unhealthy* | Lihat `docker compose logs app`. Jika ada `Killed` atau OOM (cek `sudo dmesg \| grep -i oom`), RAM kurang. Tambah swap atau naikkan paket VPS. |
| Jawaban: "Layanan AI sedang sangat sibuk" | Gemini membalas 503 "high demand" untuk model utama **dan** semua model cadangan, dan Qwen tidak tersedia (key Helipod kosong atau saldo AI habis, lihat log `saldo/kredit habis`). Gemini biasanya pulih sendiri; isi `HELIPOD_AI_KEY` agar Qwen mengambil alih. |
| Jawaban: "Kuota layanan AI sedang penuh" | Kuota API key (per menit/per hari, per model) habis. Tunggu, turunkan batas di `config.yaml`, atau aktifkan billing. |
| Build gagal karena `ReadTimeoutError` / `Temporary failure in name resolution` | Jaringan VPS sedang bermasalah. Jalankan ulang perintahnya: layer yang sudah selesai diambil dari cache. |
| Jawaban pertama setelah lama diam terasa lambat | Bagian model sedang di-swap. Normal di VPS dengan RAM pas-pasan, dan pertanyaan berikutnya akan cepat lagi. |
