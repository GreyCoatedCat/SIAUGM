#!/usr/bin/env bash
# Sinkronisasi knowledge base (data/kb) antara laptop dan VPS dengan aman.
#
#   ./sync-kb.sh tarik  user@IP_VPS             VPS -> laptop  (backup, atau sebelum ingest besar di laptop)
#   ./sync-kb.sh dorong user@IP_VPS             laptop -> VPS  (setelah ingest di laptop)
#   ./sync-kb.sh dorong user@IP_VPS:~/siaugm    folder proyek di VPS selain ~/siaugm
#
# Opsi:
#   -n, --dry-run   tampilkan berkas yang akan berubah, tanpa menyalin apa pun dan tanpa menghentikan aplikasi
#   -y, --yes       jangan minta konfirmasi sebelum menimpa
#
# Yang dilakukan:
#   1. Aplikasi yang memakai data/kb dihentikan sebentar, di VPS (docker compose stop app) dan di laptop
#      (container yang me-mount data/kb), agar berkas SQLite tidak sedang ditulis saat disalin.
#   2. data/kb di sisi tujuan dicadangkan dulu ke backup-kb/ (5 cadangan terakhir disimpan).
#   3. rsync --delete: isi tujuan dibuat sama persis dengan sumber.
#   4. Aplikasi dinyalakan lagi, juga bila langkah di atas gagal.
#
# Setelah aplikasi di VPS menerima unggahan lewat /admin, data/kb di VPS adalah data utama: selalu
# "tarik" dulu sebelum ingest di laptop, lalu "dorong" kembali. Jangan unggah lewat /admin di antaranya.
#
# Butuh: ssh + rsync di laptop dan VPS, docker compose di VPS. Variabel SSH bisa diisi perintah ssh lain.
set -euo pipefail

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit "${1:-0}"; }

MODE="" TARGET="" DRY=0 YES=0
while (($#)); do
  case "$1" in
    tarik | dorong) MODE="$1" ;;
    -n | --dry-run) DRY=1 ;;
    -y | --yes) YES=1 ;;
    -h | --help) usage 0 ;;
    -*) echo "Opsi tidak dikenal: $1" >&2; usage 1 ;;
    *) TARGET="$1" ;;
  esac
  shift
done
[[ -n "$MODE" && -n "$TARGET" ]] || usage 1

HOST="${TARGET%%:*}"
RDIR="~/siaugm"
[[ "$TARGET" == *:* ]] && RDIR="${TARGET#*:}"
RDIR="${RDIR%/}"
[[ -n "$HOST" && -n "$RDIR" ]] || usage 1

cd "$(dirname "$0")"
LOCAL_KB="data/kb"
[[ -d "$LOCAL_KB" ]] || { echo "Folder $LOCAL_KB tidak ada. Jalankan skrip ini dari folder proyek SIAUGM." >&2; exit 1; }

SSH_BIN="${SSH:-ssh}"
CTL="${TMPDIR:-/tmp}/sync-kb-$$"
SSH_OPTS=(-o ControlMaster=auto -o "ControlPath=$CTL" -o ControlPersist=120)
ssh_r() { "$SSH_BIN" "${SSH_OPTS[@]}" "$HOST" "cd $RDIR && $*"; }
STAMP="$(date +%Y%m%d-%H%M%S)"
say() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mPeringatan:\033[0m %s\n' "$*" >&2; }

# ------------------------------------------------------------------ cek sisi VPS
say "Memeriksa $HOST:$RDIR"
ssh_r "test -f docker-compose.yml && test -d data/kb" ||
  { echo "Di $HOST tidak ada $RDIR/docker-compose.yml atau $RDIR/data/kb." >&2; exit 1; }
RUID="$(ssh_r 'id -u')"
RSYNC_PATH="rsync"
SUDO=""
if [[ "$RUID" != 0 && "$RUID" != 1000 ]]; then
  # Folder dimiliki UID 1000 (user di dalam container); user lain butuh sudo tanpa password untuk menulis.
  if [[ "$MODE" == dorong ]]; then
    ssh_r "sudo -n true" 2>/dev/null ||
      { echo "User di VPS (UID $RUID) bukan 1000/root dan tidak punya sudo tanpa password; data/kb tidak bisa ditulis." >&2; exit 1; }
    RSYNC_PATH="sudo -n rsync"
    SUDO="sudo -n "
  fi
fi
RSYNC=(rsync -a --delete --human-readable -e "$SSH_BIN ${SSH_OPTS[*]}" --rsync-path="$RSYNC_PATH")

if [[ "$MODE" == tarik ]]; then
  SRC="$HOST:$RDIR/data/kb/" DST="$LOCAL_KB/"
  WHERE="laptop ($PWD/$LOCAL_KB)"
else
  SRC="$LOCAL_KB/" DST="$HOST:$RDIR/data/kb/"
  WHERE="VPS ($HOST:$RDIR/data/kb)"
fi

# ------------------------------------------------------------------ pratinjau
say "Berkas yang akan berubah di $WHERE:"
if ! PLAN="$("${RSYNC[@]}" --dry-run --itemize-changes "$SRC" "$DST")"; then
  echo "rsync gagal membaca kedua sisi (lihat pesan di atas). Tidak ada yang diubah." >&2
  exit 1
fi
CHANGES="$(grep -v '^\.' <<<"$PLAN" || true)"  # baris '.' = hanya atribut, isi sama
if [[ -z "$CHANGES" ]]; then
  echo "   (tidak ada; kedua sisi sudah sama)"
  exit 0
fi
echo "$CHANGES" | sed 's/^/   /' | head -40
N="$(echo "$CHANGES" | wc -l)"
((N > 40)) && echo "   … dan $((N - 40)) lainnya"
((DRY)) && { say "Dry-run selesai, tidak ada yang diubah."; exit 0; }
if ((!YES)); then
  read -r -p "Timpa data/kb di $WHERE? Cadangannya disimpan dulu. [y/N] " ok
  [[ "$ok" == [yY]* ]] || { echo "Dibatalkan."; exit 1; }
fi

# ------------------------------------------------------------------ hentikan aplikasi
LOCAL_CTR=()
if command -v docker >/dev/null 2>&1; then
  KB_ABS="$(cd "$LOCAL_KB" && pwd -P)"
  while read -r id; do
    [[ -n "$id" ]] || continue
    if docker inspect --format '{{range .Mounts}}{{.Source}}{{"\n"}}{{end}}' "$id" | grep -qxF "$KB_ABS"; then
      LOCAL_CTR+=("$id")
    fi
  done < <(docker ps -q 2>/dev/null || true)
fi
REMOTE_WAS_UP=0
restart_all() {
  local rc=$?
  if ((REMOTE_WAS_UP)); then
    say "Menyalakan lagi aplikasi di VPS"
    ssh_r "docker compose start app" >/dev/null || warn "gagal menyalakan app di VPS; jalankan: cd $RDIR && docker compose up -d"
  fi
  if ((${#LOCAL_CTR[@]})); then
    say "Menyalakan lagi container lokal"
    docker start "${LOCAL_CTR[@]}" >/dev/null || warn "gagal menyalakan container lokal: ${LOCAL_CTR[*]}"
  fi
  "$SSH_BIN" -o "ControlPath=$CTL" -O exit "$HOST" 2>/dev/null || true
  exit "$rc"
}
trap restart_all EXIT

if ssh_r "docker compose ps --status running --services 2>/dev/null | grep -qx app"; then
  say "Menghentikan sementara aplikasi di VPS"
  ssh_r "docker compose stop app" >/dev/null
  REMOTE_WAS_UP=1
fi
if ((${#LOCAL_CTR[@]})); then
  say "Menghentikan sementara container lokal yang memakai data/kb"
  docker stop "${LOCAL_CTR[@]}" >/dev/null
fi

# ------------------------------------------------------------------ cadangkan tujuan
if [[ "$MODE" == tarik ]]; then
  mkdir -p backup-kb
  say "Mencadangkan data/kb laptop ke backup-kb/kb-laptop-$STAMP.tar.gz"
  tar czf "backup-kb/kb-laptop-$STAMP.tar.gz" data/kb
  ls -1t backup-kb/kb-laptop-*.tar.gz | tail -n +6 | xargs -r rm --
else
  say "Mencadangkan data/kb VPS ke $RDIR/backup-kb/kb-vps-$STAMP.tar.gz"
  ssh_r "mkdir -p backup-kb && ${SUDO}tar czf backup-kb/kb-vps-$STAMP.tar.gz data/kb && ls -1t backup-kb/kb-vps-*.tar.gz | tail -n +6 | xargs -r ${SUDO}rm --"
fi

# ------------------------------------------------------------------ salin
say "Menyalin ($MODE)"
"${RSYNC[@]}" --info=stats1 "$SRC" "$DST"
if [[ "$MODE" == dorong ]]; then
  # Aplikasi di container berjalan sebagai UID 1000 dan perlu menulis ke data/kb (panel /admin).
  if [[ "$RUID" != 1000 ]]; then
    ssh_r "${SUDO}chown -R 1000:1000 data/kb" || warn "gagal chown data/kb ke UID 1000 di VPS"
  fi
fi
say "Selesai."
