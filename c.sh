#!/usr/bin/env bash

# Cara menggunakan
# $ bash c.sh "pesan commit"
set -u

MAX_SIZE=$((50 * 1024 * 1024))

if [[ $# -lt 1 || -z ${1-} ]]; then
    echo "[ERROR] Harap masukkan komentar commit." >&2
    echo 'Contoh: ./c.sh "pesan commit"' >&2
    exit 1
fi

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "[ERROR] Direktori ini bukan repository Git." >&2
    exit 1
fi

echo "Memeriksa file yang lebih besar dari 50 MB..."

large_file_found=0
while IFS= read -r -d '' file; do
    [[ -f $file ]] || continue

    size=$(wc -c < "$file")
    size=${size//[[:space:]]/}

    if (( size > MAX_SIZE )); then
        printf '[PERINGATAN] File terlalu besar (> 50 MB): "%s" (%s bytes)\n' "$file" "$size"
        large_file_found=1
    fi
done < <(git ls-files -z --others --modified --exclude-standard)

if (( large_file_found )); then
    echo
    echo "[BATAL] Ditemukan file dengan ukuran lebih dari 50 MB."
    echo "Proses 'git add .' dan 'git commit' dibatalkan!"
    exit 1
fi

echo "Tidak ada file > 50 MB. Melanjutkan proses Git..."
if ! git add .; then
    echo "[ERROR] Gagal menjalankan 'git add .'" >&2
    exit 1
fi

if ! git commit -m "$1"; then
    echo "[ERROR] Gagal menjalankan 'git commit'." >&2
    exit 1
fi

echo
echo "[SUKSES] Perubahan berhasil di-commit!"
