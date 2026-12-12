@echo off
setlocal enabledelayedexpansion

:: 1. Validasi argumen pesan commit
if "%~1"=="" (
    echo [ERROR] Harap masukkan komentar commit.
    echo Contoh: c.cmd "pesan commit"
    exit /b 1
)

:: 2. Validasi apakah folder saat ini adalah repo Git
git rev-parse --is-inside-work-tree >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Direktori ini bukan repository Git.
    exit /b 1
)

echo Memeriksa file yang lebih besar dari 50 MB...

set "LARGE_FILE_FOUND=0"
:: Batas 50 MB dalam bytes (50 * 1024 * 1024 = 52428800)
set "MAX_SIZE=52428800"

:: 3. Cek hanya file baru & file yang diubah (mengabaikan file di .gitignore)
for /f "delims=" %%F in ('git ls-files --others --modified --exclude-standard') do (
    if exist "%%F" (
        for %%A in ("%%F") do (
            set "FSIZE=%%~zA"
            :: Padding nol agar perbandingan angka > 2GB tetap akurat di CMD
            set "PAD_FSIZE=000000000000000!FSIZE!"
            set "PAD_FSIZE=!PAD_FSIZE:~-15!"
            set "PAD_MAX=000000000000000%MAX_SIZE%"
            set "PAD_MAX=!PAD_MAX:~-15!"
            
            if "!PAD_FSIZE!" GTR "!PAD_MAX!" (
                echo [PERINGATAN] File terlalu besar ^(^> 50 MB^): "%%F" ^(!FSIZE! bytes^)
                set "LARGE_FILE_FOUND=1"
            )
        )
    )
)

:: 4. Batalkan proses jika ditemukan file > 50 MB
if "%LARGE_FILE_FOUND%"=="1" (
    echo.
    echo [BATAL] Ditemukan file dengan ukuran lebih dari 50 MB.
    echo Proses 'git add .' dan 'git commit' dibatalkan!
    exit /b 1
)

:: 5. Jalankan git add dan commit
echo Tidak ada file ^> 50 MB. Melanjutkan proses Git...
git add .
if errorlevel 1 (
    echo [ERROR] Gagal menjalankan 'git add .'.
    exit /b 1
)

git commit -m "%~1"
if errorlevel 1 (
    echo [ERROR] Gagal menjalankan 'git commit'.
    exit /b 1
)

echo.
echo [SUKSES] Perubahan berhasil di-commit!
endlocal