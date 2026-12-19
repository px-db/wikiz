@echo off
echo Mengekspor daftar paket Python ke requirements.txt...

:: Cek apakah folder virtual environment (venv) ada di direktori proyek
if exist "venv\Scripts\activate.bat" (
    echo Mengaktifkan virtual environment...
    call venv\Scripts\activate.bat
)

:: Jalankan pip freeze
pip freeze > requirements.txt

:: Cek apakah proses berhasil
if %errorlevel% equ 0 (
    echo Berhasil! File requirements.txt telah diperbarui.
) else (
    echo Gagal! Pastikan Python dan pip sudah terinstal atau terdaftar di PATH.
)

pause
