@echo off
title Wikiz - Virtual Environment (.venv)
echo ================================================================
echo  Mengaktifkan Python Virtual Environment (.venv) - Wikiz
echo ================================================================

cd /d "%~dp0"

if not exist "%~dp0.venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment .venv tidak ditemukan!
    echo Silakan buat venv terlebih dahulu dengan: python -m venv .venv
    pause
    exit /b 1
)

call "%~dp0.venv\Scripts\activate.bat"
echo Virtual environment aktif. Anda dapat menjalankan perintah Python/Streamlit di sini.
cmd /k
