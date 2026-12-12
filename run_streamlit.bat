@echo off
title Wikiz - Streamlit Portal
echo ================================================================
echo  Menjalankan st Streamlit Portal
echo ================================================================

cd /d "%~dp0"

if not exist "%~dp0.venv\Scripts\activate.bat" (
    echo [ERROR] Virtual environment .venv tidak ditemukan!
    echo Silakan buat venv terlebih dahulu dengan: python -m venv .venv
    pause
    exit /b 1
)

call "%~dp0.venv\Scripts\activate.bat"
echo Menjalankan Streamlit...
"%~dp0.venv\Scripts\streamlit.exe" run st\streamlit_app.py

pause