@echo off
setlocal

git rev-parse --show-toplevel >nul 2>&1
if errorlevel 1 (
    echo Error: Jalankan script ini dari dalam repository Git.
    exit /b 1
)

for /f "delims=" %%R in ('git rev-parse --show-toplevel') do set "REPO_ROOT=%%R"
pushd "%REPO_ROOT%" || exit /b 1

echo File yang lebih besar dari 50 MiB:
for /f "delims=" %%F in ('git -c core.quotepath^=false ls-files --cached --others --exclude-standard') do (
    if exist "%%F" (
        for %%A in ("%%F") do if %%~zA GTR 52428800 echo %%~zA bytes "%%F"
    )
)

popd
echo proses selesai
endlocal
