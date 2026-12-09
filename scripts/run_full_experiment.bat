@echo off
chcp 65001 > nul
setlocal EnableExtensions

:: ============================================================================
:: ViScanRAG v2.0 (Package B - 12GB VRAM) - Full Experiment Runner
:: Chay xuyen suot: retrieval -> extra-seeds -> fusion -> qa -> judge -> analysis
:: Co cache tung anh/cau hoi: dung Ctrl+C luc nao cung duoc, chay lai se tiep tuc.
:: ============================================================================

:: 1. DIEN GEMINI API KEY CUA BAN VAO DAY (hoac dat trong file .env o thu muc goc)
::    Luu y: KHONG commit API key len GitHub!
set "GEMINI_API_KEY="

:: 2. So luong worker cho Gemini Judge:
::    - Dung key Free Tier: de 1 (tranh loi 429 qua gioi han toc do)
::    - Dung key tra phi (Pay-as-you-go): co the tang len 5
set "JUDGE_WORKERS=1"

:: Chuyen ve thu muc goc du an
cd /d "%~dp0.."

:: Tu dong doc GEMINI_API_KEY tu file .env (neu chua dien o tren)
if "%GEMINI_API_KEY%"=="" (
    if exist ".env" (
        for /f "usebackq tokens=1,* delims==" %%A in (".env") do (
            if /i "%%A"=="GEMINI_API_KEY" set "GEMINI_API_KEY=%%B"
        )
    )
)
if defined GEMINI_API_KEY set "GEMINI_API_KEY=%GEMINI_API_KEY:"=%"

set "PY=%CD%\.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo [ERROR] Khong tim thay Python venv tai: %PY%
    pause
    exit /b 1
)

echo ============================================================================
echo  ViScanRAG FULL EXPERIMENT START - %DATE% %TIME%
echo  Python : %PY%
if "%GEMINI_API_KEY%"=="" (
    echo  Judge  : CHUA CO GEMINI_API_KEY ^(se tu dong bo qua --stage judge^)
) else (
    echo  Judge  : DA DAT GEMINI_API_KEY ^(workers=%JUDGE_WORKERS%^)
)
echo ============================================================================
echo.

echo [1/6] Running --stage retrieval (P1, P2, P2b, P3 + BM25 on clean/mild/severe)...
"%PY%" scripts\run_package_b_12gb.py --stage retrieval
if errorlevel 1 goto :fail

echo.
echo [2/6] Running --stage extra-seeds (seeds 102, 202 for P1 + P3)...
"%PY%" scripts\run_package_b_12gb.py --stage extra-seeds
if errorlevel 1 goto :fail

echo.
echo [3/6] Running --stage fusion (P4 Hybrid RRF + Adaptive RRF)...
"%PY%" scripts\run_package_b_12gb.py --stage fusion
if errorlevel 1 goto :fail

echo.
echo [4/6] Running --stage qa (Qwen2.5-VL-3B open generator on 4 core branches)...
"%PY%" scripts\run_package_b_12gb.py --stage qa
if errorlevel 1 goto :fail

echo.
if "%GEMINI_API_KEY%"=="" (
    echo [5/6] [SKIP] GEMINI_API_KEY chua duoc dat - bo qua --stage judge.
    echo       Sau nay chi can dien key roi chay lai file nay hoac --stage judge.
) else (
    echo [5/6] Running --stage judge (Gemini 3.5 Flash-Lite, workers=%JUDGE_WORKERS%)...
    "%PY%" scripts\run_package_b_12gb.py --stage judge --workers %JUDGE_WORKERS%
    if errorlevel 1 goto :fail
)

echo.
echo [6/6] Running --stage analysis (Thong ke, bieu do 300 DPI, bang LaTeX)...
"%PY%" scripts\run_package_b_12gb.py --stage analysis
if errorlevel 1 goto :fail

echo.
echo ============================================================================
echo  [ALL DONE] HOAN THANH TOAN BO THUC NGHIEM - %DATE% %TIME%
echo  Ket qua luu tai: results\ va paper\tables\
echo ============================================================================
pause
exit /b 0

:fail
echo.
echo ============================================================================
echo  [FAILED] Co loi xay ra o buoc tren - %DATE% %TIME%
echo  Cac anh/cau hoi da xong van duoc giu trong cache. Chay lai se tiep tuc.
echo ============================================================================
pause
exit /b 1
