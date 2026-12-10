@echo off
rem RYUKAI launcher: starts the local study assistant on http://127.0.0.1:8765/
rem Ctrl+C stops the server. Extra args (e.g. --port 9000) are passed through.
setlocal EnableDelayedExpansion
set "PYTHONUTF8=1"
rem %~dp0 is the repo root: this file lives at the root next to src\ and web\.
cd /d "%~dp0"

rem --- Find a Python interpreter that can actually run RYUKAI ---
rem Each candidate is verified by importing PyTorch and the server module; the
rem first one that passes wins. `py -3` is only a fallback, not a preference:
rem on some machines it points at a Python without torch. No absolute path is
rem hardcoded; if neither works, the user gets a clear error instead.
set "PYCMD="
for %%C in ("python", "py -3") do (
    if not defined PYCMD (
        %%C -c "import torch, src.study_assistant" >nul 2>nul
        if !errorlevel! equ 0 set "PYCMD=%%C"
    )
)
if defined PYCMD goto :found

echo.
echo [RYUKAI] No suitable Python interpreter found.
echo RYUKAI needs Python with PyTorch, for example:  python -m pip install torch
echo RYUKAI will not install anything for you.
echo.
pause
exit /b 1

:found
%PYCMD% -c "import sys, torch; print('[RYUKAI] ' + sys.executable + ' | Python ' + sys.version.split(' ')[0] + ' | PyTorch ' + torch.__version__)"

rem --- The production frontend must be built before starting ---
if exist "web\dist\index.html" goto :ready
echo.
echo [RYUKAI] React production build is missing: web\dist\index.html
echo Build it with:
echo     cd frontend
echo     npm install
echo     npm run build
echo npm install is only needed when node_modules is missing.
echo.
pause
exit /b 1

:ready
echo.
echo Starting RYUKAI Study Assistant. Default address: http://127.0.0.1:8765/
echo If you pass --port, the server prints the actual URL below.
echo Press Ctrl+C in this window to stop it.
echo.
%PYCMD% -X utf8 -m src.study_assistant %*
set "EXIT=%errorlevel%"
echo.
if %EXIT% equ 0 (
    echo [RYUKAI] Stopped.
) else (
    echo [RYUKAI] Failed with exit code %EXIT% - see errors above.
    rem Keep the console open on failure so the error is readable.
    pause
)
exit /b %EXIT%
