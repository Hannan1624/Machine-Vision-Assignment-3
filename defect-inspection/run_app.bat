@echo off
rem Double-click to start the defect inspection app (Inspect + Metrics tabs) in your browser.
rem Close this window (or press Ctrl+C in it) to stop the app.
cd /d "%~dp0"
set PY=%USERPROFILE%\venvs\defect\Scripts\python.exe
if not exist "%PY%" (
    echo Python environment not found at %PY%
    echo Run setup.bat once first.
    pause
    exit /b 1
)
echo Starting the app... it opens at http://localhost:5000  (about 20 seconds)
echo The very first run also downloads the pretrained network PatchCore uses (~260 MB, needs internet).
"%PY%" main.py --gui
pause
