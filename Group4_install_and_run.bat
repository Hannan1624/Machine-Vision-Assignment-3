@echo off
rem Group 4 defect inspection (METE 4500U): download, set up and start the app.
rem Double-click this file. It needs internet. The first run takes 10-20 minutes (Python packages).
rem Everything goes in %USERPROFILE%\Group4 and the Python environment in %USERPROFILE%\venvs\defect.

setlocal
set DEST=%USERPROFILE%\Group4
set ZIPURL=https://github.com/Hannan1624/Machine-Vision-Assignment-3/archive/refs/heads/main.zip
set PROJ=%DEST%\Machine-Vision-Assignment-3-main\defect-inspection
set PY=%USERPROFILE%\venvs\defect\Scripts\python.exe

echo.
echo === 1. Download the project from GitHub ===
if not exist "%DEST%" mkdir "%DEST%"
powershell -NoProfile -Command "Invoke-WebRequest -Uri '%ZIPURL%' -OutFile '%DEST%\project.zip'" || goto :failed
echo Unzipping ...
powershell -NoProfile -Command "Expand-Archive -Force '%DEST%\project.zip' '%DEST%'" || goto :failed
del "%DEST%\project.zip"
if not exist "%PROJ%\main.py" goto :failed

echo.
echo === 2. Python environment and packages (skipped if already done) ===
cd /d "%PROJ%"
call setup.bat
if not exist "%PY%" (
    echo The Python environment was not created. Fix the message above and run this file again.
    pause
    exit /b 1
)

echo.
echo === 3. Board files (optional) ===
echo The transistor works now. The two boards need about 2.6 GB more (PatchCore files + VisA photos).
choice /c YN /m "Download the board files now"
if errorlevel 2 goto :check
"%PY%" tools\download_data.py

:check
echo.
echo === 4. Quick check ===
"%PY%" main.py --selftest

echo.
echo === 5. Start the app ===
echo The project is in: %PROJ%
echo Next time, just double-click run_app.bat in that folder.
call run_app.bat
exit /b 0

:failed
echo.
echo Something went wrong (see the message above). Check the internet connection and run this file again.
pause
exit /b 1
