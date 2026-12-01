@echo off
rem Run ONCE on a new computer: creates the Python environment and installs the packages (needs internet, ~10 min).
rem The environment lives in your user folder (short path) because Windows cannot handle long paths inside a venv.
cd /d "%~dp0"
set VENV=%USERPROFILE%\venvs\defect
if exist "%VENV%\Scripts\python.exe" (
    echo Environment already exists at %VENV% - nothing to do.
    pause
    exit /b 0
)
set PYEXE=
where python >nul 2>nul && set PYEXE=python
if not defined PYEXE (where py >nul 2>nul && set PYEXE=py -3)
if not defined PYEXE (
    echo Python 3.10 or newer is not installed. Install it from python.org - tick "Add python.exe to PATH" - then run this again.
    pause
    exit /b 1
)
echo Creating the Python environment in %VENV% ...
%PYEXE% -m venv "%VENV%" || (echo Could not create the environment. & pause & exit /b 1)
"%VENV%\Scripts\python.exe" -m pip install --upgrade pip
echo Installing PyTorch (CPU) ...
"%VENV%\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu || (echo PyTorch install failed - check the internet connection. & pause & exit /b 1)
echo Installing the other packages ...
"%VENV%\Scripts\python.exe" -m pip install -r requirements.txt || (echo Package install failed - check the internet connection. & pause & exit /b 1)
echo.
echo Done. Now double-click run_app.bat
pause
