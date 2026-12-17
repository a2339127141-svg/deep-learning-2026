@echo off
setlocal
pushd "%~dp0"
if errorlevel 1 (
    echo Unable to open the project folder.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" goto missing_venv
if not exist ".venv\Scripts\activate.bat" goto missing_venv

call ".venv\Scripts\activate.bat"
if errorlevel 1 (
    echo Unable to activate .venv.
    popd
    pause
    exit /b 1
)

python demo_app.py --weights checkpoints/simple_best.pt
set "launch_status=%errorlevel%"
popd
if not "%launch_status%"=="0" pause
exit /b %launch_status%

:missing_venv
echo Project virtual environment not found. Run these commands in the project folder:
echo   py -3.12 -m venv .venv
echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
popd
pause
exit /b 1
