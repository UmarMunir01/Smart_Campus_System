@echo off
setlocal EnableExtensions
cd /d "%~dp0"

REM Prefer windowless Python Launcher (pyw) so no extra CMD window stays open
where pyw >nul 2>&1
if %errorlevel%==0 (
    pyw -c "import sys" >nul 2>&1
    if %errorlevel%==0 (
        start "" pyw "%~dp0main.py" --gui
        exit /b 0
    )
)

REM Check installed pythonw.exe while skipping broken Microsoft Store WindowsApps aliases
for /f "delims=" %%P in ('where pythonw 2^>nul') do (
    echo "%%P" | findstr /i "WindowsApps" >nul
    if errorlevel 1 (
        "%%P" -c "import sys" >nul 2>&1
        if not errorlevel 1 (
            start "" "%%P" "%~dp0main.py" --gui
            exit /b 0
        )
    )
)

REM Fallback to py or standard python.exe
where py >nul 2>&1
if %errorlevel%==0 (
    py -c "import sys" >nul 2>&1
    if %errorlevel%==0 (
        start "" py "%~dp0main.py" --gui
        exit /b 0
    )
)

for /f "delims=" %%P in ('where python 2^>nul') do (
    echo "%%P" | findstr /i "WindowsApps" >nul
    if errorlevel 1 (
        "%%P" -c "import sys" >nul 2>&1
        if not errorlevel 1 (
            start "" "%%P" "%~dp0main.py" --gui
            exit /b 0
        )
    )
)

echo [ERROR] Could not locate a working Python 3 interpreter to launch Smart Campus AI GUI.
echo Please ensure Python 3 is installed and added to PATH.
pause
exit /b 1
