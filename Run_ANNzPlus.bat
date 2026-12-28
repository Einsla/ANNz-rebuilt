@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    set "ANNZ_PYTHON=%~dp0.venv\Scripts\python.exe"
) else (
    set "ANNZ_PYTHON=python"
)

rem Use the code in this folder (src) rather than an older installed copy.
set "PYTHONPATH=%~dp0src"
echo Starting the ANNzPlus Python web app...
echo Your browser shows a loading screen, then the app at http://127.0.0.1:8765/
echo Keep this window open while you use the app. Close it to stop the app.
rem The app opens the browser on its loading screen at once and switches to
rem the app when it is ready.
"%ANNZ_PYTHON%" -m annz_rebuilt.webapp

if errorlevel 1 (
    echo.
    echo The app could not start.
    if not exist ".venv\Scripts\python.exe" (
        echo Run Install_ANNzPlus.bat first to create the environment and install dependencies.
    ) else (
        echo Check the Python dependencies in the .venv environment.
    )
    echo.
    pause
)
endlocal
