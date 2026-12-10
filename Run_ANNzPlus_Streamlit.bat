@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    set "ANNZ_PYTHON=%~dp0.venv\Scripts\python.exe"
) else (
    set "ANNZ_PYTHON=python"
)

rem Streamlit is optional from version 5.8.0: offer to install it if missing.
"%ANNZ_PYTHON%" -c "import streamlit" >nul 2>nul
if errorlevel 1 (
    echo The older Streamlit interface needs the Streamlit package, which is
    echo not part of the standard installation ^(about 190 MB download^).
    echo The web app ^(Run_ANNzPlus.bat^) does not need it.
    set "ANNZ_ANSWER="
    set /p "ANNZ_ANSWER=Install Streamlit now? Type y and press Enter [n]: "
    call :install_streamlit
    if errorlevel 1 goto failed
)

echo Starting the older Streamlit version of the ANNzPlus Python app...
"%ANNZ_PYTHON%" -m streamlit run "%~dp0app.py"
if errorlevel 1 goto failed
endlocal
exit /b 0

:install_streamlit
if /i not "%ANNZ_ANSWER%"=="y" (
    echo Streamlit was not installed.
    exit /b 1
)
"%ANNZ_PYTHON%" -m pip install "streamlit>=1.40,<2"
exit /b %errorlevel%

:failed
echo.
echo The app could not start.
if not exist ".venv\Scripts\python.exe" (
    echo Run Install_ANNzPlus.bat first to create the environment and install dependencies.
) else (
    echo Check the Python dependencies in the .venv environment.
)
echo.
pause
endlocal
exit /b 1
