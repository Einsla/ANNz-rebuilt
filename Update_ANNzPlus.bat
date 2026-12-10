@echo off
setlocal
rem The update may replace this file while it runs, so run from a copy.
if /i not "%~1"=="--running-copy" (
    copy /y "%~f0" "%TEMP%\ANNzPlus_Update.bat" >nul
    "%TEMP%\ANNzPlus_Update.bat" --running-copy "%~dp0"
    exit /b
)
cd /d "%~2"

echo ============================================
echo        ANNzPlus Python - Update
echo ============================================
echo.

if not exist ".venv\Scripts\python.exe" (
    echo ANNzPlus is not installed in this folder yet.
    echo Run Install_ANNzPlus.bat first.
    pause
    exit /b 1
)

echo Close the ANNzPlus app window before updating.
echo Your workspace in Documents and the installed Python packages are kept.
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "installation\windows\update.ps1"
set "UPDATE_RESULT=%errorlevel%"
if "%UPDATE_RESULT%"=="3" goto done
if not "%UPDATE_RESULT%"=="0" goto failed

echo.
echo Checking the Python packages. Only missing or too-old ones are installed;
echo the PyTorch build you chose before is kept.
".venv\Scripts\python.exe" "installation\windows\install.py" --keep
if errorlevel 1 goto failed

:done
echo.
echo ANNzPlus is up to date. Start it with the desktop shortcut or Run_ANNzPlus.bat.
pause
exit /b 0

:failed
echo.
echo The update did not finish. The error is shown above.
echo Check your internet connection and run Update_ANNzPlus.bat again;
echo it picks up where it stopped. Your workspace in Documents is not affected.
pause
exit /b 1
