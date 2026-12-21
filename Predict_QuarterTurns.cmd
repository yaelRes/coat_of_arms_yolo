@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=python"
if exist "%~dp0.venv\Scripts\python.exe" set "PYTHON=%~dp0.venv\Scripts\python.exe"
if "%~1"=="" (
    echo Drag a photo or a folder of photos onto Predict_QuarterTurns.cmd.
    pause
    exit /b 1
)
"%PYTHON%" -B "%~dp0coat.py" predict --weights "%~dp0runs\coat_v1_tuned\weights\best.pt" --imgsz 960 --source "%~f1" %2 %3 %4 %5 %6 %7 %8 %9
set "RESULT=%ERRORLEVEL%"
pause
exit /b %RESULT%
