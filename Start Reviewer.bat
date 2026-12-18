@echo off
title DeepFaune Reviewer - keep this window open while you work
cd /d "%~dp0"

rem ---- find Anaconda / Miniconda (the usual install folders)
set "CONDA_ACT="
for %%D in ("%USERPROFILE%\AppData\Local\anaconda3" "%USERPROFILE%\anaconda3" "%USERPROFILE%\AppData\Local\miniconda3" "%USERPROFILE%\miniconda3" "C:\ProgramData\anaconda3" "C:\ProgramData\miniconda3" "C:\anaconda3" "C:\miniconda3") do (
    if not defined CONDA_ACT if exist "%%~D\Scripts\activate.bat" set "CONDA_ACT=%%~D\Scripts\activate.bat"
)
if not defined CONDA_ACT (
    where conda >nul 2>nul && (call conda activate deepfaune-batch & goto run)
    echo.
    echo Anaconda / Miniconda was not found on this computer.
    echo Install Miniconda first: https://www.anaconda.com/download/success  ^(Miniconda, Windows^)
    echo then create the environment as described in reviewer\README.md and start this file again.
    echo.
    pause
    exit /b 1
)
call "%CONDA_ACT%" deepfaune-batch
if errorlevel 1 (
    echo.
    echo The environment "deepfaune-batch" does not exist yet on this computer. Create it once:
    echo    conda create -n deepfaune-batch python=3.12
    echo    conda activate deepfaune-batch
    echo    pip install flask pandas pyarrow numpy pyyaml pillow
    echo.
    pause
    exit /b 1
)

:run
echo Starting the reviewer - your browser will open in a moment.
echo Close this window to stop the reviewer.
python reviewer\app.py
pause
