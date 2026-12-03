@echo off
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"
echo ============================================================
echo  Sarvam assignment - downloading audio for 100 clips
echo  Leave this window open. The PC is kept awake while it runs.
echo ============================================================
set "PY=python"
where py >nul 2>nul
if %errorlevel%==0 set "PY=py -3"
%PY% --version
if errorlevel 1 (
  echo.
  echo Python was not found. Install Python 3.10+ from https://www.python.org/downloads/
  echo ^(tick "Add python.exe to PATH"^), then double-click this file again.
  pause
  exit /b 1
)
if not exist ".venv_sarvam\Scripts\python.exe" %PY% -m venv .venv_sarvam
call ".venv_sarvam\Scripts\activate.bat"
echo Installing yt-dlp, deno, ffmpeg (one-time, ~1-2 min)...
python -m pip install --upgrade pip -q
python -m pip install -U "yt-dlp[default,deno]" soundfile imageio-ffmpeg -q
if errorlevel 1 (
  echo pip install failed - check your internet connection and run again.
  pause
  exit /b 1
)
python extract_audio.py youtube_segments.csv audio --workers 3 --log extraction_progress.txt --keep-awake-hours 9
pause
