@echo off
setlocal
cd /d "%~dp0"

set "OLLAMA_EXE=ollama"
where ollama >nul 2>nul
if errorlevel 1 (
  if exist "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" (
    set "OLLAMA_EXE=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
  )
)

echo Checking local Ollama server...
powershell -NoProfile -Command "try { Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/tags' -TimeoutSec 2 | Out-Null; exit 0 } catch { exit 1 }"
if errorlevel 1 (
  echo Starting Ollama server in background...
  start "" /B "%OLLAMA_EXE%" serve
  timeout /t 3 /nobreak >nul
)

set "PY_EXE=C:\Users\shail\AppData\Local\Python\bin\python.exe"
if not exist "%PY_EXE%" set "PY_EXE=py"

echo Starting SparkLocal Offline AI at http://127.0.0.1:8000 ...
start "" "http://127.0.0.1:8000"
"%PY_EXE%" -m uvicorn app:app --host 127.0.0.1 --port 8000
