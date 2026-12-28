$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$ollamaExe = (Get-Command ollama -ErrorAction SilentlyContinue).Source
if (-not $ollamaExe) {
    $candidate = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe"
    if (Test-Path $candidate) { $ollamaExe = $candidate }
}

$running = $false
try {
    Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 2 | Out-Null
    $running = $true
} catch {}

if (-not $running) {
    if (-not $ollamaExe) {
        Write-Error "Ollama is not installed or not found."
        exit 1
    }
    Write-Host "Starting local Ollama runtime..."
    Start-Process -FilePath $ollamaExe -ArgumentList "serve" -WindowStyle Hidden
    Start-Sleep -Seconds 3
}

$pyExe = "C:\Users\shail\AppData\Local\Python\bin\python.exe"
if (-not (Test-Path $pyExe)) { $pyExe = "py" }

Write-Host "Opening SparkLocal Offline AI at http://127.0.0.1:8000 ..."
Start-Process "http://127.0.0.1:8000"
& $pyExe -m uvicorn app:app --host 127.0.0.1 --port 8000
