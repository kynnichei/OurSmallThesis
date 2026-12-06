# Starts the demo app locally and publishes it on your fixed ngrok dev domain.
#
# One-time setup:
#   1. Sign up at https://ngrok.com and copy your authtoken from the dashboard.
#   2. Run:  ngrok config add-authtoken <your-token>
#
# Usage (from the repo root):
#   powershell -ExecutionPolicy Bypass -File app\run_public.ps1
#
# The public URL is shown in the ngrok screen (Forwarding https://....ngrok-free.app).
# It stays the same every time. Press Ctrl+C to stop ngrok; the app window closes with it.

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
$python = Join-Path $repo ".venv-app\Scripts\python.exe"
$port = 7860

if (-not (Test-Path $python)) {
    throw "App environment not found at $python. See app\README.md to create .venv-app."
}
if (-not (Get-Command ngrok -ErrorAction SilentlyContinue)) {
    throw "ngrok is not installed. Run: winget install --id Ngrok.Ngrok -e"
}

Write-Host "Starting the app on http://127.0.0.1:$port (model loading takes a moment)..."
$app = Start-Process -FilePath $python -ArgumentList "-m", "app.app" -WorkingDirectory $repo -PassThru

try {
    # Wait until the app listens on the port (up to 3 minutes).
    $deadline = (Get-Date).AddMinutes(3)
    while (-not (Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue)) {
        if ($app.HasExited) { throw "The app stopped during startup. Check its window for the error." }
        if ((Get-Date) -gt $deadline) { throw "The app did not start within 3 minutes." }
        Start-Sleep -Seconds 2
    }
    Write-Host "App is up. Opening the ngrok tunnel..."
    ngrok http $port
}
finally {
    if (-not $app.HasExited) { Stop-Process -Id $app.Id -Force }
}
