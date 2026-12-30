# PhysForge CAE — One-Click Launcher (Compute Engine Sidecar + Native Rust Desktop App)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Python = "C:\Users\tomma\.gemini\antigravity\scratch\water3d-pifno\.venv\Scripts\python.exe"
$Exe = Join-Path $Root "app\target\release\physforge.exe"

# Start Compute Engine if port 8766 is not listening
$listening = Get-NetTCPConnection -LocalPort 8766 -State Listen -ErrorAction SilentlyContinue
if (-not $listening) {
    Write-Host "[PhysForge] Démarrage du Compute Engine PyTorch ROCm (port 8766)..." -ForegroundColor Cyan
    Start-Process -FilePath $Python -ArgumentList "-u", (Join-Path $Root "engine\server.py") -WorkingDirectory $Root -WindowStyle Minimized
    Start-Sleep -Seconds 2
}

Write-Host "[PhysForge] Lancement de l'application native Rust (wgpu DX12/Vulkan)..." -ForegroundColor Green
Start-Process -FilePath $Exe -WorkingDirectory $Root
