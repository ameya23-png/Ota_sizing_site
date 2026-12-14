$ErrorActionPreference="Stop"
Set-Location $PSScriptRoot
Remove-Item Env:SPICE_MOCK -ErrorAction SilentlyContinue
python -m pip install fastapi uvicorn numpy
Start-Job { Start-Sleep 4; Start-Process "http://127.0.0.1:8001" } | Out-Null
python -m uvicorn app:app --app-dir backend --host 127.0.0.1 --port 8001
