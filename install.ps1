# install.ps1 - sets up WordWhisperer in this folder (Windows, PowerShell)
# 1) isolated venv  2) Python libraries  3) Whisper large-v3 model (~3 GB)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Systran/faster-whisper-large-v3', local_dir='models/large-v3')"

Write-Host "Done. Double-click VOZ_GLOBAL.bat to start dictating."
