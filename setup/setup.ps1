#Requires -Version 5.1
$ErrorActionPreference = "Stop"

# Move to project root (parent of setups\) regardless of where the script was called from
Set-Location (Split-Path -Parent $PSScriptRoot)

# Resolve Python executable (prefer active venv, then local .venv, then python / py)
if ($env:VIRTUAL_ENV -and (Test-Path (Join-Path $env:VIRTUAL_ENV "Scripts\python.exe"))) {
    $PythonExe = Join-Path $env:VIRTUAL_ENV "Scripts\python.exe"
    $PythonArgsPrefix = @()
} elseif (Test-Path ".\.venv\Scripts\python.exe") {
    $PythonExe = ".\.venv\Scripts\python.exe"
    $PythonArgsPrefix = @()
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $PythonExe = "python"
    $PythonArgsPrefix = @()
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
    $PythonExe = "py"
    $PythonArgsPrefix = @("-3")
} else {
    throw "Python was not found in PATH. Install Python and add it to PATH first."
}

# Install Requirements
& $PythonExe @PythonArgsPrefix -m pip install -r requirements.txt

# Install Ollama (if missing) and pull model
if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    if (Get-Command winget -ErrorAction SilentlyContinue) {
        Write-Host "Ollama not found. Installing via winget..."
        winget install --id Ollama.Ollama -e --accept-source-agreements --accept-package-agreements
        $env:PATH = "$env:LOCALAPPDATA\Programs\Ollama;$env:PATH"
    } else {
        throw "Ollama is not installed and winget was not found. Install Ollama from https://ollama.com/download and re-run."
    }
}

ollama pull qwen3:4b-instruct

# Install Argos Translate model (zh -> en)
$pyCode = @"
import argostranslate.package

argostranslate.package.update_package_index()
available = argostranslate.package.get_available_packages()
pkg = next(p for p in available if p.from_code == "zh" and p.to_code == "en")
argostranslate.package.install_from_path(pkg.download())
"@

$pyCode | & $PythonExe @PythonArgsPrefix -

# Download Piper voice model
$voiceDir = ".\models\voices"
New-Item -ItemType Directory -Force -Path $voiceDir | Out-Null

$files = @(
    "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx",
    "https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json"
)

foreach ($url in $files) {
    $outFile = Join-Path $voiceDir (Split-Path $url -Leaf)
    if (-not (Test-Path $outFile)) {
        Invoke-WebRequest -Uri $url -OutFile $outFile
    }
}

# Making Input and Ouput Directories
New-Item -ItemType Directory -Force -Path ".\inputs", ".\specs_md" | Out-Null

# This script is actually untested as I haven't used with this Windows Rip