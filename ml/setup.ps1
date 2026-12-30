# Installs uv, Python and all packages inside this folder; nothing goes elsewhere on the computer.
$ErrorActionPreference = 'Stop'
$tools = Join-Path $PSScriptRoot '.tools'
$uv = Join-Path $tools 'uv\uv.exe'
if (-not (Test-Path $uv)) {
    New-Item -ItemType Directory -Force (Join-Path $tools 'uv') | Out-Null
    $zip = Join-Path $tools 'uv.zip'
    $ProgressPreference = 'SilentlyContinue'
    Invoke-WebRequest -UseBasicParsing 'https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-pc-windows-msvc.zip' -OutFile $zip
    Expand-Archive $zip (Join-Path $tools 'uv') -Force
    Remove-Item $zip
}
$env:UV_PYTHON_INSTALL_DIR = Join-Path $tools 'python'
$env:UV_CACHE_DIR = Join-Path $tools 'cache'
$env:UV_PYTHON_INSTALL_REGISTRY = '0'
$env:UV_PYTHON_INSTALL_BIN = '0'
& $uv sync --project $PSScriptRoot
exit $LASTEXITCODE
