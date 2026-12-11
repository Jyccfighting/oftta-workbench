param(
    [ValidateRange(1,65535)][int]$Port = 8765,
    [string]$Python
)
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
if (-not $Python) {
    $localPython = Join-Path $here '.venv/Scripts/python.exe'
    $Python = if (Test-Path -LiteralPath $localPython) { $localPython }
              else { 'python' }
}
& $Python -B -m uvicorn workbench.main:app --app-dir (Join-Path $here 'backend') --host 127.0.0.1 --port $Port
exit $LASTEXITCODE
