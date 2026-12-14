param([int]$Port = 7860)
$projectPath = Split-Path -Parent $PSScriptRoot
$pythonPath = Join-Path $projectPath '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) { throw 'The project .venv is missing. See docs/deployment.md.' }
& $pythonPath -X utf8 (Join-Path $PSScriptRoot 'studio.py') --port $Port
exit $LASTEXITCODE
