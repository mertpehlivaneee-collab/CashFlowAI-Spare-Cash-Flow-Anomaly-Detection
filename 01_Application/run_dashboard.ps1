param(
    [string]$Python = "python",
    [int]$Port = 8502
)

$root = Split-Path -Parent $PSScriptRoot
$app = Join-Path $PSScriptRoot "app.py"
$env:CASHFLOWAI_SPARE_ROOT = $root

& $Python -m streamlit run $app --server.headless true --server.port $Port
