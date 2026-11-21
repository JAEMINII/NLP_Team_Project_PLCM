$ErrorActionPreference = 'Stop'
$fullRoot = $PSScriptRoot
$env:PYTHONHASHSEED = '20261119'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:MPLBACKEND = 'Agg'
$fullPython = Join-Path $fullRoot '.venv\Scripts\python.exe'
if ($env:PLCM_PYTHON) { $fullPython = $env:PLCM_PYTHON }
if (-not (Test-Path -LiteralPath $fullPython)) {
    $existingPython = Join-Path (Split-Path $fullRoot -Parent) 'plcm_v8_pilot_1pct\.venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $existingPython) { $fullPython = $existingPython }
    else {
        & python (Join-Path $fullRoot 'src\prepare_environment.py')
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}
& $fullPython (Join-Path $fullRoot 'src\preflight.py')
if ($LASTEXITCODE -ne 0) {
    & $fullPython (Join-Path $fullRoot 'src\prepare_environment.py')
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    $fullPython = Join-Path $fullRoot '.venv\Scripts\python.exe'
    & $fullPython (Join-Path $fullRoot 'src\preflight.py')
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
& $fullPython (Join-Path $fullRoot 'src\execute_notebook.py')
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $fullPython (Join-Path $fullRoot 'src\verify_outputs.py')
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $fullPython (Join-Path $fullRoot 'src\package_results.py')
exit $LASTEXITCODE
