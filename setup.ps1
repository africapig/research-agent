# One-time setup for the Research Agent (Windows).
# Run by double-clicking setup.bat. Creates a Python virtual environment
# OUTSIDE OneDrive, installs requirements and runs the tests.
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
$Venv = Join-Path $env:USERPROFILE ".venvs\research-agent"
$VenvPy = Join-Path $Venv "Scripts\python.exe"

Write-Host "=== Research Agent setup ===" -ForegroundColor Cyan
Write-Host "Project folder : $PSScriptRoot"
Write-Host "Python env     : $Venv  (outside OneDrive on purpose)"
Write-Host ""

# 1. Find Python 3.10 or newer
function Get-PyVersion($exe, $pyArgs) {
    try {
        $v = & $exe @pyArgs -c "import sys; print('%d.%d' % sys.version_info[:2]); sys.exit(0 if sys.version_info >= (3, 10) else 1)" 2>$null
        if ($LASTEXITCODE -eq 0 -and $v) { return "$v".Trim() }
    } catch {}
    return $null
}
$candidates = @(
    @{ exe = "py"; args = @("-3") },
    @{ exe = "python"; args = @() },
    @{ exe = (Join-Path $env:USERPROFILE "anaconda3\python.exe"); args = @() }
)
$py = $null
foreach ($c in $candidates) {
    $ver = Get-PyVersion $c.exe $c.args
    if ($ver) { $py = $c; Write-Host "[1/4] Found Python $ver ($($c.exe) $($c.args -join ' '))" -ForegroundColor Green; break }
}
if (-not $py) {
    Write-Host "No Python 3.10+ found. Install Python 3.12 from https://www.python.org/downloads/ (tick 'Add python.exe to PATH'), then run setup.bat again." -ForegroundColor Red
    exit 1
}

# 2. Create the virtual environment
if (-not (Test-Path $VenvPy)) {
    Write-Host "[2/4] Creating virtual environment..." -ForegroundColor Cyan
    & $py.exe @($py.args) -m venv $Venv
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $VenvPy)) { Write-Host "Could not create the virtual environment." -ForegroundColor Red; exit 1 }
} else {
    Write-Host "[2/4] Virtual environment already exists" -ForegroundColor Green
}

# 3. Install packages
Write-Host "[3/4] Installing packages (takes a few minutes the first time)..." -ForegroundColor Cyan
& $VenvPy -m pip install --upgrade pip --quiet
& $VenvPy -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { Write-Host "Package installation failed. Scroll up for the error." -ForegroundColor Red; exit 1 }

if (-not (Test-Path ".env")) { Copy-Item ".env.example" ".env"; Write-Host "Created .env from .env.example" }

# 4. Run the tests (no API key or internet needed)
Write-Host "[4/4] Running tests..." -ForegroundColor Cyan
& $VenvPy -m pytest -q
if ($LASTEXITCODE -ne 0) { Write-Host "Some tests failed. Copy the output above into the chat." -ForegroundColor Red; exit 1 }

Write-Host ""
Write-Host "Setup complete!" -ForegroundColor Green
Write-Host "Next: open .env in Notepad, paste your API key, save. Then double-click run.bat (or run-offline.bat to try without a key)."
exit 0
