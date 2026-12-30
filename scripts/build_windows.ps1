param(
    [switch]$Clean,
    [switch]$SmokeTest,
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot
$BuildPath = Join-Path $RepoRoot "build\terraexplorer"
$ExecutablePath = Join-Path $RepoRoot "dist\TerraExplorer.exe"

if ($Clean) {
    $ResolvedRoot = [System.IO.Path]::GetFullPath($RepoRoot)
    $ResolvedBuild = [System.IO.Path]::GetFullPath($BuildPath)
    if (-not $ResolvedBuild.StartsWith($ResolvedRoot + [System.IO.Path]::DirectorySeparatorChar)) {
        throw "Refusing to clean a build path outside the repository"
    }
    Remove-Item -LiteralPath $BuildPath -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $ExecutablePath -Force -ErrorAction SilentlyContinue
}

& $Python -m pip install -e ".[build]"
if ($LASTEXITCODE -ne 0) {
    throw "Dependency installation failed with exit code $LASTEXITCODE"
}
& $Python -m PyInstaller --noconfirm --clean "packaging\terraexplorer.spec"
if ($LASTEXITCODE -ne 0) {
    throw "PyInstaller failed with exit code $LASTEXITCODE"
}
if (-not (Test-Path -LiteralPath $ExecutablePath -PathType Leaf)) {
    throw "PyInstaller completed without creating dist\TerraExplorer.exe"
}
Write-Host "Built dist\TerraExplorer.exe" -ForegroundColor Green

if ($SmokeTest) {
    $SmokeDir = Join-Path ([System.IO.Path]::GetTempPath()) ("terraexplorer-exe-smoke-" + [System.Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $SmokeDir -Force | Out-Null
    try {
        $proc = Start-Process -FilePath $ExecutablePath -ArgumentList "--smoke-test", $SmokeDir -Wait -PassThru
        if ($proc.ExitCode -ne 0) {
            throw "Packaged EXE smoke test exited with code $($proc.ExitCode)"
        }
        foreach ($name in @("smoke.png", "smoke.npz", "smoke.json")) {
            $item = Join-Path $SmokeDir $name
            if (-not (Test-Path -LiteralPath $item -PathType Leaf) -or (Get-Item $item).Length -le 0) {
                throw "Packaged EXE smoke test missing expected output: $name"
            }
        }
        Write-Host "Packaged EXE smoke test passed (launch / generate / export / close)" -ForegroundColor Green
    }
    finally {
        Remove-Item -LiteralPath $SmokeDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}
