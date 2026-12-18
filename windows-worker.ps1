param(
    [Parameter(Mandatory=$true)][string]$Url,
    [Parameter(Mandatory=$true)][string]$Credentials,
    [string]$DataHome = "$env:LOCALAPPDATA\UGIN-Worker",
    [string]$CertificateAuthority = "",
    [ValidateSet("cpu", "cuda")][string]$Device = "cpu",
    [ValidateRange(1,1000)][int]$MaxJobs = 1,
    [ValidateRange(1,100000)][int]$MaxSteps = 10000,
    [ValidateRange(10,86400)][int]$MaxSeconds = 3600,
    [switch]$Setup
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$python = Join-Path $PSScriptRoot ".venv-worker\Scripts\python.exe"
if ($Setup) {
    if (-not (Test-Path $python)) {
        & py -3 -m venv .venv-worker
        if ($LASTEXITCODE -ne 0) { throw "Python environment creation failed" }
    }
    & $python -m pip install ".[training]"
    if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed" }
}
if (-not (Test-Path $python)) { throw "Run once with -Setup and installed Python 3.10+" }
$marker = Join-Path $DataHome ".ugin-worker-home"
if ((Test-Path $DataHome) -and -not (Test-Path $marker)) {
    if (@(Get-ChildItem -LiteralPath $DataHome -Force).Count -gt 0) {
        throw "Choose a new dedicated worker folder; refusing to change rights on an existing unrelated folder"
    }
}
New-Item -ItemType Directory -Force -Path $DataHome | Out-Null
Set-Content -LiteralPath $marker -Value "UGIN worker data"
$identity = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
& icacls $DataHome /inheritance:r /grant:r "${identity}:(OI)(CI)F" | Out-Null
if ($LASTEXITCODE -ne 0) { throw "Cannot protect worker data folder" }
$privateCredentials = Join-Path $DataHome "credentials.json"
if ((Resolve-Path $Credentials).Path -ne [System.IO.Path]::GetFullPath($privateCredentials)) {
    Copy-Item -LiteralPath $Credentials -Destination $privateCredentials -Force
}
for ($job = 0; $job -lt $MaxJobs; $job++) {
    $workerArgs = @("-m", "ugin.modelnet", "--home", $DataHome, "worker", "--url", $Url,
        "--credentials", $privateCredentials, "--device", $Device,
        "--max-steps", "$MaxSteps", "--max-seconds", "$MaxSeconds")
    if ($CertificateAuthority) { $workerArgs += @("--ca", $CertificateAuthority) }
    & $python @workerArgs
    if ($LASTEXITCODE -ne 0) { throw "Worker stopped after failure" }
}
