param(
    [string]$Distro = "Ubuntu",
    [ValidateSet("auto", "cpu", "cuda")]
    [string]$Device = "auto",
    [switch]$Foreground
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
# Manual Windows-to-WSL path translation to avoid wslpath encoding issues with CJK characters
$driveLetter = $RepoRoot.Substring(0, 1).ToLower()
$unixPath = $RepoRoot.Substring(2).Replace('\', '/')
$WslRepoRoot = "/mnt/$driveLetter$unixPath"

$arguments = @(
    "-d", $Distro, "--", "env", "SIMG_DEVICE=$Device",
    "bash", "$WslRepoRoot/scripts/start_simg_worker.sh"
)
if ($Foreground) {
    & wsl.exe @arguments
    exit $LASTEXITCODE
}

$process = Start-Process -FilePath "wsl.exe" -ArgumentList $arguments -WindowStyle Hidden -PassThru
Write-Output "Started SIMG* worker process $($process.Id)."
$healthUrl = "http://127.0.0.1:8765/health"
$deadline = [DateTime]::UtcNow.AddSeconds(120)
do {
    try {
        $health = Invoke-RestMethod -Uri $healthUrl -Method Get -TimeoutSec 5
        if ($health.status -eq "ready" -and $health.model_loaded) {
            Write-Output "SIMG* worker ready on $($health.device)."
            Write-Output "Health: $healthUrl"
            exit 0
        }
    }
    catch {
        if ($process.HasExited) {
            throw "SIMG* worker exited before becoming ready (exit code $($process.ExitCode))."
        }
    }
    Start-Sleep -Seconds 2
} while ([DateTime]::UtcNow -lt $deadline)

throw "SIMG* worker did not become ready within 120 seconds."
