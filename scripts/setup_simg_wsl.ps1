param(
    [string]$Distro = "Ubuntu"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
# Manual Windows-to-WSL path translation to avoid wslpath encoding issues with CJK characters
$driveLetter = $RepoRoot.Substring(0, 1).ToLower()
$unixPath = $RepoRoot.Substring(2).Replace('\', '/')
$WslRepoRoot = "/mnt/$driveLetter$unixPath"

# Forward an optional local checkpoint cache into WSL. The path is translated
# manually (same approach as $WslRepoRoot) instead of relying on WSLENV /p,
# which has the same CJK encoding problems as wslpath.
if ($env:SIMG_REFERENCE_DIR) {
    $refDrive = $env:SIMG_REFERENCE_DIR.Substring(0, 1).ToLower()
    $refUnix = $env:SIMG_REFERENCE_DIR.Substring(2).Replace('\', '/')
    $env:SIMG_REFERENCE_DIR = "/mnt/$refDrive$refUnix"
    $env:WSLENV = if ($env:WSLENV) { "$($env:WSLENV):SIMG_REFERENCE_DIR" } else { "SIMG_REFERENCE_DIR" }
}

& wsl.exe -d $Distro -- bash "$WslRepoRoot/scripts/setup_simg_worker.sh"
if ($LASTEXITCODE -ne 0) {
    throw "SIMG* WSL setup failed with exit code $LASTEXITCODE."
}
