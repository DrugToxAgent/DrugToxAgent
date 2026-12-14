param(
    [string]$Distro = "Ubuntu",
    [ValidateSet("auto", "cpu", "cuda")]
    [string]$Device = "auto",
    [string]$TaskName = "DrugToxAgent SIMG Worker"
)

$ErrorActionPreference = "Stop"
$startScript = (Resolve-Path (Join-Path $PSScriptRoot "start_simg_worker.ps1")).Path
$powerShell = (Get-Command powershell.exe).Source
$arguments = "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$startScript`" -Distro `"$Distro`" -Device $Device"
$action = New-ScheduledTaskAction -Execute $powerShell -Argument $arguments
$trigger = New-ScheduledTaskTrigger -AtLogOn
$principal = New-ScheduledTaskPrincipal -UserId ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Principal $principal -Description "Starts the persistent localhost DrugToxAgent SIMG* WSL worker at logon." -Force | Out-Null

Write-Output "Installed scheduled task '$TaskName'."
