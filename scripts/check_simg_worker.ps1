param(
    [string]$Url = "http://127.0.0.1:8765/health"
)

$ErrorActionPreference = "Stop"
$response = Invoke-RestMethod -Uri $Url -Method Get -TimeoutSec 10
$response | ConvertTo-Json -Depth 8
if ($response.status -ne "ready" -or -not $response.model_loaded) {
    throw "SIMG* worker is reachable but not ready."
}
