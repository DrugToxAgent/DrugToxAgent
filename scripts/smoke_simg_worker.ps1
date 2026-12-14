param(
    [string]$Url = "http://127.0.0.1:8765"
)

$ErrorActionPreference = "Stop"
$cases = @(
    @{ name = "acetaminophen"; smiles = "CC(=O)NC1=CC=C(C=C1)O"; expected = "ready" },
    @{ name = "aspirin"; smiles = "CC(=O)Oc1ccccc1C(=O)O"; expected = "ready" },
    @{ name = "lidocaine"; smiles = "CCN(CC)CC(=O)NC1=C(C)C=CC=C1C"; expected = "ready" },
    @{ name = "fostamatinib"; smiles = "COc1c(F)c(Nc2ncc(F)c(Nc3ccc4c(n3)N(COP(=O)(O)O)C(=O)C(C)(C)O4)n2)c(F)c(OC)c1OC"; expected = "ready" },
    @{ name = "sodium acetate"; smiles = "CC(=O)[O-].[Na+]"; expected = "unsupported" }
)

$summary = foreach ($case in $cases) {
    $body = @{ smiles = $case.smiles } | ConvertTo-Json -Compress
    $response = Invoke-RestMethod -Uri "$($Url.TrimEnd('/'))/v1/analyze" -Method Post -ContentType "application/json" -Body $body -TimeoutSec 180

    if ($response.status -ne $case.expected) {
        throw "$($case.name): expected status '$($case.expected)', received '$($response.status)'."
    }
    if ($response.status -eq "ready") {
        if ($null -eq $response.figures -or @($response.figures).Count -eq 0) {
            throw "$($case.name): ready response is missing the three canonical reference figures."
        }
        $figureIds = @($response.figures | ForEach-Object { $_.figure_id })
        $expectedFigureIds = @("interaction_matrix", "atomic_charge_graph", "element_simg_graph")
        if ($figureIds.Count -ne 3 -or ($figureIds -join ",") -ne ($expectedFigureIds -join ",")) {
            throw "$($case.name): ready response is missing the three canonical reference figures."
        }
        foreach ($figure in @($response.figures)) {
            if ($figure.mime_type -ne "image/png" -or $figure.byte_length -le 0 -or [string]::IsNullOrWhiteSpace($figure.sha256)) {
                throw "$($case.name): reference figure $($figure.figure_id) is not an auditable PNG asset."
            }
        }
    }

    [PSCustomObject]@{
        molecule = $case.name
        status = $response.status
        device = $response.runtime.device
        figures = @($response.figures).Count
        total_ms = $response.timing.total_ms
    }
}

$summary | ConvertTo-Json -Depth 5
