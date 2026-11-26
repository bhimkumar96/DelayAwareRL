$ErrorActionPreference = 'Stop'
$buildDirectory = Join-Path ([IO.Path]::GetTempPath()) ('DelayAwareRL-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $buildDirectory | Out-Null
Push-Location $PSScriptRoot
try {
    foreach ($pass in 1..2) {
        & pdflatex "-output-directory=$buildDirectory" -disable-installer -interaction=nonstopmode -halt-on-error -file-line-error Manuscript.tex
        if ($LASTEXITCODE -ne 0) { throw "LaTeX compilation failed. Build files are in $buildDirectory." }
    }
    Copy-Item -LiteralPath (Join-Path $buildDirectory 'Manuscript.pdf') -Destination 'Manuscript.pdf'
    # Remove only the generated files and the empty directory created above.
    foreach ($name in 'Manuscript.aux', 'Manuscript.log', 'Manuscript.out', 'Manuscript.pdf') {
        $file = Join-Path $buildDirectory $name
        if (Test-Path -LiteralPath $file -PathType Leaf) { Remove-Item -LiteralPath $file }
    }
    if (-not (Get-ChildItem -LiteralPath $buildDirectory -Force | Select-Object -First 1)) {
        Remove-Item -LiteralPath $buildDirectory
    }
    Write-Output 'Updated Manuscript.pdf.'
} finally {
    Pop-Location
}
