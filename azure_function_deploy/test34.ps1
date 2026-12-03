$mlExtension = "$HOME\.azure\cliextensions\ml"

if (Test-Path $mlExtension) {
    Rename-Item $mlExtension "ml_backup"
    Write-Host "ML extension folder backed up."
} else {
    Write-Host "ML extension folder not found."
}