$envPath = ".\.env"
$settingsPath = ".\local.settings.json"

if (!(Test-Path $envPath)) {
    Write-Host "ERROR: .env file not found" -ForegroundColor Red
    exit
}

if (!(Test-Path $settingsPath)) {
    Write-Host "ERROR: local.settings.json not found" -ForegroundColor Red
    exit
}

$envLine = Get-Content $envPath |
    Where-Object { $_ -match '^\s*AZURE_STORAGE_CONNECTION_STRING\s*=' } |
    Select-Object -First 1

if (!$envLine) {
    Write-Host "ERROR: Storage connection string not found in .env" -ForegroundColor Red
    exit
}

$fastApiConnection = ($envLine -split '=', 2)[1].Trim().Trim('"').Trim("'")

$settings = Get-Content $settingsPath -Raw | ConvertFrom-Json
$functionConnection = $settings.Values.AzureWebJobsStorage

if (!$functionConnection) {
    Write-Host "ERROR: AzureWebJobsStorage not found in local.settings.json" -ForegroundColor Red
    exit
}

$fastApiAccount = (($fastApiConnection -split ';' |
    Where-Object { $_ -match '^AccountName=' }) -split '=', 2)[1]

$functionAccount = (($functionConnection -split ';' |
    Where-Object { $_ -match '^AccountName=' }) -split '=', 2)[1]

Write-Host "FastAPI Storage Account: $fastApiAccount"
Write-Host "Function Storage Account: $functionAccount"

if ($fastApiAccount -and $functionAccount -and $fastApiAccount -eq $functionAccount) {
    Write-Host "SUCCESS: Both use the same Storage account." -ForegroundColor Green
}
else {
    Write-Host "WARNING: Storage accounts are missing or do not match." -ForegroundColor Red
}