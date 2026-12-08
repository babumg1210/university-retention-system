$account = "stuniretention2027bala01"
$resourceGroup = "rg-university-retention-prod"
$functionApp = "func-university-retention-2028"

# Retrieve Key2
$keys = az storage account keys list `
    --account-name $account `
    --resource-group $resourceGroup `
    --output json | ConvertFrom-Json

$key2 = ($keys | Where-Object {
    $_.keyName -eq "key2"
}).value

if (!$key2) {
    Write-Host "ERROR: Could not retrieve Key2" -ForegroundColor Red
    exit
}

# Read FastAPI .env
$envPath = ".\.env"
$envLines = Get-Content $envPath

$index = -1
for ($i = 0; $i -lt $envLines.Count; $i++) {
    if ($envLines[$i] -match '^\s*AZURE_STORAGE_CONNECTION_STRING\s*=') {
        $index = $i
        break
    }
}

if ($index -lt 0) {
    Write-Host "ERROR: Storage setting not found in .env" -ForegroundColor Red
    exit
}

$oldConnection = ($envLines[$index] -split '=', 2)[1].Trim().Trim('"').Trim("'")
$newConnection = $oldConnection -replace 'AccountKey=[^;]*', "AccountKey=$key2"

if ($newConnection -eq $oldConnection) {
    Write-Host "ERROR: Could not update FastAPI connection string" -ForegroundColor Red
    exit
}

# Update .env
$envLines[$index] = "AZURE_STORAGE_CONNECTION_STRING=$newConnection"
Set-Content -Path $envPath -Value $envLines -Encoding utf8

# Update local.settings.json
$settingsPath = ".\local.settings.json"
$settings = Get-Content $settingsPath -Raw | ConvertFrom-Json
$settings.Values.AzureWebJobsStorage = $newConnection

$settings | ConvertTo-Json -Depth 20 |
    Set-Content -Path $settingsPath -Encoding utf8

# Update deployed Function App
az functionapp config appsettings set `
    --name $functionApp `
    --resource-group $resourceGroup `
    --settings "AzureWebJobsStorage=$newConnection" `
    --output none

if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: Azure Function setting update failed" -ForegroundColor Red
    exit
}

Write-Host "Updated FastAPI .env to Key2"
Write-Host "Updated local Function settings to Key2"
Write-Host "Updated deployed Function App to Key2"