$account = "stuniretention2027bala01"
$resourceGroup = "rg-university-retention-prod"

# Read the FastAPI connection string locally
$envLine = Get-Content ".\.env" |
    Where-Object { $_ -match '^\s*AZURE_STORAGE_CONNECTION_STRING\s*=' } |
    Select-Object -First 1

$localConnection = ($envLine -split '=', 2)[1].Trim().Trim('"').Trim("'")

$localKey = (($localConnection -split ';' |
    Where-Object { $_ -match '^AccountKey=' }) -split '=', 2)[1]

# Read deployed Function App connection string
$deployedConnection = az functionapp config appsettings list `
    --name func-university-retention-2028 `
    --resource-group $resourceGroup `
    --query "[?name=='AzureWebJobsStorage'].value | [0]" `
    --output tsv

$deployedKey = (($deployedConnection -split ';' |
    Where-Object { $_ -match '^AccountKey=' }) -split '=', 2)[1]

# Retrieve account keys without displaying them
$keys = az storage account keys list `
    --account-name $account `
    --resource-group $resourceGroup `
    --output json | ConvertFrom-Json

$key1 = $keys | Where-Object { $_.keyName -eq "key1" } |
    Select-Object -ExpandProperty value

$key2 = $keys | Where-Object { $_.keyName -eq "key2" } |
    Select-Object -ExpandProperty value

if ($localKey -eq $key1) {
    Write-Host "FastAPI uses Key1"
}
elseif ($localKey -eq $key2) {
    Write-Host "FastAPI uses Key2"
}
else {
    Write-Host "FastAPI key does not match Key1 or Key2" -ForegroundColor Red
}

if ($deployedKey -eq $key1) {
    Write-Host "Azure Function uses Key1"
}
elseif ($deployedKey -eq $key2) {
    Write-Host "Azure Function uses Key2"
}
else {
    Write-Host "Azure Function key does not match Key1 or Key2" -ForegroundColor Red
}