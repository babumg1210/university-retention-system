$account = "stuniretention2027bala01"
$rg = "rg-university-retention-prod"

# Retrieve current Azure keys
$keys = az storage account keys list `
    --account-name $account `
    --resource-group $rg `
    --output json | ConvertFrom-Json

$key1 = ($keys | Where-Object keyName -eq "key1").value
$key2 = ($keys | Where-Object keyName -eq "key2").value

# Read FastAPI connection
$envLine = Get-Content ".\.env" |
    Where-Object { $_ -match '^\s*AZURE_STORAGE_CONNECTION_STRING\s*=' } |
    Select-Object -First 1

$fastApiConnection = ($envLine -split '=', 2)[1].Trim().Trim('"').Trim("'")

# Read local Function connection
$settings = Get-Content ".\local.settings.json" -Raw | ConvertFrom-Json
$localFunctionConnection = $settings.Values.AzureWebJobsStorage

# Read deployed Function connection
$deployedConnection = az functionapp config appsettings list `
    --name func-university-retention-2028 `
    --resource-group $rg `
    --query "[?name=='AzureWebJobsStorage'].value | [0]" `
    --output tsv

function Get-KeyVersion($connection) {
    $key = (($connection -split ';' |
        Where-Object { $_ -match '^AccountKey=' }) -split '=', 2)[1]

    if ($key -eq $key2) { return "Key2" }
    if ($key -eq $key1) { return "Key1" }
    return "Unknown"
}

Write-Host "FastAPI .env: $(Get-KeyVersion $fastApiConnection)"
Write-Host "Local Function: $(Get-KeyVersion $localFunctionConnection)"
Write-Host "Deployed Function: $(Get-KeyVersion $deployedConnection)"