# Cost-Trap Teardown Script — Always delete paid test compute & endpoints immediately after verification
param(
    [string]$ResourceGroup = "rg-smartsupport-ai",
    [string]$WorkspaceName = ""
)

if ($WorkspaceName -ne "") {
    Write-Host "Deleting any Azure ML managed online endpoints and compute clusters..."
    az ml online-endpoint list --resource-group $ResourceGroup --workspace-name $WorkspaceName --query "[].name" -o tsv | ForEach-Object {
        az ml online-endpoint delete --name $_ --resource-group $ResourceGroup --workspace-name $WorkspaceName --yes
    }
    az ml compute list --resource-group $ResourceGroup --workspace-name $WorkspaceName --query "[].name" -o tsv | ForEach-Object {
        az ml compute delete --name $_ --resource-group $ResourceGroup --workspace-name $WorkspaceName --yes
    }
}

Write-Host "Verify Container App remains min-replicas=0 (Consumption scale-to-zero):"
az containerapp list --resource-group $ResourceGroup --query "[].{name:name, minReplicas:properties.template.scale.minReplicas}" -o table
