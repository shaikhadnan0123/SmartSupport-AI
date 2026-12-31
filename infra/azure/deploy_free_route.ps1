# Azure Free-First Deployment Reference (Run only in Deployment Week after confirming $200 credit eligibility)
param(
    [string]$ResourceGroup = "rg-smartsupport-ai",
    [string]$Location = "eastus",
    [string]$ContainerImage = "ghcr.io/your-org/smartsupport-ai:latest"
)

az group create --name $ResourceGroup --location $Location

az deployment group create `
    --resource-group $ResourceGroup `
    --template-file infra/azure/main.bicep `
    --parameters location=$Location containerImage=$ContainerImage

# Query MLflow tracking URI from Azure ML workspace for local-trained remote tracking:
$AmlName = az ml workspace list --resource-group $ResourceGroup --query "[0].name" -o tsv
az ml workspace show --name $AmlName --resource-group $ResourceGroup --query mlflow_tracking_uri -o tsv
