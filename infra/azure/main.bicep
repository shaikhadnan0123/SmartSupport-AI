@description('Azure region for SmartSupport AI free-first resources')
param location string = resourceGroup().location

@description('Short unique prefix for resource names')
param prefix string = 'smartsupport'

@description('Public container image in GitHub Container Registry')
param containerImage string = 'ghcr.io/your-org/smartsupport-ai:latest'

resource storage 'Microsoft.Storage/storageAccounts@2023-05-01' = {
  name: '${prefix}st${uniqueString(resourceGroup().id)}'
  location: location
  sku: {
    name: 'Standard_LRS'
  }
  kind: 'StorageV2'
}

resource kv 'Microsoft.KeyVault/vaults@2023-07-01' = {
  name: '${prefix}-kv-${uniqueString(resourceGroup().id)}'
  location: location
  properties: {
    tenantId: subscription().tenantId
    sku: {
      family: 'A'
      name: 'standard'
    }
    enableRbacAuthorization: true
  }
}

resource logAnalytics 'Microsoft.OperationalInsights/workspaces@2023-09-01' = {
  name: '${prefix}-logs-${uniqueString(resourceGroup().id)}'
  location: location
  properties: {
    sku: {
      name: 'PerGB2018'
    }
    retentionInDays: 30
  }
}

resource appInsights 'Microsoft.Insights/components@2020-02-02' = {
  name: '${prefix}-ai-${uniqueString(resourceGroup().id)}'
  location: location
  kind: 'web'
  properties: {
    Application_Type: 'web'
    WorkspaceResourceId: logAnalytics.id
  }
}

resource amlWorkspace 'Microsoft.MachineLearningServices/workspaces@2024-04-01' = {
  name: '${prefix}-aml-${uniqueString(resourceGroup().id)}'
  location: location
  identity: {
    type: 'SystemAssigned'
  }
  properties: {
    friendlyName: 'SmartSupport AI Workspace'
    storageAccount: storage.id
    keyVault: kv.id
    applicationInsights: appInsights.id
  }
}

resource languageService 'Microsoft.CognitiveServices/accounts@2024-10-01' = {
  name: '${prefix}-lang-${uniqueString(resourceGroup().id)}'
  location: location
  kind: 'TextAnalytics'
  sku: {
    name: 'F0' // Free tier: 5,000 text records/month
  }
  properties: {
    customSubDomainName: '${prefix}-lang-${uniqueString(resourceGroup().id)}'
    publicNetworkAccess: 'Enabled'
  }
}

resource containerEnv 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: '${prefix}-cae-${uniqueString(resourceGroup().id)}'
  location: location
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: logAnalytics.properties.customerId
        sharedKey: logAnalytics.listKeys().primarySharedKey
      }
    }
  }
}

resource containerApp 'Microsoft.App/containerApps@2024-03-01' = {
  name: '${prefix}-api'
  location: location
  properties: {
    managedEnvironmentId: containerEnv.id
    configuration: {
      ingress: {
        external: true
        targetPort: 8000
        transport: 'http'
      }
      secrets: [
        {
          name: 'azure-language-key'
          value: languageService.listKeys().key1
        }
      ]
    }
    template: {
      scale: {
        minReplicas: 0 // Scale to zero when idle to stay inside monthly free grant
        maxReplicas: 2
      }
      containers: [
        {
          name: 'smartsupport-api'
          image: containerImage
          resources: {
            cpu: json('0.5')
            memory: '1Gi'
          }
          env: [
            {
              name: 'USE_AZURE_LANGUAGE'
              value: 'true'
            }
            {
              name: 'AZURE_LANGUAGE_ENDPOINT'
              value: languageService.properties.endpoint
            }
            {
              name: 'AZURE_LANGUAGE_KEY'
              secretRef: 'azure-language-key'
            }
            {
              name: 'ENABLE_AZURE_OPENAI'
              value: 'false'
            }
          ]
        }
      ]
    }
  }
}

output containerAppUrl string = 'https://${containerApp.properties.configuration.ingress.fqdn}'
output amlWorkspaceName string = amlWorkspace.name
output languageEndpoint string = languageService.properties.endpoint
