data "azurerm_client_config" "current" {}

# Names of a registry, a vault, a database server and a storage account are unique in
# the whole of Azure, not only in this subscription.
resource "random_string" "suffix" {
  length  = 6
  upper   = false
  special = false
}

locals {
  name = "voicevault-${random_string.suffix.result}"
  # Registries and storage accounts allow no dashes.
  compact_name = "voicevault${random_string.suffix.result}"
}

resource "azurerm_resource_group" "main" {
  name     = "rg-voicevault-dev"
  location = var.location
}

resource "azurerm_log_analytics_workspace" "main" {
  name                = "log-${local.name}"
  resource_group_name = azurerm_resource_group.main.name
  location            = azurerm_resource_group.main.location
  sku                 = "PerGB2018"
  retention_in_days   = 30
  # Logs are paid by size, and a crash loop writes a lot of them.
  daily_quota_gb = 0.5
}

resource "azurerm_container_app_environment" "main" {
  name                       = "cae-${local.name}"
  resource_group_name        = azurerm_resource_group.main.name
  location                   = azurerm_resource_group.main.location
  logs_destination           = "log-analytics"
  log_analytics_workspace_id = azurerm_log_analytics_workspace.main.id
}

resource "azurerm_container_registry" "main" {
  name                = "acr${local.compact_name}"
  resource_group_name = azurerm_resource_group.main.name
  location            = azurerm_resource_group.main.location
  sku                 = "Basic"
  admin_enabled       = false
}
