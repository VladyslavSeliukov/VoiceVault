# Read back from the vault instead of taking the generated value: if a run stops between
# the vault and the server, the next one still gives both the same password.
ephemeral "azurerm_key_vault_secret" "postgres_password" {
  name         = azurerm_key_vault_secret.app["postgres-password"].name
  key_vault_id = azurerm_key_vault.main.id
}

resource "azurerm_postgresql_flexible_server" "main" {
  name                = "psql-${local.name}"
  resource_group_name = azurerm_resource_group.main.name
  location            = azurerm_resource_group.main.location
  version             = "16"
  sku_name            = "B_Standard_B1ms"
  storage_mb          = 32768

  administrator_login               = "voicevault"
  administrator_password_wo         = ephemeral.azurerm_key_vault_secret.postgres_password.value
  administrator_password_wo_version = var.secrets_version

  lifecycle {
    # Azure picks the zone, and a later run must not try to move the server.
    ignore_changes = [zone]
  }
}

resource "azurerm_postgresql_flexible_server_database" "main" {
  name      = "voicevault"
  server_id = azurerm_postgresql_flexible_server.main.id
}

# 0.0.0.0 stands for "any service inside Azure", also of other customers. The password
# and SSL are what protects the database; a private network would be the next step.
resource "azurerm_postgresql_flexible_server_firewall_rule" "azure_services" {
  name             = "azure-services"
  server_id        = azurerm_postgresql_flexible_server.main.id
  start_ip_address = "0.0.0.0"
  end_ip_address   = "0.0.0.0"
}
