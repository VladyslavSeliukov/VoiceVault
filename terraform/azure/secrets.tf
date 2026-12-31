resource "azurerm_key_vault" "main" {
  # At most 24 characters.
  name                       = "kv-${local.name}"
  resource_group_name        = azurerm_resource_group.main.name
  location                   = azurerm_resource_group.main.location
  tenant_id                  = data.azurerm_client_config.current.tenant_id
  sku_name                   = "standard"
  rbac_authorization_enabled = true
  soft_delete_retention_days = 7
}

# Ephemeral values and write-only arguments (*_wo) are never written to the state or to
# a plan. Key Vault is the only place that knows the passwords. A new pair is made on
# every run and thrown away, unless secrets_version has changed.
ephemeral "random_password" "generated" {
  for_each = toset(["postgres-password", "api-key"])

  length  = 40
  special = false
}

resource "azurerm_key_vault_secret" "app" {
  for_each = toset(["postgres-password", "api-key"])

  name             = each.key
  key_vault_id     = azurerm_key_vault.main.id
  value_wo         = ephemeral.random_password.generated[each.key].result
  value_wo_version = var.secrets_version

  depends_on = [azurerm_role_assignment.me_writes_secrets]
}
