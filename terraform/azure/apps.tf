module "notes" {
  source = "./notes"

  account_name        = "st${local.compact_name}"
  resource_group_name = azurerm_resource_group.main.name
  location            = azurerm_resource_group.main.location
  environment_id      = azurerm_container_app_environment.main.id
}

module "apps" {
  source = "./apps"
  # Without an image there is nothing to run yet.
  count = var.image_tag == null ? 0 : 1

  resource_group_name = azurerm_resource_group.main.name
  location            = azurerm_resource_group.main.location
  environment_id      = azurerm_container_app_environment.main.id
  identity_id         = azurerm_user_assigned_identity.app.id
  registry            = azurerm_container_registry.main.login_server
  image_tag           = var.image_tag
  notes_storage       = module.notes.storage_name

  settings = {
    ENVIRONMENT = "azure"

    AGENT_PROVIDER                    = "azure"
    EMBEDDING_PROVIDER                = "azure"
    AZURE_OPENAI_ENDPOINT             = azurerm_cognitive_account.openai.endpoint
    AZURE_OPENAI_API_VERSION          = var.openai_api_version
    AZURE_OPENAI_DEPLOYMENT           = azurerm_cognitive_deployment.chat.name
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT = azurerm_cognitive_deployment.embeddings.name
    QDRANT_SCORE_THRESHOLD            = tostring(var.score_threshold)
    # Tells the Azure library which identity to sign in as.
    AZURE_CLIENT_ID = azurerm_user_assigned_identity.app.client_id

    POSTGRES_HOST = azurerm_postgresql_flexible_server.main.fqdn
    POSTGRES_PORT = "5432"
    POSTGRES_USER = azurerm_postgresql_flexible_server.main.administrator_login
    POSTGRES_DB   = azurerm_postgresql_flexible_server_database.main.name
    # Read by libpq itself: never talk to the database without encryption.
    PGSSLMODE = "require"
  }

  secrets = {
    for variable, name in { API_KEY = "api-key", POSTGRES_PASSWORD = "postgres-password" } :
    variable => { name = name, id = azurerm_key_vault_secret.app[name].versionless_id }
  }

  # A container that starts before its identity has these roles fails.
  depends_on = [
    azurerm_postgresql_flexible_server_firewall_rule.azure_services,
    azurerm_role_assignment.app_pulls_images,
    azurerm_role_assignment.app_reads_secrets,
    azurerm_role_assignment.app_uses_models,
  ]
}
