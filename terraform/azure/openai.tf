resource "azurerm_cognitive_account" "openai" {
  name                = "oai-${local.name}"
  resource_group_name = azurerm_resource_group.main.name
  location            = azurerm_resource_group.main.location
  kind                = "OpenAI"
  sku_name            = "S0"
  # Signing in with an identity works only with an address of its own, and it is the
  # only way in: the keys of the resource are switched off.
  custom_subdomain_name = "oai-${local.name}"
  local_auth_enabled    = false
}

resource "azurerm_cognitive_deployment" "chat" {
  name                 = "chat"
  cognitive_account_id = azurerm_cognitive_account.openai.id
  # The eval measured this version, so Azure must not replace it by itself.
  version_upgrade_option = "NoAutoUpgrade"

  model {
    format  = "OpenAI"
    name    = var.chat_model.name
    version = var.chat_model.version
  }

  sku {
    name     = "GlobalStandard"
    capacity = var.chat_model.capacity
  }
}

resource "azurerm_cognitive_deployment" "embeddings" {
  name                 = "embeddings"
  cognitive_account_id = azurerm_cognitive_account.openai.id
  # Vectors of another version could not be compared with the stored ones.
  version_upgrade_option = "NoAutoUpgrade"

  model {
    format  = "OpenAI"
    name    = var.embedding_model.name
    version = var.embedding_model.version
  }

  sku {
    name     = "GlobalStandard"
    capacity = var.embedding_model.capacity
  }

  # Azure refuses to change two deployments of one resource at the same time.
  depends_on = [azurerm_cognitive_deployment.chat]
}
