# Checks what runs in the cloud without an Azure account: terraform test
#
# The modules are tested one by one. The root cannot be: it reads the password of the
# database as an ephemeral value, and Terraform cannot replace those by mocks yet.
mock_provider "azurerm" {
  mock_resource "azurerm_storage_account" {
    defaults = { id = "/subscriptions/00000000-0000-0000-0000-000000000000/resourceGroups/rg/providers/Microsoft.Storage/storageAccounts/stvoicevault" }
  }
  mock_resource "azurerm_storage_share" {
    defaults = { url = "https://stvoicevault.file.core.windows.net/notes" }
  }
}

variables {
  resource_group_name = "rg-voicevault-dev"
  location            = "swedencentral"
  environment_id      = "/subscriptions/00000000-0000-0000-0000-000000000000/resourceGroups/rg/providers/Microsoft.App/managedEnvironments/cae"
}

run "apps" {
  command = apply

  module {
    source = "./apps"
  }

  variables {
    identity_id   = "/subscriptions/00000000-0000-0000-0000-000000000000/resourceGroups/rg/providers/Microsoft.ManagedIdentity/userAssignedIdentities/id"
    registry      = "acrvoicevault.azurecr.io"
    image_tag     = "abc1234"
    notes_storage = "notes"
    settings      = { POSTGRES_HOST = "db" }
    secrets = {
      API_KEY           = { name = "api-key", id = "https://kv.vault.azure.net/secrets/api-key" }
      POSTGRES_PASSWORD = { name = "postgres-password", id = "https://kv.vault.azure.net/secrets/postgres-password" }
    }
  }

  assert {
    condition     = azurerm_container_app.api.ingress[0].external_enabled && alltrue([for store in azurerm_container_app.store : !store.ingress[0].external_enabled])
    error_message = "Only the API may be public: Redis and Qdrant have no password."
  }

  assert {
    condition     = azurerm_container_app.api.template[0].container[0].image == "acrvoicevault.azurecr.io/voicevault:abc1234"
    error_message = "The API has to run the image of the given commit."
  }

  # Every container gets each secret as a reference, and the reference exists.
  assert {
    condition = alltrue([
      for app in concat([azurerm_container_app.api], values(azurerm_container_app_job.job)) :
      toset([for env in app.template[0].container[0].env : env.name if env.secret_name != null && env.secret_name != ""]) == toset(["API_KEY", "POSTGRES_PASSWORD"])
      && toset([for env in app.template[0].container[0].env : env.secret_name if env.secret_name != null && env.secret_name != ""]) == toset([for secret in app.secret : secret.name])
    ])
    error_message = "A secret is missing or written as plain text."
  }

  assert {
    condition     = { for env in azurerm_container_app.api.template[0].container[0].env : env.name => env.value }["REDIS_URL"] == "redis://redis:6379/0"
    error_message = "The API has to find Redis by the name of its app."
  }

  assert {
    condition     = { for name, job in azurerm_container_app_job.job : name => length(job.schedule_trigger_config) } == { index = 1, migrate = 0 }
    error_message = "The index is repaired on a schedule, migrations are started by hand."
  }
}

run "notes" {
  command = apply

  module {
    source = "./notes"
  }

  variables {
    account_name = "stvoicevault"
  }

  assert {
    condition     = length(azurerm_storage_share_file.notes) == 100 && alltrue([for file in azurerm_storage_share_file.notes : strcontains(file.source, "/eval/dataset/vault/")])
    error_message = "Only the 50 invented notes and their transcripts may leave the machine."
  }

  assert {
    condition     = azurerm_container_app_environment_storage.notes.access_mode == "ReadOnly"
    error_message = "The agent only reads the notes."
  }
}
