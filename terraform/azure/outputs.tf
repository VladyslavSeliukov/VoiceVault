output "resource_group" {
  value = azurerm_resource_group.main.name
}

output "registry" {
  description = "Where the image has to be pushed."
  value       = azurerm_container_registry.main.login_server
}

output "key_vault" {
  description = "Holds the API key: az keyvault secret show --vault-name <this> --name api-key"
  value       = azurerm_key_vault.main.name
}

output "openai_endpoint" {
  description = "AZURE_OPENAI_ENDPOINT for the eval on a laptop, which needs no key after az login."
  value       = azurerm_cognitive_account.openai.endpoint
}

output "api_url" {
  description = "Public address of the API, once it is deployed."
  value       = one(module.apps[*].api_url)
}
