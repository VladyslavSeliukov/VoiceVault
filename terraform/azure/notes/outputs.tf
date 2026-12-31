output "storage_name" {
  description = "Name the environment knows the share by."
  value       = azurerm_container_app_environment_storage.notes.name

  # The first container that mounts it should find the notes there.
  depends_on = [azurerm_storage_share_file.notes]
}
