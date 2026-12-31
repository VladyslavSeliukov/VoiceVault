# The 50 invented notes of the eval. The folder is not a variable on purpose: nobody
# should be able to send a real vault to the cloud by changing a setting.
locals {
  notes_dir = "${path.module}/../../../eval/dataset/vault"
  folders   = toset(["Processed", "RAW"])
  notes     = fileset(local.notes_dir, "{Processed,RAW}/*.md")
}

resource "azurerm_storage_account" "notes" {
  name                            = var.account_name
  resource_group_name             = var.resource_group_name
  location                        = var.location
  account_tier                    = "Standard"
  account_replication_type        = "LRS"
  allow_nested_items_to_be_public = false
}

resource "azurerm_storage_share" "notes" {
  name               = "notes"
  storage_account_id = azurerm_storage_account.notes.id
  quota              = 1
}

resource "azurerm_storage_share_directory" "notes" {
  for_each = local.folders

  name              = each.key
  storage_share_url = azurerm_storage_share.notes.url
}

resource "azurerm_storage_share_file" "notes" {
  for_each = local.notes

  name              = basename(each.key)
  path              = azurerm_storage_share_directory.notes[dirname(each.key)].name
  storage_share_url = azurerm_storage_share.notes.url
  source            = "${local.notes_dir}/${each.key}"
  content_md5       = filemd5("${local.notes_dir}/${each.key}")
}

# Container Apps can mount a share only with the key of the account, so this key is in
# the state. That is one more reason to keep the state out of git.
resource "azurerm_container_app_environment_storage" "notes" {
  name                         = "notes"
  container_app_environment_id = var.environment_id
  account_name                 = azurerm_storage_account.notes.name
  access_key                   = azurerm_storage_account.notes.primary_access_key
  share_name                   = azurerm_storage_share.notes.name
  access_mode                  = "ReadOnly"
}
