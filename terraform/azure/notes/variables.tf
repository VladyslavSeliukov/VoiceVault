variable "account_name" {
  description = "Name of the storage account, unique in the whole of Azure."
  type        = string
}

variable "resource_group_name" {
  type = string
}

variable "location" {
  type = string
}

variable "environment_id" {
  description = "Container Apps environment that mounts the share."
  type        = string
}
