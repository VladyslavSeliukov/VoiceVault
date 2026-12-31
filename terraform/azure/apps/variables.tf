variable "resource_group_name" {
  type = string
}

variable "location" {
  type = string
}

variable "environment_id" {
  description = "Container Apps environment to run in."
  type        = string
}

variable "identity_id" {
  description = "Identity that pulls the image, reads the secrets and uses the models."
  type        = string
}

variable "registry" {
  description = "Address of the registry with the image."
  type        = string
}

variable "image_tag" {
  type = string
}

variable "settings" {
  description = "Environment variables that are no secrets."
  type        = map(string)
}

variable "secrets" {
  description = "Environment variable -> secret in the vault: its name and its id without a version."
  type = map(object({
    name = string
    id   = string
  }))
}

variable "notes_storage" {
  description = "Name of the mounted share with the notes."
  type        = string
}
