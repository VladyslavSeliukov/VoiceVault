variable "subscription_id" {
  description = "Subscription to create everything in: az account show --query id"
  type        = string
}

variable "location" {
  description = "Azure region. It has to offer both models and PostgreSQL B_Standard_B1ms."
  type        = string
  default     = "swedencentral"
}

variable "image_tag" {
  description = "Tag of the VoiceVault image in the registry, a short commit SHA. Without it only the infrastructure is created, because the image needs the registry first."
  type        = string
  default     = null

  validation {
    condition     = var.image_tag != "latest"
    error_message = "Use a commit SHA: with 'latest' nobody can tell what is running."
  }
}

variable "chat_model" {
  description = "Chat model of the agent; it has to support tool calling. Capacity is the limit in thousands of tokens a minute."
  type = object({
    name     = string
    version  = string
    capacity = number
  })
}

variable "embedding_model" {
  description = "Model that makes the vectors; it has to support 1024 dimensions."
  type = object({
    name     = string
    version  = string
    capacity = number
  })
  default = {
    name     = "text-embedding-3-small"
    version  = "1"
    capacity = 50
  }
}

variable "openai_api_version" {
  description = "Version of the Azure OpenAI API, from the portal."
  type        = string
}

variable "score_threshold" {
  description = "Lowest similarity of a found note. Measure it for the embedding model with the eval of the search."
  type        = number
}

variable "secrets_version" {
  description = "Raise it by one to replace the database password and the API key."
  type        = number
  default     = 1
}
