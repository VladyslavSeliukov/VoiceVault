# Redis and Qdrant are reached only from inside the environment, by the name of the app.
# Both keep nothing when they restart. Redis holds only locks here, and the scheduled
# index job fills an empty Qdrant again. Qdrant needs a real disk, while Container Apps
# can only mount network shares.
locals {
  stores = {
    redis  = { image = "redis:8-alpine", port = 6379, cpu = 0.25, memory = "0.5Gi" }
    qdrant = { image = "qdrant/qdrant:v1.19.0", port = 6333, cpu = 0.25, memory = "0.5Gi" }
  }
}

resource "azurerm_container_app" "store" {
  for_each = local.stores

  name                         = each.key
  resource_group_name          = var.resource_group_name
  container_app_environment_id = var.environment_id
  revision_mode                = "Single"

  template {
    # Exactly one: a second copy would hold other data.
    min_replicas = 1
    max_replicas = 1

    container {
      name   = each.key
      image  = each.value.image
      cpu    = each.value.cpu
      memory = each.value.memory
    }
  }

  ingress {
    external_enabled = false
    transport        = "tcp"
    target_port      = each.value.port
    exposed_port     = each.value.port

    traffic_weight {
      latest_revision = true
      percentage      = 100
    }
  }
}
