locals {
  image = "${var.registry}/voicevault:${var.image_tag}"

  app_env = merge(var.settings, {
    REDIS_URL    = "redis://${azurerm_container_app.store["redis"].name}:${local.stores.redis.port}/0"
    QDRANT_HOST  = azurerm_container_app.store["qdrant"].name
    QDRANT_PORT  = tostring(local.stores.qdrant.port)
    OBSIDIAN_DIR = "/vault"

    # The settings require them, but only the bot and the voice pipeline use them, and
    # those do not run here.
    BOT_TOKEN         = "not-used"
    EMBEDDING_MODEL   = "not-used"
    HOST_OBSIDIAN_DIR = "not-used"
    LLM_MODEL         = "not-used"
    RABBITMQ_PASS     = "not-used"
    RABBITMQ_USER     = "not-used"
    WHISPER_CPP_DIR   = "not-used"
    WHISPER_HOST      = "not-used"
    WHISPER_MODEL     = "not-used"
    WHISPER_PORT      = "0"
  })

  # One-time work with the same image. The index job also repairs the search after
  # Qdrant has lost its data; for notes that are indexed it does nothing.
  jobs = {
    migrate = { command = ["alembic", "upgrade", "head"], cron = null }
    index   = { command = ["python", "src/index_vault.py"], cron = "*/15 * * * *" }
  }
}

resource "azurerm_container_app" "api" {
  name                         = "api"
  resource_group_name          = var.resource_group_name
  container_app_environment_id = var.environment_id
  revision_mode                = "Single"

  identity {
    type         = "UserAssigned"
    identity_ids = [var.identity_id]
  }

  registry {
    server   = var.registry
    identity = var.identity_id
  }

  dynamic "secret" {
    for_each = var.secrets
    content {
      name                = secret.value.name
      identity            = var.identity_id
      key_vault_secret_id = secret.value.id
    }
  }

  template {
    # Nobody asks: nothing runs and nothing is paid. The first question after a pause
    # waits for the start.
    min_replicas = 0
    max_replicas = 2
    # Answers that are being written are finished, see the command.
    termination_grace_period_seconds = 180

    container {
      name   = "api"
      image  = local.image
      cpu    = 0.5
      memory = "1Gi"
      command = [
        "uvicorn", "api.main:create_app", "--factory", "--host", "0.0.0.0",
        "--port", "8000", "--timeout-graceful-shutdown", "170",
      ]

      dynamic "env" {
        for_each = local.app_env
        content {
          name  = env.key
          value = env.value
        }
      }

      dynamic "env" {
        for_each = var.secrets
        content {
          name        = env.key
          secret_name = env.value.name
        }
      }

      volume_mounts {
        name = "notes"
        path = "/vault"
      }

      startup_probe {
        transport               = "TCP"
        port                    = 8000
        interval_seconds        = 5
        failure_count_threshold = 24
      }

      # /health also checks the databases. Without them the API gets no requests, but
      # it is not restarted: that would not bring them back.
      readiness_probe {
        transport = "HTTP"
        port      = 8000
        path      = "/health"
        timeout   = 5
      }

      liveness_probe {
        transport = "TCP"
        port      = 8000
      }
    }

    volume {
      name         = "notes"
      storage_type = "AzureFile"
      storage_name = var.notes_storage
    }

    http_scale_rule {
      name                = "requests"
      concurrent_requests = "10"
    }
  }

  ingress {
    external_enabled = true
    target_port      = 8000

    traffic_weight {
      latest_revision = true
      percentage      = 100
    }
  }
}

resource "azurerm_container_app_job" "job" {
  for_each = local.jobs

  name                         = each.key
  resource_group_name          = var.resource_group_name
  location                     = var.location
  container_app_environment_id = var.environment_id
  replica_timeout_in_seconds   = 600
  replica_retry_limit          = 1

  dynamic "manual_trigger_config" {
    for_each = each.value.cron == null ? [1] : []
    content {}
  }

  dynamic "schedule_trigger_config" {
    for_each = each.value.cron == null ? [] : [each.value.cron]
    content {
      cron_expression = schedule_trigger_config.value
    }
  }

  identity {
    type         = "UserAssigned"
    identity_ids = [var.identity_id]
  }

  registry {
    server   = var.registry
    identity = var.identity_id
  }

  dynamic "secret" {
    for_each = var.secrets
    content {
      name                = secret.value.name
      identity            = var.identity_id
      key_vault_secret_id = secret.value.id
    }
  }

  template {
    container {
      name    = each.key
      image   = local.image
      cpu     = 0.5
      memory  = "1Gi"
      command = each.value.command

      dynamic "env" {
        for_each = local.app_env
        content {
          name  = env.key
          value = env.value
        }
      }

      dynamic "env" {
        for_each = var.secrets
        content {
          name        = env.key
          secret_name = env.value.name
        }
      }

      volume_mounts {
        name = "notes"
        path = "/vault"
      }
    }

    volume {
      name         = "notes"
      storage_type = "AzureFile"
      storage_name = var.notes_storage
    }
  }
}
