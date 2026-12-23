from prometheus_client import Counter, Gauge, Histogram


class AIMetrics:
    """Metrics for AI operations and external service interactions."""

    OPERATION_DURATION = Histogram(
        "ai_operation_duration_seconds",
        "Time spent on AI or external service requests",
        ["operation", "provider"],
        buckets=(
            0.1,
            0.5,
            1.0,
            2.5,
            5.0,
            10.0,
            30.0,
            60.0,
            120.0,
            180.0,
            300.0,
            360.0,
            400.0,
            460.0,
            520.0,
            600.0,
        ),
    )

    AUDIO_PROCESSING_SIZE = Histogram(
        "audio_processing_size_bytes",
        "Size of incoming audio payloads sent for STT processing",
        buckets=(
            102400,
            512000,
            1048576,
            2097152,
            5242880,
            10485760,
            15728640,
            20971520,
        ),
    )

    OPERATION_ERRORS = Counter(
        "ai_operation_errors_total",
        "Errors encountered during AI service requests",
        ["operation", "provider", "error_type"],
    )


class BusinessMetrics:
    """Core domain and business logic metrics."""

    VOICE_MESSAGES_RECEIVED = Counter(
        "voice_messages_received_total",
        "Total voice messages received by the bot",
    )

    NOTES_SAVED = Counter(
        "notes_saved_total",
        "Total formatted notes successfully saved to the Obsidian vault",
    )

    RAG_QUERIES = Counter(
        "rag_queries_total",
        "Total /rag commands executed by the user",
    )

    AGENT_QUESTIONS = Counter(
        "agent_questions_total",
        "Total /ask questions sent to the agent by the user",
    )

    TAGS_ASSIGNED = Counter(
        "tags_assigned_total",
        "Taxonomy tags assigned to notes by the LLM",
        ["tag_name"],
    )

    DOMAIN_ERRORS = Counter(
        "domain_errors_total",
        "Domain-specific application logic errors",
        ["error_type"],
    )


class AgentMetrics:
    """Metrics for what happens inside an agent run."""

    RUN_DURATION = Histogram(
        "agent_run_duration_seconds",
        "Duration of one agent graph run, without waiting in the queue or for the lock",
        buckets=(
            1.0,
            5.0,
            10.0,
            30.0,
            60.0,
            90.0,
            120.0,
            180.0,
            240.0,
            300.0,
            600.0,
            900.0,
            1200.0,
            1800.0,
        ),
    )

    TOOL_CALLS = Counter(
        "agent_tool_calls_total",
        "Tool calls requested by the agent model",
        ["tool"],
    )

    QUERY_REWRITES = Counter(
        "agent_query_rewrites_total",
        "Search queries rephrased after the grader rejected the results",
    )

    ERRORS = Counter(
        "agent_errors_total",
        "Failed attempts to answer an agent question",
        ["error_type"],
    )


class WorkerMetrics:
    """Metrics for Taskiq background task processing."""

    TASK_DURATION = Histogram(
        "worker_task_duration_seconds",
        "Duration of background tasks executed by Taskiq",
        ["task_name"],
        buckets=(
            0.1,
            0.5,
            1.0,
            2.5,
            5.0,
            10.0,
            30.0,
            60.0,
            120.0,
            180.0,
            300.0,
            360.0,
            400.0,
            460.0,
            520.0,
            600.0,
        ),
    )

    TASKS_TOTAL = Counter(
        "worker_tasks_total",
        "Total number of background tasks processed",
        ["task_name", "status"],
    )

    TASKS_DEAD_LETTERED = Counter(
        "worker_tasks_dead_lettered_total",
        "Total number of tasks routed to the dead-letter queue after final failure",
        ["task_name"],
    )

    QUEUE_DEPTH = Gauge(
        "worker_queue_depth",
        "Current number of pending tasks in the broker queue",
    )


class InfraMetrics:
    """Metrics for infrastructure components like Redis and Databases."""

    REDIS_PUBSUB_EVENTS = Counter(
        "redis_pubsub_events_total",
        "Number of UI events published to the Redis Pub/Sub channel",
        ["event_type"],
    )
