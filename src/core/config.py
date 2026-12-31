from typing import Annotated, Literal, Self
from urllib.parse import quote
from zoneinfo import ZoneInfo

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings

ChatProvider = Literal["ollama", "anthropic", "azure"]
EmbeddingProvider = Literal["ollama", "azure"]
McpTransport = Literal["stdio", "http"]
ToolsSource = Literal["local", "mcp"]

# A secret that another program sends with every request. Nobody types it in, so it
# can be long enough that guessing makes no sense.
SharedSecret = Annotated[SecretStr, Field(min_length=32)]

# Graph steps one rewrite adds: rewrite_query, agent, tools, grade_documents.
AGENT_STEPS_PER_REWRITE = 4
# Steps of a run without rewrites, with room to open two notes: the first
# search (agent, tools, grade_documents), the answer (agent), two get_note
# rounds (tools, agent each) and the last step, on which LangGraph only finds
# that nothing is left to run. It checks the limit before that.
AGENT_BASE_STEPS = 9


class Settings(BaseSettings):
    """Application settings and environment variables configuration.

    Attributes:
        ENVIRONMENT: The execution environment (e.g., "local", "prod").
        LOG_LEVEL: The global logging level (e.g., "INFO", "DEBUG").
        TIMEZONE: The time zone of the user, e.g. "Europe/Warsaw". /stats sorts notes
            into days, weeks and months by it; everything is stored in UTC.
        METRICS_PORT_BOT: The network port on which the Telegram bot exposes Prometheus
            metrics.
        METRICS_PORT_WORKER: The network port on which the background worker exposes
            Prometheus metrics.
        METRICS_PORT_API: The network port on which the HTTP API exposes Prometheus
            metrics; not the port that answers questions.

        GRAFANA_ADMIN_USER: The initial username for logging into the Grafana dashboard.
        GRAFANA_ADMIN_PASSWORD: The initial password for logging into the Grafana
            dashboard.

        BOT_TOKEN: The Telegram Bot API token required for authentication.
        VOICES_DIR: The directory path where downloaded voice messages are stored.

        WHISPER_PORT: The port number on which the local whisper server operates.
        WHISPER_HOST: The hostname or IP address of the whisper server.

        WHISPER_CPP_DIR: The absolute path to the whisper.cpp repository directory.
        WHISPER_MODEL: The filename of the whisper model loaded by the server.

        HOST_OBSIDIAN_DIR: The path to the Obsidian vault directory on the host machine.
        OBSIDIAN_DIR: The target path where Obsidian notes are stored.

        OLLAMA_API_BASE: The base URL for communicating with the local Ollama API.
        LLM_MODEL: The name of the local LLM model used for text generation.
        LLM_NUM_CTX: The size of the context window in tokens for LLM requests.
        EMBEDDING_MODEL: The name of the model used to generate text embeddings.
        OLLAMA_KEEP_ALIVE: The duration to keep the LLM/embedding model loaded in memory
            after requests.

        WHISPER_TIMEOUT: The HTTP timeout in seconds for one transcription request to
            the whisper server.
        OLLAMA_TIMEOUT_EMBEDDING: The HTTP timeout in seconds for one embedding request,
            also to Azure.
        OLLAMA_TIMEOUT_LLM: The HTTP timeout in seconds for one chat model request;
            also applied to the "anthropic" and "azure" providers.

        AGENT_PROVIDER: The chat model provider used by the agent ("ollama",
            "anthropic" or "azure").
        JUDGE_PROVIDER: The chat model provider used by the eval judge.
        ANTHROPIC_API_KEY: The Anthropic API key, required only when a role uses the
            "anthropic" provider.
        ANTHROPIC_MODEL: The Claude model name used by the "anthropic" provider.

        EMBEDDING_PROVIDER: Who turns texts into vectors ("ollama" or "azure"). Vectors
            of different models cannot be compared, so a change needs a new collection
            and an empty index table, and QDRANT_SCORE_THRESHOLD has to be measured
            again.
        AZURE_OPENAI_ENDPOINT: The address of the Azure OpenAI resource.
        AZURE_OPENAI_API_VERSION: The version of its API.
        AZURE_OPENAI_API_KEY: The key of the resource, for local development. Without
            it the process signs in with its Azure identity.
        AZURE_OPENAI_DEPLOYMENT: The name of the chat model's deployment, which is not
            the name of the model.
        AZURE_OPENAI_EMBEDDING_DEPLOYMENT: The name of the embedding model's deployment.

        REDIS_URL: The connection string for the Redis instance used for buffer state.
        FLUSH_TIMEOUT_MINUTES: The inactivity duration in minutes before triggering an
            auto-flush.
        AGENT_TOOLS_SOURCE: Where the agent's tools run: in the worker or behind MCP.
        AGENT_LOCK_TTL_SECONDS: How long a conversation lock lives if its task dies
            without releasing it; must exceed the longest agent run.
        AGENT_LOCK_WAIT_SECONDS: How long a question waits for the previous question
            in the same conversation before the user is told to wait.
        AGENT_RECURSION_LIMIT: The maximum number of graph steps in one agent run;
            must leave room for every rewrite, see AGENT_MAX_REWRITES.
        AGENT_MAX_REWRITES: How many times the agent may rephrase a question
            whose search found no relevant notes.
        AGENT_GRADE_ATTEMPTS: How many times the relevance grader is asked again
            when its reply does not match the expected schema.
        AGENT_HISTORY_MAX_TOKENS: The estimated token budget for the dialog history
            sent to the agent model; keep it well below LLM_NUM_CTX to leave room
            for the system prompt, tool schemas and the answer.
        AGENT_TRANSCRIPT_MAX_TOKENS: The estimated size of a raw transcript the agent
            or an MCP client may open with a note; a longer one is cut. The agent may
            open three at once, which together with its instructions, the notes and the
            answer have to fit into LLM_NUM_CTX.
        AGENT_CHECKPOINT_POOL_MIN_SIZE: The number of Postgres connections the
            agent checkpointer keeps open in each process that runs the agent.
        AGENT_CHECKPOINT_POOL_MAX_SIZE: The maximum number of Postgres connections
            the agent checkpointer may open in each process that runs the agent.
        IDEMPOTENCY_TTL_SECONDS: The time-to-live in seconds for idempotency locks to
            prevent duplicate tasks.

        RABBITMQ_USER: The username for authenticating with the RabbitMQ broker.
        RABBITMQ_PASS: The password for authenticating with the RabbitMQ broker.

        POSTGRES_USER: The username for authenticating with the PostgreSQL database.
        POSTGRES_PASSWORD: The password for authenticating with the PostgreSQL database.
        POSTGRES_DB: The name of the PostgreSQL database to connect to.
        POSTGRES_HOST: The hostname or IP address of the PostgreSQL server.
        POSTGRES_PORT: The port number on which the PostgreSQL server operates.
        DB_POOL_SIZE: The number of connections the SQLAlchemy engine keeps open in
            each process.
        DB_POOL_MAX_OVERFLOW: The number of extra connections the SQLAlchemy engine
            may open above DB_POOL_SIZE under load.
        DB_POOL_TIMEOUT_SECONDS: How long a request waits for a free SQLAlchemy
            connection before failing.

        QDRANT_HOST: The hostname or IP address of the Qdrant vector database server.
        QDRANT_PORT: The port number on which the Qdrant HTTP service operates.
        QDRANT_COLLECTION_NAME: The name of the collection in Qdrant where note
            embeddings are stored.
        QDRANT_VECTOR_SIZE: The vector dimension size configured for the Qdrant
            collection.
        QDRANT_SEARCH_LIMIT: The maximum number of semantically similar notes
            to retrieve from the database during a single RAG query.
        QDRANT_SCORE_THRESHOLD: The minimum cosine similarity score (0.0 to 1.0)
            required for a retrieved vector to be considered a relevant match,
            filtering out unrelated context.
        RAG_SMALL_TO_BIG: Whether /rag gives the model the raw transcripts of the
            found notes besides the notes themselves.
        RAG_RESERVED_TOKENS: The part of LLM_NUM_CTX that transcripts must leave free
            for the system prompt, the question and the answer.
        NOTE_SNIPPET_MAX_CHARS: How much of a note's text is stored next to its
            vector and shown in the agent's search results. Notes indexed before
            a change keep their old snippet until they are indexed again.
        VECTOR_SYNC_CRON: The cron schedule of the task that syncs vault notes to
            Qdrant.

        MCP_TRANSPORT: "stdio" for a client that starts the server, "http" for others.
        MCP_HOST: The network interface the MCP server listens on over HTTP.
        MCP_PORT: The port the MCP server listens on over HTTP.
        MCP_AUTH_TOKEN: The secret every HTTP client has to send; required for the
            "http" transport and for AGENT_TOOLS_SOURCE "mcp", not used by "stdio".
        MCP_SERVER_URL: The address at which the worker finds the MCP server.
        MCP_TIMEOUT: The timeout in seconds for one MCP request, embedding included.

        API_KEY: The secret every client of the HTTP API has to send. Only the API
            needs it, and it does not start without one.

        LANGFUSE_ENABLED: Whether agent runs are sent to Langfuse. A trace holds the
            questions, the notes the agent has read and its answers, so this is off
            unless it is turned on for notes that may leave the machine.
        LANGFUSE_PUBLIC_KEY: The public key of the Langfuse project, its login.
        LANGFUSE_SECRET_KEY: The secret key of the Langfuse project.
        LANGFUSE_HOST: The address of Langfuse; the default is its EU cloud.

    Properties:
        WHISPER_URL: Dynamically constructs the full HTTP URL for the whisper server.
        RABBITMQ_URL: Dynamically constructs the AMQP connection string for RabbitMQ.
        POSTGRES_DSN: Plain libpq connection string for PostgreSQL, as raw psycopg
            and the LangGraph checkpointer expect.
        POSTGRES_URL: Dynamically constructs the async connection string for PostgreSQL
            via psycopg3.
        OLLAMA_BASE_URL: The Ollama server root URL without the '/api' suffix.
    """

    ENVIRONMENT: str
    LOG_LEVEL: str = "INFO"
    TIMEZONE: ZoneInfo = ZoneInfo("UTC")
    METRICS_PORT_BOT: int = 9090
    METRICS_PORT_WORKER: int = 9091
    METRICS_PORT_API: int = 9092

    GRAFANA_ADMIN_USER: str = "admin"
    GRAFANA_ADMIN_PASSWORD: str = "admin"

    BOT_TOKEN: str
    VOICES_DIR: str = "storage/voices"

    WHISPER_PORT: int
    WHISPER_HOST: str

    WHISPER_CPP_DIR: str
    WHISPER_MODEL: str

    HOST_OBSIDIAN_DIR: str
    OBSIDIAN_DIR: str = "/app/storage/obsidian"

    OLLAMA_API_BASE: str = "http://host.docker.internal:11434/api"
    LLM_MODEL: str
    LLM_NUM_CTX: int = 8192
    EMBEDDING_MODEL: str
    OLLAMA_KEEP_ALIVE: str = "5m"

    WHISPER_TIMEOUT: float = 120.0
    OLLAMA_TIMEOUT_EMBEDDING: float = 30.0
    OLLAMA_TIMEOUT_LLM: float = 120.0

    AGENT_PROVIDER: ChatProvider = "ollama"
    JUDGE_PROVIDER: ChatProvider = "anthropic"
    ANTHROPIC_API_KEY: SecretStr | None = None
    ANTHROPIC_MODEL: str = "claude-haiku-5-5"

    EMBEDDING_PROVIDER: EmbeddingProvider = "ollama"
    AZURE_OPENAI_ENDPOINT: str | None = None
    AZURE_OPENAI_API_VERSION: str | None = None
    AZURE_OPENAI_API_KEY: SecretStr | None = None
    AZURE_OPENAI_DEPLOYMENT: str | None = None
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT: str | None = None

    REDIS_URL: str = "redis://localhost:6379/0"
    FLUSH_TIMEOUT_MINUTES: int = 60
    IDEMPOTENCY_TTL_SECONDS: int = 86400

    AGENT_TOOLS_SOURCE: ToolsSource = "local"
    AGENT_LOCK_TTL_SECONDS: int = 1800
    AGENT_LOCK_WAIT_SECONDS: int = 300
    AGENT_RECURSION_LIMIT: int = 20
    AGENT_MAX_REWRITES: int = Field(default=2, ge=0)
    AGENT_GRADE_ATTEMPTS: int = Field(default=3, ge=1)
    AGENT_HISTORY_MAX_TOKENS: int = 1800
    AGENT_TRANSCRIPT_MAX_TOKENS: int = Field(default=1500, ge=100)
    AGENT_CHECKPOINT_POOL_MIN_SIZE: int = 1
    AGENT_CHECKPOINT_POOL_MAX_SIZE: int = 10

    RABBITMQ_USER: str
    RABBITMQ_PASS: str

    POSTGRES_HOST: str = "postgres"
    POSTGRES_PORT: int = 5432
    POSTGRES_USER: str
    POSTGRES_PASSWORD: str
    POSTGRES_DB: str
    DB_POOL_SIZE: int = 10
    DB_POOL_MAX_OVERFLOW: int = 10
    DB_POOL_TIMEOUT_SECONDS: float = 10.0

    QDRANT_HOST: str = "qdrant"
    QDRANT_PORT: int = 6333
    QDRANT_COLLECTION_NAME: str = "obsidian_notes"
    QDRANT_VECTOR_SIZE: int = 1024
    QDRANT_SEARCH_LIMIT: int = 3
    QDRANT_SCORE_THRESHOLD: float = 0.4
    RAG_SMALL_TO_BIG: bool = True
    RAG_RESERVED_TOKENS: int = Field(default=1024, ge=0)
    NOTE_SNIPPET_MAX_CHARS: int = Field(default=200, ge=1)
    VECTOR_SYNC_CRON: str = "* * * * *"

    MCP_TRANSPORT: McpTransport = "stdio"
    MCP_HOST: str = "127.0.0.1"
    MCP_PORT: int = 8000
    MCP_AUTH_TOKEN: SharedSecret | None = None
    MCP_SERVER_URL: str = "http://mcp:8000/mcp"
    MCP_TIMEOUT: float = 60.0

    API_KEY: SharedSecret | None = None

    LANGFUSE_ENABLED: bool = False
    LANGFUSE_PUBLIC_KEY: str | None = None
    LANGFUSE_SECRET_KEY: SecretStr | None = None
    LANGFUSE_HOST: str = "https://cloud.langfuse.com"

    @model_validator(mode="after")
    def _check_agent_recursion_limit(self) -> Self:
        """Fail at startup if the agent cannot finish its rewrites within the limit.

        Each rewrite makes the run longer, so a higher AGENT_MAX_REWRITES needs a
        higher AGENT_RECURSION_LIMIT. Without this check the mismatch would only
        show up as GraphRecursionError on hard questions.

        Returns:
            The settings unchanged.

        Raises:
            ValueError: If AGENT_RECURSION_LIMIT is below the steps the rewrites need.
        """
        needed = AGENT_BASE_STEPS + AGENT_STEPS_PER_REWRITE * self.AGENT_MAX_REWRITES
        if self.AGENT_RECURSION_LIMIT < needed:
            raise ValueError(
                f"AGENT_RECURSION_LIMIT={self.AGENT_RECURSION_LIMIT} is too low for "
                f"AGENT_MAX_REWRITES={self.AGENT_MAX_REWRITES}: set it to at least "
                f"{needed}."
            )
        return self

    @model_validator(mode="after")
    def _check_mcp_auth_token(self) -> Self:
        """Fail at startup if the server or the agent uses HTTP without a token.

        Returns:
            The settings unchanged.

        Raises:
            ValueError: If the token is needed and not set.
        """
        over_http = self.MCP_TRANSPORT == "http" or self.AGENT_TOOLS_SOURCE == "mcp"
        if over_http and self.MCP_AUTH_TOKEN is None:
            raise ValueError(
                "MCP_TRANSPORT=http and AGENT_TOOLS_SOURCE=mcp need MCP_AUTH_TOKEN."
            )
        return self

    @model_validator(mode="after")
    def _check_langfuse_keys(self) -> Self:
        """Fail at startup if tracing is on without the keys.

        Langfuse itself would only log a warning and drop every trace.

        Returns:
            The settings unchanged.

        Raises:
            ValueError: If tracing is on and a key is missing or empty.
        """
        secret = self.LANGFUSE_SECRET_KEY
        has_keys = self.LANGFUSE_PUBLIC_KEY and secret and secret.get_secret_value()
        if self.LANGFUSE_ENABLED and not has_keys:
            raise ValueError(
                "LANGFUSE_ENABLED=true needs LANGFUSE_PUBLIC_KEY and "
                "LANGFUSE_SECRET_KEY."
            )
        return self

    @model_validator(mode="after")
    def _check_azure_openai(self) -> Self:
        """Fail at startup if Azure OpenAI is chosen and not described.

        The key is not needed: a service in Azure signs in with its identity.

        Returns:
            The settings unchanged.

        Raises:
            ValueError: If a setting that is needed is missing or empty.
        """
        for_chat = "azure" in {self.AGENT_PROVIDER, self.JUDGE_PROVIDER}
        for_embeddings = self.EMBEDDING_PROVIDER == "azure"
        needed: list[str] = []
        if for_chat or for_embeddings:
            needed += ["AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_VERSION"]
        if for_chat:
            needed.append("AZURE_OPENAI_DEPLOYMENT")
        if for_embeddings:
            needed.append("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")

        missing = [name for name in needed if not getattr(self, name)]
        if missing:
            raise ValueError(f"The provider 'azure' needs {', '.join(missing)}.")
        return self

    @property
    def WHISPER_URL(self) -> str:
        """Dynamically construct the whisper server URL."""
        return f"http://{self.WHISPER_HOST}:{self.WHISPER_PORT}"

    @property
    def RABBITMQ_URL(self) -> str:
        """Dynamically constructs the AMQP connection string for RabbitMQ."""
        return f"amqp://{self.RABBITMQ_USER}:{self.RABBITMQ_PASS}@rabbitmq:5672/"

    @property
    def POSTGRES_DSN(self) -> str:
        """Plain PostgreSQL connection string without a SQLAlchemy driver prefix.

        The user and password are percent-encoded, so characters like '@' or '/'
        in them cannot be mistaken for parts of the URL.
        """
        user = quote(self.POSTGRES_USER, safe="")
        password = quote(self.POSTGRES_PASSWORD, safe="")
        return f"postgresql://{user}:{password}@{self.POSTGRES_HOST}:{self.POSTGRES_PORT}/{self.POSTGRES_DB}"

    @property
    def POSTGRES_URL(self) -> str:
        """Dynamically constructs the connection string for PostgreSQL via psycopg3."""
        return self.POSTGRES_DSN.replace("postgresql://", "postgresql+psycopg://", 1)

    @property
    def OLLAMA_BASE_URL(self) -> str:
        """Ollama server root without the '/api' suffix, as LangChain expects."""
        return self.OLLAMA_API_BASE.removesuffix("/api")


settings = Settings()
