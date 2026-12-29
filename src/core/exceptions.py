class VoiceVaultError(Exception):
    """Base exception for all domain errors in VoiceVault."""

    pass


class VectorStorageError(VoiceVaultError):
    """Base exception for Qdrant and embedding operations."""

    pass


class LLMProcessingError(VoiceVaultError):
    """Raised when the local LLM fails to analyze the transcript."""

    pass


class STTProcessingError(VoiceVaultError):
    """Raised when whisper.cpp fails to transcribe the audio."""

    pass


class VaultIOError(VoiceVaultError):
    """Raised when failing to read or write markdown files to Obsidian."""

    pass


class BufferStateError(VoiceVaultError):
    """Raised when Redis operations for user buffering fail."""

    pass


class DatabaseError(VoiceVaultError):
    """Raised when a database transaction or connection fails."""

    pass


class PipelineError(VoiceVaultError):
    """Raised when the background pipeline orchestration or message broker fails."""

    pass


class LLMConfigurationError(VoiceVaultError):
    """Raised when a chat model provider is selected but not configured."""

    pass


class ApiConfigurationError(VoiceVaultError):
    """Raised when the HTTP API is started without the settings it needs."""

    pass


class AgentError(VoiceVaultError):
    """Raised when the agent fails to answer the user's question."""

    pass


class AgentBusyError(AgentError):
    """Raised when another question of the same conversation is still running."""

    pass


class AgentLoopError(AgentError):
    """Raised when the agent runs out of graph steps without an answer."""

    pass


class AgentTimeoutError(AgentError):
    """Raised when the chat model does not reply to the agent in time."""

    pass


class AgentModelUnavailableError(AgentError):
    """Raised when the agent's chat model cannot be reached or refuses to serve."""

    pass


class NoteNotFoundError(VoiceVaultError):
    """Raised when a requested note does not exist in the vault."""

    pass
