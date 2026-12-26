import os
from pathlib import Path

from dotenv import load_dotenv
from testcontainers.community.postgres import PostgresContainer

EVAL_DIR = Path(__file__).parent.parent
VAULT = EVAL_DIR / "dataset" / "vault"
DATASET = EVAL_DIR / "dataset" / "dataset.yaml"
DIALOGS = EVAL_DIR / "dataset" / "dialogs.yaml"
RESULTS = EVAL_DIR / "results"
PROGRESS = EVAL_DIR / ".progress"
NOTES_COUNT = 50
# One run is noise: conclusions about models are drawn from the average.
RUNS = 2
EVAL_DATABASE = "voicevault_eval"
EVAL_COLLECTION = "eval_notes"


def use_eval_environment(postgres: PostgresContainer) -> None:
    """Point the application at the eval vault, database and collection.

    Models and search settings come from .env, so the suite measures the system
    as it is configured for real use. Hosts are replaced because .env names them
    as containers see them, while the suite runs on the host machine.

    Must be called before `core.config` is imported: settings are read once.

    Args:
        postgres: Running container with the throwaway eval database.
    """
    load_dotenv(EVAL_DIR.parent / ".env")
    ollama = os.environ.get("OLLAMA_API_BASE", "http://localhost:11434/api")
    os.environ.update(
        POSTGRES_HOST=postgres.get_container_host_ip(),
        POSTGRES_PORT=str(postgres.get_exposed_port(5432)),
        POSTGRES_USER=postgres.username,
        POSTGRES_PASSWORD=postgres.password,
        POSTGRES_DB=postgres.dbname,
        QDRANT_HOST="localhost",
        QDRANT_COLLECTION_NAME=EVAL_COLLECTION,
        OBSIDIAN_DIR=str(VAULT),
        OLLAMA_API_BASE=ollama.replace("host.docker.internal", "localhost"),
    )
