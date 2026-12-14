from psycopg.conninfo import conninfo_to_dict

from core.config import Settings, settings


def _postgres_settings() -> Settings:
    """Build settings with known PostgreSQL credentials.

    Returns:
        A copy of the app settings with fixed connection fields.
    """
    return settings.model_copy(
        update={
            "POSTGRES_USER": "user",
            "POSTGRES_PASSWORD": "secret",
            "POSTGRES_HOST": "db",
            "POSTGRES_PORT": 5433,
            "POSTGRES_DB": "vault",
        }
    )


def test_postgres_dsn_is_plain_libpq_string() -> None:
    """Verifies the DSN has no SQLAlchemy driver prefix psycopg would reject."""
    assert _postgres_settings().POSTGRES_DSN == "postgresql://user:secret@db:5433/vault"


def test_postgres_url_adds_psycopg_driver_for_sqlalchemy() -> None:
    """Verifies SQLAlchemy gets the same address with the psycopg driver."""
    assert (
        _postgres_settings().POSTGRES_URL
        == "postgresql+psycopg://user:secret@db:5433/vault"
    )


def test_postgres_dsn_escapes_special_characters_in_password() -> None:
    """Verifies an '@' in the password does not end up in the host."""
    custom = settings.model_copy(
        update={"POSTGRES_PASSWORD": "p@ss/word", "POSTGRES_HOST": "db"}
    )

    parsed = conninfo_to_dict(custom.POSTGRES_DSN)

    assert parsed["password"] == "p@ss/word"
    assert parsed["host"] == "db"
