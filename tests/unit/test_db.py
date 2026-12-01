import pytest
from sqlalchemy.exc import SQLAlchemyError

from core.db import get_session
from core.exceptions import DatabaseError, VoiceVaultError


async def test_get_session_wraps_sqlalchemy_error_in_domain_error() -> None:
    """Ensure SQLAlchemy failures surface as the domain DatabaseError."""
    gen = get_session()
    await anext(gen)

    with pytest.raises(DatabaseError) as exc_info:
        await gen.athrow(SQLAlchemyError("boom"))

    assert isinstance(exc_info.value, VoiceVaultError)
    assert isinstance(exc_info.value.__cause__, SQLAlchemyError)
