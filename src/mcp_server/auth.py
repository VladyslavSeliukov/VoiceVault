import secrets

from fastmcp.server.auth import AccessToken, TokenVerifier
from pydantic import SecretStr


class SharedTokenVerifier(TokenVerifier):
    """Lets in clients that know the one token shared by all of them.

    FastMCP reads the Authorization header and answers 401 when verify_token
    returns None. Its own StaticTokenVerifier is meant for development only.
    """

    def __init__(self, expected: SecretStr) -> None:
        """Remember the token to compare with.

        Args:
            expected: The token a client has to send.
        """
        super().__init__()
        self._expected = expected

    async def verify_token(self, token: str) -> AccessToken | None:
        """Compare the client's token with the expected one.

        compare_digest takes the same time wherever the first difference is, so
        the token cannot be guessed character by character. It compares bytes,
        since it refuses text with characters outside ASCII.

        Args:
            token: The token from the Authorization header.

        Returns:
            The identity of the client, or None if the token is wrong.
        """
        expected = self._expected.get_secret_value()
        if not secrets.compare_digest(token.encode(), expected.encode()):
            return None
        return AccessToken(token=token, client_id="voicevault", scopes=[])
