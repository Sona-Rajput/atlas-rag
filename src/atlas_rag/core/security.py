"""JWT authentication and caller identity verification."""

from dataclasses import dataclass
from typing import Any

import jwt
from jwt import PyJWTError
from jwt.types import Options

from atlas_rag.core.config import Settings
from atlas_rag.core.exceptions import AuthenticationError


@dataclass(frozen=True, slots=True)
class AuthUser:
    """Verified authenticated user principal."""

    user_id: str
    claims: dict[str, Any]


class JWTAuthenticator:
    """Verifies bearer JWT tokens and extracts the authoritative user_id."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def verify_bearer_token(self, authorization_header: str | None) -> AuthUser:
        """Validate Authorization header and return the authenticated user."""
        if not authorization_header:
            raise AuthenticationError("Missing Authorization header.")

        scheme, _, token = authorization_header.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            raise AuthenticationError("Authorization header must use Bearer scheme.")

        key = (
            self._settings.jwt_public_key.get_secret_value()
            if self._settings.jwt_public_key is not None
            else self._settings.jwt_secret_key.get_secret_value()
        )
        options: Options = {"require": ["exp", self._settings.jwt_user_claim]}
        try:
            claims = jwt.decode(
                token.strip(),
                key=key,
                algorithms=[self._settings.jwt_algorithm],
                audience=self._settings.jwt_audience,
                issuer=self._settings.jwt_issuer,
                options=options,
            )
        except PyJWTError as exc:
            raise AuthenticationError("Invalid or expired JWT token.", cause=exc) from exc

        raw_user_id = claims.get(self._settings.jwt_user_claim)
        if not isinstance(raw_user_id, str) or not raw_user_id.strip():
            raise AuthenticationError("JWT token does not contain a valid user identifier.")

        return AuthUser(user_id=raw_user_id.strip(), claims=claims)
