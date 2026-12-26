import secrets

from fastapi import Header, HTTPException, status

from .config import settings


def _extract_presented_key(authorization: str | None, x_api_key: str | None) -> str | None:
    if authorization:
        scheme, _, credentials = authorization.partition(" ")
        if scheme.lower() == "bearer" and credentials.strip():
            return credentials.strip()
    if x_api_key and x_api_key.strip():
        return x_api_key.strip()
    return None


def require_api_key(
    authorization: str | None = Header(default=None, description="Standard `Authorization: Bearer <API_KEY>` header."),
    x_api_key: str | None = Header(default=None, alias="X-API-Key", description="Alternative header for the API key."),
) -> None:
    """Enforce API key authentication when ``API_KEY`` is configured.

    When ``API_KEY`` is unset the service runs in open (local development) mode and logs a
    warning at startup.
    """
    expected = settings.api_key_value
    if expected is None:
        return

    presented = _extract_presented_key(authorization, x_api_key)
    if presented is None or not secrets.compare_digest(presented.encode("utf-8"), expected.encode("utf-8")):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "Bearer"},
        )
