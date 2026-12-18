from threading import Lock
from time import monotonic

import httpx

from backend.integrations.retailers.config import KrogerSettings


class KrogerAuthenticationError(Exception):
    pass


class KrogerTokenManager:

    def __init__(
        self,
        settings: KrogerSettings,
        client: httpx.Client,
    ):
        self.settings = settings
        self.client = client

        self._access_token: str | None = None
        self._expires_at: float = 0.0

        self._lock = Lock()

    def get_access_token(self) -> str:

        with self._lock:

            if (
                self._access_token is not None
                and monotonic() < self._expires_at
            ):
                return self._access_token

            return self._request_access_token()

    def _request_access_token(self) -> str:

        token_url = (
            f"{self.settings.base_url.rstrip('/')}"
            "/connect/oauth2/token"
        )

        requested_at = monotonic()

        try:
            response = self.client.post(
                token_url,
                auth=(
                    self.settings.client_id,
                    self.settings.client_secret.get_secret_value(),
                ),
                data={
                    "grant_type": "client_credentials",
                    "scope": "product.compact",
                },
                headers={
                    "Accept": "application/json",
                },
                timeout=self.settings.timeout_seconds,
            )

            response.raise_for_status()

        except httpx.HTTPStatusError as exc:
            raise KrogerAuthenticationError(
                f"Kroger authentication failed: "
                f"HTTP {exc.response.status_code}"
            ) from None

        except httpx.RequestError:
            raise KrogerAuthenticationError(
                "Unable to connect to Kroger authentication server"
            ) from None

        try:
            payload = response.json()

            access_token = payload["access_token"]
            expires_in = payload["expires_in"]

            if (
                not isinstance(access_token, str)
                or not access_token.strip()
            ):
                raise ValueError("Invalid access token")

            if type(expires_in) is not int or expires_in <= 0:
                raise ValueError("Invalid token expiration")

        except (KeyError, TypeError, ValueError):
            raise KrogerAuthenticationError(
                "Invalid authentication response from Kroger"
            ) from None

        safety_margin = min(30.0, expires_in * 0.1)

        self._access_token = access_token

        self._expires_at = (
            requested_at + expires_in - safety_margin
        )

        return access_token