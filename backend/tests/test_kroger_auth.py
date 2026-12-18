import httpx
import pytest

from backend.integrations.retailers.config import KrogerSettings
from backend.integrations.retailers.auth import (
    KrogerTokenManager,
    KrogerAuthenticationError,
)


@pytest.fixture
def kroger_settings():
    return KrogerSettings(
        client_id="test_client_id",
        client_secret="test_client_secret",
        base_url="https://api.kroger.com/v1",
        timeout_seconds=15.0,
        _env_file=None,
    )


def test_get_access_token(kroger_settings):

    def handler(request: httpx.Request) -> httpx.Response:

        assert request.method == "POST"

        assert str(request.url) == (
            "https://api.kroger.com/v1/connect/oauth2/token"
        )

        return httpx.Response(
            200,
            json={
                "access_token": "test_access_token",
                "expires_in": 1800,
                "token_type": "Bearer",
            },
        )

    transport = httpx.MockTransport(handler)

    with httpx.Client(transport=transport) as client:

        manager = KrogerTokenManager(
            settings=kroger_settings,
            client=client,
        )

        token = manager.get_access_token()

        assert token == "test_access_token"


def test_get_access_token_uses_cache(kroger_settings):

    request_count = 0

    def handler(request: httpx.Request) -> httpx.Response:

        nonlocal request_count

        request_count += 1

        return httpx.Response(
            200,
            json={
                "access_token": "cached_token",
                "expires_in": 1800,
            },
        )

    transport = httpx.MockTransport(handler)

    with httpx.Client(transport=transport) as client:

        manager = KrogerTokenManager(
            settings=kroger_settings,
            client=client,
        )

        first_token = manager.get_access_token()
        second_token = manager.get_access_token()

        assert first_token == second_token
        assert first_token == "cached_token"

        assert request_count == 1


def test_get_access_token_authentication_failure(
    kroger_settings,
):

    def handler(request: httpx.Request) -> httpx.Response:

        return httpx.Response(
            401,
            json={
                "error": "invalid_client",
            },
        )

    transport = httpx.MockTransport(handler)

    with httpx.Client(transport=transport) as client:

        manager = KrogerTokenManager(
            settings=kroger_settings,
            client=client,
        )

        with pytest.raises(
            KrogerAuthenticationError,
            match="HTTP 401",
        ):
            manager.get_access_token()


def test_get_access_token_refreshes_expired_token(
    kroger_settings,
    monkeypatch,
):

    current_time = 1000.0
    request_count = 0

    monkeypatch.setattr(
        "backend.integrations.retailers.auth.monotonic",
        lambda: current_time,
    )

    def handler(request: httpx.Request) -> httpx.Response:

        nonlocal request_count

        request_count += 1

        return httpx.Response(
            200,
            json={
                "access_token": f"token_{request_count}",
                "expires_in": 100,
            },
        )

    transport = httpx.MockTransport(handler)

    with httpx.Client(transport=transport) as client:

        manager = KrogerTokenManager(
            settings=kroger_settings,
            client=client,
        )

        first_token = manager.get_access_token()

        assert first_token == "token_1"
        assert request_count == 1

        current_time = 1089.0

        cached_token = manager.get_access_token()

        assert cached_token == "token_1"
        assert request_count == 1

        current_time = 1090.0

        refreshed_token = manager.get_access_token()

        assert refreshed_token == "token_2"
        assert request_count == 2


def test_get_access_token_network_failure(
    kroger_settings,
):

    def handler(request: httpx.Request) -> httpx.Response:

        raise httpx.ConnectError(
            "Connection failed",
            request=request,
        )

    transport = httpx.MockTransport(handler)

    with httpx.Client(transport=transport) as client:

        manager = KrogerTokenManager(
            settings=kroger_settings,
            client=client,
        )

        with pytest.raises(
            KrogerAuthenticationError,
            match="Unable to connect",
        ):
            manager.get_access_token()


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"access_token": "test_token"},
        {"access_token": "", "expires_in": 1800},
        {"access_token": "test_token", "expires_in": 0},
        {"access_token": "test_token", "expires_in": -100},
        {"access_token": "test_token", "expires_in": "invalid"},
        {"access_token": "test_token", "expires_in": True},
        [],
    ],
    ids=[
        "missing-fields",
        "missing-expiration",
        "empty-access-token",
        "zero-expiration",
        "negative-expiration",
        "invalid-expiration-type",
        "boolean-expiration",
        "invalid-response-structure",
    ],
)
def test_get_access_token_invalid_response(
    kroger_settings,
    payload,
):

    def handler(request: httpx.Request) -> httpx.Response:

        return httpx.Response(
            200,
            json=payload,
        )

    transport = httpx.MockTransport(handler)

    with httpx.Client(transport=transport) as client:

        manager = KrogerTokenManager(
            settings=kroger_settings,
            client=client,
        )

        with pytest.raises(
            KrogerAuthenticationError,
            match="Invalid authentication response",
        ):
            manager.get_access_token()