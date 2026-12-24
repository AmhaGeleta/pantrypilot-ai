from threading import Lock

import httpx

from fastapi import HTTPException, Request, status
from pydantic import ValidationError

from backend.integrations.retailers.base import (
    RetailerProvider,
)

from backend.integrations.retailers.config import (
    KrogerSettings,
)

from backend.integrations.retailers.kroger import (
    KrogerProvider,
)

from backend.services.price_comparison import (
    PriceComparisonService,
)


class RetailerResources:

    def __init__(self):
        self._client: httpx.Client | None = None
        self._provider: RetailerProvider | None = None
        self._lock = Lock()

    def get_provider(self) -> RetailerProvider:

        with self._lock:

            if self._provider is None:

                settings = KrogerSettings()

                client = httpx.Client(
                    timeout=settings.timeout_seconds,
                )

                try:
                    provider = KrogerProvider(
                        settings=settings,
                        client=client,
                    )

                except Exception:
                    client.close()
                    raise

                self._client = client
                self._provider = provider

            return self._provider

    def close(self) -> None:

        with self._lock:

            if self._client is not None:
                self._client.close()

            self._client = None
            self._provider = None


def get_retailer_provider(
    request: Request,
) -> RetailerProvider:

    resources: RetailerResources = (
        request.app.state.retailer_resources
    )

    try:
        return resources.get_provider()

    except ValidationError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Retailer integration is not configured",
        ) from None


def get_price_comparison_service(
    request: Request,
) -> PriceComparisonService:

    provider = get_retailer_provider(
        request
    )

    return PriceComparisonService(
        provider=provider,
    )