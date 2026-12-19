from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from fastapi import Request
from fastapi.testclient import TestClient
from pydantic import BaseModel

import backend.main as main_module
import backend.dependencies.retailers as retailers

from backend.integrations.retailers.base import (
    RetailerProvider,
)

@pytest.fixture
def mocked_dependencies(monkeypatch):

    settings = SimpleNamespace(
        timeout_seconds=15.0,
    )

    client = Mock()

    provider = Mock(spec=RetailerProvider)

    settings_factory = Mock(return_value=settings)
    client_factory = Mock(return_value=client)
    provider_factory = Mock(return_value=provider)

    monkeypatch.setattr(
        retailers,
        "KrogerSettings",
        settings_factory,
    )

    monkeypatch.setattr(
        retailers.httpx,
        "Client",
        client_factory,
    )

    monkeypatch.setattr(
        retailers,
        "KrogerProvider",
        provider_factory,
    )

    return SimpleNamespace(
        settings=settings,
        client=client,
        provider=provider,
        settings_factory=settings_factory,
        client_factory=client_factory,
        provider_factory=provider_factory,
    )

@pytest.fixture
def mocked_dependencies(monkeypatch):

    settings = SimpleNamespace(
        timeout_seconds=15.0,
    )

    client = Mock()

    provider = Mock(spec=RetailerProvider)

    settings_factory = Mock(return_value=settings)
    client_factory = Mock(return_value=client)
    provider_factory = Mock(return_value=provider)

    monkeypatch.setattr(
        retailers,
        "KrogerSettings",
        settings_factory,
    )

    monkeypatch.setattr(
        retailers.httpx,
        "Client",
        client_factory,
    )

    monkeypatch.setattr(
        retailers,
        "KrogerProvider",
        provider_factory,
    )

    return SimpleNamespace(
        settings=settings,
        client=client,
        provider=provider,
        settings_factory=settings_factory,
        client_factory=client_factory,
        provider_factory=provider_factory,
    )

def test_retailer_resources_lazy_initialization(
    mocked_dependencies,
):

    resources = retailers.RetailerResources()

    mocked_dependencies.settings_factory.assert_not_called()
    mocked_dependencies.client_factory.assert_not_called()
    mocked_dependencies.provider_factory.assert_not_called()

    resources.close()

    mocked_dependencies.client.close.assert_not_called()


def test_retailer_resources_reuses_provider(
    mocked_dependencies,
):

    resources = retailers.RetailerResources()

    try:
        first_provider = resources.get_provider()
        second_provider = resources.get_provider()

        assert first_provider is second_provider

        assert first_provider is mocked_dependencies.provider

        mocked_dependencies.settings_factory.assert_called_once_with()

        mocked_dependencies.client_factory.assert_called_once_with(
            timeout=15.0,
        )

        mocked_dependencies.provider_factory.assert_called_once_with(
            settings=mocked_dependencies.settings,
            client=mocked_dependencies.client,
        )

    finally:
        resources.close()

def test_retailer_resources_close(
    mocked_dependencies,
):

    resources = retailers.RetailerResources()

    resources.get_provider()

    resources.close()

    mocked_dependencies.client.close.assert_called_once_with()

    # Calling close again must be safe.
    resources.close()

    mocked_dependencies.client.close.assert_called_once_with()


def test_retailer_resources_reinitializes_after_close(
    mocked_dependencies,
):

    resources = retailers.RetailerResources()

    resources.get_provider()
    resources.close()

    try:
        resources.get_provider()

        assert mocked_dependencies.client_factory.call_count == 2

        assert mocked_dependencies.provider_factory.call_count == 2

    finally:
        resources.close()


def test_retailer_resources_initialization_failure(
    mocked_dependencies,
):

    mocked_dependencies.provider_factory.side_effect = (
        RuntimeError("Provider initialization failed")
    )

    resources = retailers.RetailerResources()

    with pytest.raises(
        RuntimeError,
        match="Provider initialization failed",
    ):
        resources.get_provider()

    mocked_dependencies.client.close.assert_called_once_with()

    resources.close()

    mocked_dependencies.client.close.assert_called_once_with()


def test_missing_retailer_configuration(monkeypatch):

    class RequiredConfiguration(BaseModel):
        client_id: str

    def invalid_settings():
        return RequiredConfiguration.model_validate({})

    monkeypatch.setattr(
        retailers,
        "KrogerSettings",
        invalid_settings,
    )

    with TestClient(main_module.app) as client:

        response = client.get(
            "/api/v1/price-comparisons",
            params={
                "product_id": "0001111082556",
                "postal_code": "87111",
                "target_unit": "gal",
            },
        )

        assert response.status_code == 503

        assert response.json()["detail"] == (
            "Retailer integration is not configured"
        )

        # Other application endpoints should still work.
        health_response = client.get("/health")

        assert health_response.status_code == 200


def test_application_lifespan_closes_resources(
    monkeypatch,
):

    resources = Mock(
        spec=retailers.RetailerResources
    )

    resources_factory = Mock(
        return_value=resources
    )

    monkeypatch.setattr(
        main_module,
        "RetailerResources",
        resources_factory,
    )

    with TestClient(main_module.app) as client:

        assert (
            main_module.app.state.retailer_resources
            is resources
        )

        resources_factory.assert_called_once_with()

        resources.close.assert_not_called()

        response = client.get("/health")

        assert response.status_code == 200

    resources.close.assert_called_once_with()


def test_get_price_comparison_service(
    mocked_dependencies,
):

    resources = retailers.RetailerResources()

    request = Mock(spec=Request)

    request.app.state.retailer_resources = resources

    try:
        first_service = (
            retailers.get_price_comparison_service(request)
        )

        second_service = (
            retailers.get_price_comparison_service(request)
        )

        assert first_service is not second_service

        assert first_service.provider is second_service.provider

        assert (
            first_service.provider
            is mocked_dependencies.provider
        )

        mocked_dependencies.provider_factory.assert_called_once()

    finally:
        resources.close()
