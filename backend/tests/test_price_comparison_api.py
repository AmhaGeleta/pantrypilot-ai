from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import Mock

import pytest

from fastapi.testclient import TestClient

from backend.main import app

from backend.dependencies.retailers import (
    get_price_comparison_service,
)

from backend.integrations.retailers.base import (
    RetailerProviderError,
)

from backend.integrations.retailers.auth import (
    KrogerAuthenticationError,
)

from backend.integrations.retailers.models import (
    RetailerLocation,
    RetailerProduct,
    RetailerOffer,
)

from backend.services.price_comparison import (
    PriceComparisonService,
    ProductComparisonResult,
    OfferRetrievalFailure,
    compare_offers,
)


ENDPOINT = "/api/v1/price-comparisons"


@pytest.fixture
def comparison_service():

    return Mock(spec=PriceComparisonService)


@pytest.fixture
def api_client(comparison_service):

    def override_service():
        return comparison_service

    previous_override = app.dependency_overrides.get(
        get_price_comparison_service
    )

    app.dependency_overrides[
        get_price_comparison_service
    ] = override_service

    try:
        with TestClient(app) as client:
            yield client

    finally:
        if previous_override is None:
            app.dependency_overrides.pop(
                get_price_comparison_service,
                None,
            )
        else:
            app.dependency_overrides[
                get_price_comparison_service
            ] = previous_override


@pytest.fixture
def query_params():

    return {
        "product_id": "0001111082556",
        "postal_code": "87111",
        "target_unit": "gal",
    }


def make_location(location_id: str) -> RetailerLocation:

    return RetailerLocation(
        retailer="kroger",
        location_id=location_id,
        name=f"Smith's - Store {location_id}",
        postal_code="87111",
        city="Albuquerque",
        state="NM",
    )


def make_offer(location: RetailerLocation) -> RetailerOffer:

    return RetailerOffer(
        product=RetailerProduct(
            retailer="kroger",
            product_id="0001111082556",
            name="Kroger Lactose Free Milk",
            upc="0001111082556",
            brand="Kroger",
            package_size="1/2 gal",
        ),
        location=location,
        regular_price=Decimal("3.69"),
        promotional_price=Decimal("3.29"),
        currency="USD",
        in_stock=None,
        item_id="0001111082556",
        observed_at=datetime(
            2026, 12, 19, tzinfo=timezone.utc
        ),
    )


def test_compare_product_prices_success(
    api_client,
    comparison_service,
    query_params,
):

    location = make_location("100")
    offer = make_offer(location)

    comparison_service.compare_product.return_value = (
        ProductComparisonResult(
            product_id="0001111082556",
            locations=(location,),
            comparison=compare_offers(
                [offer],
                target_unit="gal",
            ),
            retrieval_failures=(),
            locations_without_offers=(),
        )
    )

    response = api_client.get(
        ENDPOINT,
        params=query_params,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["product_id"] == "0001111082556"
    assert len(data["locations"]) == 1

    assert data["comparison"]["target_unit"] == "gallon"
    assert data["comparison"]["currency"] == "USD"

    ranked_offers = data["comparison"]["ranked_offers"]

    assert len(ranked_offers) == 1

    ranked_offer = ranked_offers[0]

    assert ranked_offer["offer"]["product"]["upc"] == (
        "0001111082556"
    )

    assert ranked_offer["offer"]["regular_price"] == "3.69"
    assert ranked_offer["offer"]["promotional_price"] == "3.29"
    assert ranked_offer["offer"]["in_stock"] is None

    assert ranked_offer["unit_price"]["amount"] == "6.58"
    assert ranked_offer["unit_price"]["unit"] == "gallon"

    assert ranked_offer["unit_price"]["effective_price"] == {
        "amount": "3.29",
        "source": "promotional",
    }

    assert data["retrieval_failures"] == []
    assert data["locations_without_offers"] == []

    comparison_service.compare_product.assert_called_once_with(
        product_id="0001111082556",
        postal_code="87111",
        target_unit="gal",
        radius_miles=10,
        limit=5,
        currency="USD",
        allow_promotional=True,
        allow_unknown_stock=True,
    )


def test_compare_product_prices_partial_failure(
    api_client,
    comparison_service,
    query_params,
):

    location_a = make_location("100")
    location_b = make_location("200")
    location_c = make_location("300")

    offer = make_offer(location_a)

    comparison_service.compare_product.return_value = (
        ProductComparisonResult(
            product_id="0001111082556",
            locations=(
                location_a,
                location_b,
                location_c,
            ),
            comparison=compare_offers(
                [offer],
                target_unit="gal",
            ),
            retrieval_failures=(
                OfferRetrievalFailure(
                    location=location_b,
                    reason="HTTP 503",
                ),
            ),
            locations_without_offers=(location_c,),
        )
    )

    response = api_client.get(
        ENDPOINT,
        params=query_params,
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data["locations"]) == 3
    assert len(data["comparison"]["ranked_offers"]) == 1

    assert len(data["retrieval_failures"]) == 1

    assert data["retrieval_failures"][0]["reason"] == "HTTP 503"

    assert (
        data["retrieval_failures"][0]["location"]["location_id"]
        == "200"
    )

    assert len(data["locations_without_offers"]) == 1

    assert (
        data["locations_without_offers"][0]["location_id"]
        == "300"
    )


def test_compare_product_prices_empty_result(
    api_client,
    comparison_service,
    query_params,
):

    comparison_service.compare_product.return_value = (
        ProductComparisonResult(
            product_id="0001111082556",
            locations=(),
            comparison=compare_offers(
                [],
                target_unit="gal",
            ),
            retrieval_failures=(),
            locations_without_offers=(),
        )
    )

    response = api_client.get(
        ENDPOINT,
        params=query_params,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["locations"] == []
    assert data["comparison"]["ranked_offers"] == []
    assert data["comparison"]["excluded_offers"] == []
    assert data["retrieval_failures"] == []
    assert data["locations_without_offers"] == []


@pytest.mark.parametrize(
    "parameter,value",
    [
        ("product_id", None),
        ("postal_code", None),
        ("target_unit", None),
        ("product_id", "abc123"),
        ("postal_code", "8711"),
        ("radius_miles", 0),
        ("radius_miles", 51),
        ("limit", 0),
        ("limit", 11),
        ("currency", "US"),
        ("allow_promotional", "invalid"),
    ],
    ids=[
        "missing-product-id",
        "missing-postal-code",
        "missing-target-unit",
        "invalid-product-id",
        "invalid-postal-code",
        "zero-radius",
        "radius-limit-exceeded",
        "zero-store-limit",
        "store-limit-exceeded",
        "invalid-currency",
        "invalid-boolean",
    ],
)
def test_compare_product_prices_invalid_parameters(
    api_client,
    comparison_service,
    query_params,
    parameter,
    value,
):

    if value is None:
        query_params.pop(parameter, None)
    else:
        query_params[parameter] = value

    response = api_client.get(
        ENDPOINT,
        params=query_params,
    )

    assert response.status_code == 422

    comparison_service.compare_product.assert_not_called()


@pytest.mark.parametrize(
    "error,expected_status,expected_detail",
    [
        (
            ValueError("Unsupported unit: xyz"),
            422,
            "Unsupported unit: xyz",
        ),
        (
            KrogerAuthenticationError("Authentication failed"),
            502,
            "Retailer authentication failed",
        ),
        (
            RetailerProviderError("HTTP 503"),
            502,
            "Retailer service request failed",
        ),
    ],
    ids=[
        "service-validation-error",
        "retailer-authentication-error",
        "retailer-provider-error",
    ],
)
def test_compare_product_prices_service_error(
    api_client,
    comparison_service,
    query_params,
    error,
    expected_status,
    expected_detail,
):

    comparison_service.compare_product.side_effect = error

    response = api_client.get(
        ENDPOINT,
        params=query_params,
    )

    assert response.status_code == expected_status
    assert response.json()["detail"] == expected_detail
