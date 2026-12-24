
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import Mock

import pytest

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from backend.main import app

from backend.database.session import get_db

from backend.dependencies.retailers import (
    get_retailer_provider,
)

from backend.domain.basket_cost_calculator import (
    BasketRequirement,
)

from backend.domain.ingredient_product_matcher import (
    IngredientProductMapping,
    InMemoryIngredientProductMatcher,
)

from backend.domain.travel_distance_calculator import (
    GeoPoint,
)

from backend.integrations.retailers.auth import (
    KrogerAuthenticationError,
)

from backend.integrations.retailers.base import (
    RetailerProvider,
    RetailerProviderError,
)

from backend.integrations.retailers.models import (
    RetailerLocation,
    RetailerProduct,
    RetailerOffer,
)

from backend.routers import (
    basket_optimization as router_module,
)

from backend.schemas.basket_optimization import (
    IngredientProductMappingRequest,
)

from backend.services.basket_optimization import (
    BasketOptimizationService,
)

from backend.services.grocery_list import (
    GroceryListNotFoundError,
)

from backend.services.grocery_list_optimization import (
    GroceryListOptimizationService,
)


ENDPOINT = "/api/v1/grocery-lists/2/optimize"


# ============================================================
# FIXTURES
# ============================================================


@pytest.fixture
def request_payload():

    return {
        "postal_code": "87111",
        "latitude": 0.0,
        "longitude": 0.0,
        "cost_per_mile": "0.50",
        "radius_miles": 10,
        "limit_per_retailer": 5,
        "max_locations": 3,
        "max_stores": 2,
        "currency": "USD",
        "allow_promotional": True,
        "allow_unknown_stock": True,
        "product_mappings": [
            {
                "ingredient_id": 5,
                "retailer": "kroger",
                "product_id": "0001111082556",
            },
        ],
    }


@pytest.fixture
def location():

    return RetailerLocation(
        retailer="kroger",
        location_id="100",
        name="Test Store",
        postal_code="87111",
        latitude=0.0,
        longitude=0.01,
    )


@pytest.fixture
def product():

    return RetailerProduct(
        retailer="kroger",
        product_id="0001111082556",
        name="Lactose Free Milk",
        upc="0001111082556",
        brand="Kroger",
        package_size="1/2 gal",
    )


@pytest.fixture
def offer(location, product):

    return RetailerOffer(
        product=product,
        location=location,
        regular_price=Decimal("3.69"),
        promotional_price=Decimal("3.29"),
        currency="USD",
        in_stock=True,
        item_id="0001111082556",
        observed_at=datetime(
            2026, 12, 23,
            tzinfo=timezone.utc,
        ),
    )


@pytest.fixture
def matcher():

    return InMemoryIngredientProductMatcher(
        mappings=[
            IngredientProductMapping(
                ingredient_id=5,
                retailer="kroger",
                product_id="0001111082556",
            ),
        ],
    )


@pytest.fixture
def requirements():

    return [
        BasketRequirement(
            ingredient_id=5,
            quantity=Decimal("1500"),
            unit="milliliter",
        ),
    ]


@pytest.fixture
def provider(location, offer):

    retailer_provider = Mock(
        spec=RetailerProvider,
    )

    retailer_provider.retailer_name = "kroger"

    retailer_provider.find_locations.return_value = [
        location,
    ]

    retailer_provider.get_product_offer.return_value = (
        offer
    )

    return retailer_provider


@pytest.fixture
def db():

    return Mock(spec=Session)


@pytest.fixture
def basket_result(
    provider,
    matcher,
    requirements,
):

    service = BasketOptimizationService(
        providers=[provider],
        matcher=matcher,
    )

    return service.optimize(
        requirements=requirements,
        postal_code="87111",
        origin=GeoPoint(0.0, 0.0),
        cost_per_mile=Decimal("0.50"),
        max_locations=3,
        max_stores=2,
    )


@pytest.fixture
def optimization_service(basket_result):

    service = Mock(
        spec=GroceryListOptimizationService,
    )

    service.optimize_grocery_list.return_value = (
        basket_result
    )

    return service


@pytest.fixture
def service_factory(
    monkeypatch,
    optimization_service,
):

    factory = Mock(
        return_value=optimization_service,
    )

    monkeypatch.setattr(
        router_module,
        "build_grocery_list_optimization_service",
        factory,
    )

    return factory


@pytest.fixture
def client(
    db,
    provider,
    service_factory,
):

    original_overrides = (
        app.dependency_overrides.copy()
    )

    app.dependency_overrides[get_db] = (
        lambda: db
    )

    app.dependency_overrides[
        get_retailer_provider
    ] = lambda: provider

    try:
        with TestClient(app) as test_client:
            yield test_client

    finally:
        app.dependency_overrides.clear()

        app.dependency_overrides.update(
            original_overrides,
        )


# ============================================================
# SUCCESSFUL OPTIMIZATION
# ============================================================


def test_optimize_grocery_list_success(
    client,
    request_payload,
):

    response = client.post(
        ENDPOINT,
        params={"user_id": 2},
        json=request_payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert set(data) == {
        "discovery_results",
        "candidate_locations",
        "offer_results",
        "optimization",
    }

    assert len(data["discovery_results"]) == 1

    assert len(data["candidate_locations"]) == 1

    assert len(data["offer_results"]) == 1

    assert data["optimization"]["is_complete"] is True

    assert len(
        data["optimization"]["ranked_plans"]
    ) == 1

    assert data["optimization"]["excluded_plans"] == []

    assert data["optimization"]["best_plan"] is not None


def test_optimize_grocery_list_costs(
    client,
    request_payload,
):

    response = client.post(
        ENDPOINT,
        params={"user_id": 2},
        json=request_payload,
    )

    assert response.status_code == 200

    best_plan = response.json()[
        "optimization"
    ]["best_plan"]

    grocery_cost = Decimal(
        best_plan["grocery_cost"]
    )

    travel_cost = Decimal(
        best_plan["travel_cost"]
    )

    total_cost = Decimal(
        best_plan["total_cost"]
    )

    distance = Decimal(
        best_plan["route"]["total_distance_miles"]
    )

    assert grocery_cost == Decimal("3.29")

    assert travel_cost > Decimal("0")

    assert travel_cost == distance * Decimal("0.50")

    assert total_cost == grocery_cost + travel_cost

    assert total_cost.quantize(
        Decimal("0.01")
    ) == Decimal("3.98")


def test_optimize_grocery_list_purchase_details(
    client,
    request_payload,
):

    response = client.post(
        ENDPOINT,
        params={"user_id": 2},
        json=request_payload,
    )

    assert response.status_code == 200

    best_plan = response.json()[
        "optimization"
    ]["best_plan"]

    purchases = best_plan[
        "basket_plan"
    ]["purchases"]

    assert len(purchases) == 1

    item = purchases[0]

    assert item["requirement"]["ingredient_id"] == 5

    assert Decimal(
        item["requirement"]["quantity"]
    ) == Decimal("1500")

    assert item["requirement"]["unit"] == (
        "milliliter"
    )

    assert item["offer"]["product"]["product_id"] == (
        "0001111082556"
    )

    purchase = item["purchase"]

    assert purchase["package_count"] == 1

    assert Decimal(
        purchase["purchased_quantity"]
    ) == Decimal("1892.705892")

    assert Decimal(
        purchase["surplus_quantity"]
    ) == Decimal("392.705892")

    assert Decimal(
        purchase["total_cost"]
    ) == Decimal("3.29")

    assert purchase["unit_price"][
        "effective_price"
    ]["source"] == "promotional"


def test_service_factory_receives_dependencies(
    client,
    request_payload,
    service_factory,
    db,
    provider,
):

    response = client.post(
        ENDPOINT,
        params={"user_id": 2},
        json=request_payload,
    )

    assert response.status_code == 200

    service_factory.assert_called_once_with(
        db=db,
        provider=provider,
        product_mappings=[
            IngredientProductMappingRequest(
                ingredient_id=5,
                retailer="kroger",
                product_id="0001111082556",
            ),
        ],
    )


def test_optimize_forwards_request_parameters(
    client,
    request_payload,
    optimization_service,
):

    request_payload.update(
        {
            "radius_miles": 15,
            "limit_per_retailer": 4,
            "max_locations": 4,
            "max_stores": 3,
            "cost_per_mile": "0.75",
            "allow_promotional": False,
            "allow_unknown_stock": False,
        }
    )

    response = client.post(
        ENDPOINT,
        params={"user_id": 7},
        json=request_payload,
    )

    assert response.status_code == 200

    optimization_service.optimize_grocery_list.assert_called_once_with(
        grocery_list_id=2,
        user_id=7,
        postal_code="87111",
        origin=GeoPoint(0.0, 0.0),
        cost_per_mile=Decimal("0.75"),
        radius_miles=15,
        limit_per_retailer=4,
        max_locations=4,
        max_stores=3,
        currency="USD",
        allow_promotional=False,
        allow_unknown_stock=False,
    )


# ============================================================
# NO AVAILABLE SHOPPING PLAN
# ============================================================


def test_optimize_no_available_stores(
    client,
    request_payload,
    optimization_service,
    provider,
    matcher,
    requirements,
):

    provider.find_locations.return_value = []

    service = BasketOptimizationService(
        providers=[provider],
        matcher=matcher,
    )

    result = service.optimize(
        requirements=requirements,
        postal_code="87111",
        origin=GeoPoint(0.0, 0.0),
        cost_per_mile=Decimal("0.50"),
    )

    optimization_service.optimize_grocery_list.return_value = (
        result
    )

    response = client.post(
        ENDPOINT,
        params={"user_id": 2},
        json=request_payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["candidate_locations"] == []

    assert data["offer_results"] == []

    optimization = data["optimization"]

    assert optimization["is_complete"] is False

    assert optimization["best_plan"] is None

    assert optimization["ranked_plans"] == []


def test_optimize_product_without_offer(
    client,
    request_payload,
    optimization_service,
    provider,
    matcher,
    requirements,
):

    provider.get_product_offer.return_value = None

    service = BasketOptimizationService(
        providers=[provider],
        matcher=matcher,
    )

    result = service.optimize(
        requirements=requirements,
        postal_code="87111",
        origin=GeoPoint(0.0, 0.0),
        cost_per_mile=Decimal("0.50"),
    )

    optimization_service.optimize_grocery_list.return_value = (
        result
    )

    response = client.post(
        ENDPOINT,
        params={"user_id": 2},
        json=request_payload,
    )

    assert response.status_code == 200

    data = response.json()

    assert len(data["offer_results"]) == 1

    store_result = data["offer_results"][0]

    assert store_result["offers"] == []

    assert store_result["products_without_offers"] == [
        "0001111082556",
    ]

    assert data["optimization"]["is_complete"] is False

    assert data["optimization"]["best_plan"] is None


def test_optimize_offer_retrieval_failure(
    client,
    request_payload,
    optimization_service,
    provider,
    matcher,
    requirements,
):

    provider.get_product_offer.side_effect = (
        RetailerProviderError("HTTP 503")
    )

    service = BasketOptimizationService(
        providers=[provider],
        matcher=matcher,
    )

    result = service.optimize(
        requirements=requirements,
        postal_code="87111",
        origin=GeoPoint(0.0, 0.0),
        cost_per_mile=Decimal("0.50"),
    )

    optimization_service.optimize_grocery_list.return_value = (
        result
    )

    response = client.post(
        ENDPOINT,
        params={"user_id": 2},
        json=request_payload,
    )

    assert response.status_code == 200

    data = response.json()

    failures = data["offer_results"][0][
        "retrieval_failures"
    ]

    assert len(failures) == 1

    assert failures[0]["product_id"] == (
        "0001111082556"
    )

    assert data["optimization"]["is_complete"] is False


# ============================================================
# PATH AND QUERY PARAMETER VALIDATION
# ============================================================


@pytest.mark.parametrize(
    "grocery_list_id",
    [0, -1, "invalid"],
)
def test_invalid_grocery_list_id(
    client,
    request_payload,
    service_factory,
    grocery_list_id,
):

    response = client.post(
        f"/api/v1/grocery-lists/{grocery_list_id}/optimize",
        params={"user_id": 2},
        json=request_payload,
    )

    assert response.status_code == 422

    service_factory.assert_not_called()


@pytest.mark.parametrize(
    "user_id",
    [0, -1, "invalid"],
)
def test_invalid_user_id(
    client,
    request_payload,
    service_factory,
    user_id,
):

    response = client.post(
        ENDPOINT,
        params={"user_id": user_id},
        json=request_payload,
    )

    assert response.status_code == 422

    service_factory.assert_not_called()


def test_missing_user_id(
    client,
    request_payload,
    service_factory,
):

    response = client.post(
        ENDPOINT,
        json=request_payload,
    )

    assert response.status_code == 422

    service_factory.assert_not_called()


def test_missing_request_body(
    client,
    service_factory,
):

    response = client.post(
        ENDPOINT,
        params={"user_id": 2},
    )

    assert response.status_code == 422

    service_factory.assert_not_called()


# ============================================================
# REQUEST BODY VALIDATION
# ============================================================


@pytest.mark.parametrize(
    "field,value",
    [
        ("postal_code", ""),
        ("postal_code", "8711"),
        ("postal_code", "abcde"),
        ("postal_code", "123456"),
        ("latitude", 91),
        ("latitude", -91),
        ("longitude", 181),
        ("longitude", -181),
        ("latitude", "invalid"),
        ("longitude", "invalid"),
        ("cost_per_mile", "-0.50"),
        ("cost_per_mile", "NaN"),
        ("cost_per_mile", "Infinity"),
        ("cost_per_mile", "invalid"),
        ("radius_miles", 0),
        ("radius_miles", 101),
        ("limit_per_retailer", 0),
        ("limit_per_retailer", 11),
        ("max_locations", 0),
        ("max_locations", 11),
        ("max_stores", 0),
        ("max_stores", 4),
        ("currency", ""),
        ("currency", "US"),
        ("currency", "USDD"),
        ("currency", "123"),
        ("allow_promotional", "invalid"),
        ("allow_unknown_stock", "invalid"),
    ],
)
def test_invalid_request_parameters(
    client,
    request_payload,
    service_factory,
    field,
    value,
):

    request_payload[field] = value

    response = client.post(
        ENDPOINT,
        params={"user_id": 2},
        json=request_payload,
    )

    assert response.status_code == 422

    service_factory.assert_not_called()


@pytest.mark.parametrize(
    "field",
    [
        "postal_code",
        "latitude",
        "longitude",
        "cost_per_mile",
    ],
)
def test_missing_required_field(
    client,
    request_payload,
    service_factory,
    field,
):

    request_payload.pop(field)

    response = client.post(
        ENDPOINT,
        params={"user_id": 2},
        json=request_payload,
    )

    assert response.status_code == 422

    service_factory.assert_not_called()


# ============================================================
# PRODUCT MAPPING VALIDATION
# ============================================================


@pytest.mark.parametrize(
    "mapping",
    [
        {
            "ingredient_id": 0,
            "retailer": "kroger",
            "product_id": "100",
        },
        {
            "ingredient_id": -1,
            "retailer": "kroger",
            "product_id": "100",
        },
        {
            "ingredient_id": 5,
            "retailer": "",
            "product_id": "100",
        },
        {
            "ingredient_id": 5,
            "retailer": "   ",
            "product_id": "100",
        },
        {
            "ingredient_id": 5,
            "retailer": "kroger",
            "product_id": "",
        },
        {
            "ingredient_id": 5,
            "retailer": "kroger",
            "product_id": "   ",
        },
        {
            "retailer": "kroger",
            "product_id": "100",
        },
        {
            "ingredient_id": 5,
            "product_id": "100",
        },
        {
            "ingredient_id": 5,
            "retailer": "kroger",
        },
    ],
)
def test_invalid_product_mapping(
    client,
    request_payload,
    service_factory,
    mapping,
):

    request_payload["product_mappings"] = [
        mapping,
    ]

    response = client.post(
        ENDPOINT,
        params={"user_id": 2},
        json=request_payload,
    )

    assert response.status_code == 422

    service_factory.assert_not_called()


def test_product_mapping_limit(
    client,
    request_payload,
    service_factory,
):

    request_payload["product_mappings"] = [
        {
            "ingredient_id": 5,
            "retailer": "kroger",
            "product_id": str(index),
        }
        for index in range(101)
    ]

    response = client.post(
        ENDPOINT,
        params={"user_id": 2},
        json=request_payload,
    )

    assert response.status_code == 422

    service_factory.assert_not_called()


def test_product_mapping_normalization(
    client,
    request_payload,
    service_factory,
    db,
    provider,
):

    request_payload["product_mappings"] = [
        {
            "ingredient_id": 5,
            "retailer": "  KROGER  ",
            "product_id": "  0001111082556  ",
        }
    ]

    response = client.post(
        ENDPOINT,
        params={"user_id": 2},
        json=request_payload,
    )

    assert response.status_code == 200

    service_factory.assert_called_once_with(
        db=db,
        provider=provider,
        product_mappings=[
            IngredientProductMappingRequest(
                ingredient_id=5,
                retailer="kroger",
                product_id="0001111082556",
            ),
        ],
    )


# ============================================================
# EXCEPTION HANDLING
# ============================================================


def test_grocery_list_not_found(
    client,
    request_payload,
    optimization_service,
):

    optimization_service.optimize_grocery_list.side_effect = (
        GroceryListNotFoundError(
            "Grocery list does not exist"
        )
    )

    response = client.post(
        ENDPOINT,
        params={"user_id": 2},
        json=request_payload,
    )

    assert response.status_code == 404

    assert response.json() == {
        "detail": "Grocery list not found",
    }


def test_grocery_list_ownership_error(
    client,
    request_payload,
    optimization_service,
):

    optimization_service.optimize_grocery_list.side_effect = (
        GroceryListNotFoundError(
            "Grocery list belongs to another user"
        )
    )

    response = client.post(
        ENDPOINT,
        params={"user_id": 99999},
        json=request_payload,
    )

    assert response.status_code == 404

    assert response.json() == {
        "detail": "Grocery list not found",
    }


def test_service_validation_error(
    client,
    request_payload,
    optimization_service,
):

    optimization_service.optimize_grocery_list.side_effect = (
        ValueError("Invalid optimization parameters")
    )

    response = client.post(
        ENDPOINT,
        params={"user_id": 2},
        json=request_payload,
    )

    assert response.status_code == 422

    assert response.json() == {
        "detail": "Invalid optimization parameters",
    }


def test_factory_validation_error(
    client,
    request_payload,
    service_factory,
):

    service_factory.side_effect = ValueError(
        "Invalid product mappings"
    )

    response = client.post(
        ENDPOINT,
        params={"user_id": 2},
        json=request_payload,
    )

    assert response.status_code == 422

    assert response.json() == {
        "detail": "Invalid product mappings",
    }


def test_retailer_authentication_error(
    client,
    request_payload,
    optimization_service,
):

    optimization_service.optimize_grocery_list.side_effect = (
        KrogerAuthenticationError(
            "Internal authentication error"
        )
    )

    response = client.post(
        ENDPOINT,
        params={"user_id": 2},
        json=request_payload,
    )

    assert response.status_code == 502

    assert response.json() == {
        "detail": "Retailer authentication failed",
    }


def test_retailer_provider_error(
    client,
    request_payload,
    optimization_service,
):

    optimization_service.optimize_grocery_list.side_effect = (
        RetailerProviderError(
            "Internal retailer error"
        )
    )

    response = client.post(
        ENDPOINT,
        params={"user_id": 2},
        json=request_payload,
    )

    assert response.status_code == 502

    assert response.json() == {
        "detail": "Retailer service request failed",
    }


def test_unexpected_error_is_not_suppressed(
    client,
    request_payload,
    optimization_service,
):

    optimization_service.optimize_grocery_list.side_effect = (
        RuntimeError("Unexpected programming error")
    )

    with pytest.raises(
        RuntimeError,
        match="Unexpected programming error",
    ):

        client.post(
            ENDPOINT,
            params={"user_id": 2},
            json=request_payload,
        )
