import httpx
import pytest

from decimal import Decimal
from datetime import timezone

from backend.integrations.retailers.config import KrogerSettings
from backend.integrations.retailers.kroger import (
    KrogerProvider,
    KrogerAPIError,
)

from backend.integrations.retailers.models import (
    RetailerLocation,
    RetailerProduct,
    RetailerOffer,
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


@pytest.fixture
def location_payload():

    return {
        "locationId": "70600494",
        "name": "Smith's - EUBANK ALBUQUERQUE",
        "chain": "SMITHS",
        "address": {
            "addressLine1": "5850 Eubank Blvd Ne",
            "city": "Albuquerque",
            "state": "NM",
            "zipCode": "87111",
        },
        "geolocation": {
            "latitude": 35.1466933,
            "longitude": -106.5276099,
        },
    }

@pytest.fixture
def product_payload():
    return {
        "productId": "0001111082556",
        "upc": "0001111082556",
        "description": "Kroger Lactose Free 2% Reduced Fat Milk",
        "brand": "Kroger",
        "items": [
            {
                "itemId": "0001111082556",
                "size": "1/2 gal",
                "soldBy": "UNIT",
                "price": {
                    "regular": 3.69,
                    "promo": 3.29,
                },
                "fulfillment": {
                    "curbside": True,
                    "delivery": True,
                    "inStore": True,
                    "shipToHome": False,
                },
            }
        ],
    }


def create_mock_client(location_handler):

    def handler(request: httpx.Request) -> httpx.Response:

        if request.url.path.endswith("/connect/oauth2/token"):

            return httpx.Response(
                200,
                json={
                    "access_token": "test_access_token",
                    "expires_in": 1800,
                },
            )

        return location_handler(request)

    return httpx.Client(
        transport=httpx.MockTransport(handler)
    )


def test_find_locations(
    kroger_settings,
    location_payload,
):

    def handler(request: httpx.Request) -> httpx.Response:

        assert request.method == "GET"

        assert request.url.path == "/v1/locations"

        assert request.headers["Authorization"] == (
            "Bearer test_access_token"
        )

        assert request.url.params["filter.zipCode.near"] == "87111"
        assert request.url.params["filter.radiusInMiles"] == "10"
        assert request.url.params["filter.limit"] == "5"

        return httpx.Response(
            200,
            json={"data": [location_payload]},
        )

    with create_mock_client(handler) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        locations = provider.find_locations(
            postal_code="87111",
            radius_miles=10,
            limit=5,
        )

        assert len(locations) == 1

        assert isinstance(locations[0], RetailerLocation)

        assert locations[0] == RetailerLocation(
            retailer="kroger",
            location_id="70600494",
            name="Smith's - EUBANK ALBUQUERQUE",
            postal_code="87111",
            address="5850 Eubank Blvd Ne",
            city="Albuquerque",
            state="NM",
            latitude=35.1466933,
            longitude=-106.5276099,
        )


def test_find_locations_empty_result(kroger_settings):

    def handler(request: httpx.Request) -> httpx.Response:

        return httpx.Response(
            200,
            json={"data": []},
        )

    with create_mock_client(handler) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        locations = provider.find_locations(
            postal_code="87111",
        )

        assert locations == []


def test_find_multiple_locations(
    kroger_settings,
    location_payload,
):

    second_location = {
        **location_payload,
        "locationId": "70600439",
        "name": "Smith's - Tramway Montgomery",
    }

    def handler(request: httpx.Request) -> httpx.Response:

        return httpx.Response(
            200,
            json={
                "data": [
                    location_payload,
                    second_location,
                ],
            },
        )

    with create_mock_client(handler) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        locations = provider.find_locations(
            postal_code="87111",
        )

        assert len(locations) == 2

        assert locations[0].location_id == "70600494"
        assert locations[1].location_id == "70600439"


@pytest.mark.parametrize(
    "postal_code,radius_miles,limit,error_message",
    [
        ("", 10, 5, "A valid US ZIP code is required"),
        ("8711", 10, 5, "A valid US ZIP code is required"),
        ("abcde", 10, 5, "A valid US ZIP code is required"),
        ("１２３４５", 10, 5, "A valid US ZIP code is required"),
        ("87111", 0, 5, "Radius must be greater than zero"),
        ("87111", -1, 5, "Radius must be greater than zero"),
        ("87111", 10, 0, "Limit must be greater than zero"),
        ("87111", 10, -1, "Limit must be greater than zero"),
    ],
)
def test_find_locations_invalid_parameters(
    kroger_settings,
    postal_code,
    radius_miles,
    limit,
    error_message,
):

    def handler(request: httpx.Request) -> httpx.Response:

        pytest.fail("Invalid input should not trigger an API request")

    transport = httpx.MockTransport(handler)

    with httpx.Client(transport=transport) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        with pytest.raises(ValueError, match=error_message):

            provider.find_locations(
                postal_code=postal_code,
                radius_miles=radius_miles,
                limit=limit,
            )


@pytest.mark.parametrize(
    "status_code",
    [401, 429, 503],
)
def test_find_locations_api_failure(
    kroger_settings,
    status_code,
):

    def handler(request: httpx.Request) -> httpx.Response:

        return httpx.Response(status_code)

    with create_mock_client(handler) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        with pytest.raises(
            KrogerAPIError,
            match=f"HTTP {status_code}",
        ):

            provider.find_locations(
                postal_code="87111",
            )


@pytest.mark.parametrize(
    "payload,error_message",
    [
        (
            [],
            "Invalid response structure from Kroger",
        ),
        (
            {},
            "Invalid locations response from Kroger",
        ),
        (
            {"data": None},
            "Invalid locations response from Kroger",
        ),
        (
            {"data": {}},
            "Invalid locations response from Kroger",
        ),
        (
            {"data": [{}]},
            "Invalid store location data from Kroger",
        ),
    ],
)
def test_find_locations_invalid_response(
    kroger_settings,
    payload,
    error_message,
):

    def handler(request: httpx.Request) -> httpx.Response:

        return httpx.Response(
            200,
            json=payload,
        )

    with create_mock_client(handler) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        with pytest.raises(
            KrogerAPIError,
            match=error_message,
        ):

            provider.find_locations(
                postal_code="87111",
            )


def test_find_locations_network_failure(
    kroger_settings,
):

    def handler(request: httpx.Request) -> httpx.Response:

        raise httpx.ConnectError(
            "Connection failed",
            request=request,
        )

    with create_mock_client(handler) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        with pytest.raises(
            KrogerAPIError,
            match="Unable to connect to Kroger API",
        ):

            provider.find_locations(
                postal_code="87111",
            )


def test_find_locations_invalid_json(
    kroger_settings,
):

    def handler(request: httpx.Request) -> httpx.Response:

        return httpx.Response(
            200,
            content=b"Invalid JSON",
        )

    with create_mock_client(handler) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        with pytest.raises(
            KrogerAPIError,
            match="Invalid JSON response from Kroger",
        ):

            provider.find_locations(
                postal_code="87111",
            )


def test_search_products(
    kroger_settings,
    location_payload,
    product_payload,
):

    def handler(request: httpx.Request) -> httpx.Response:

        assert request.method == "GET"

        assert request.headers["Authorization"] == (
            "Bearer test_access_token"
        )

        if request.url.path == "/v1/locations/70600494":
            return httpx.Response(
                200,
                json={"data": location_payload},
            )

        assert request.url.path == "/v1/products"
        assert request.url.params["filter.term"] == "milk"
        assert request.url.params["filter.locationId"] == "70600494"
        assert request.url.params["filter.limit"] == "5"

        return httpx.Response(
            200,
            json={"data": [product_payload]},
        )

    with create_mock_client(handler) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        offers = provider.search_products(
            query="milk",
            location_id="70600494",
            limit=5,
        )

        assert len(offers) == 1

        offer = offers[0]

        assert isinstance(offer, RetailerOffer)
        assert isinstance(offer.product, RetailerProduct)
        assert isinstance(offer.location, RetailerLocation)

        assert offer.product.retailer == "kroger"
        assert offer.product.product_id == "0001111082556"
        assert offer.product.upc == "0001111082556"

        assert offer.product.name == (
            "Kroger Lactose Free 2% Reduced Fat Milk"
        )

        assert offer.product.brand == "Kroger"
        assert offer.product.package_size == "1/2 gal"

        assert offer.location.location_id == "70600494"

        assert offer.regular_price == Decimal("3.69")
        assert offer.promotional_price == Decimal("3.29")
        assert offer.currency == "USD"
        assert offer.in_stock is None
        assert offer.item_id == "0001111082556"

        assert offer.observed_at.tzinfo == timezone.utc


def test_search_products_empty_result(
    kroger_settings,
    location_payload,
):

    def handler(request: httpx.Request) -> httpx.Response:

        if request.url.path == "/v1/locations/70600494":
            return httpx.Response(
                200,
                json={"data": location_payload},
            )

        assert request.url.path == "/v1/products"

        return httpx.Response(
            200,
            json={"data": []},
        )

    with create_mock_client(handler) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        offers = provider.search_products(
            query="milk",
            location_id="70600494",
        )

        assert offers == []


def test_search_multiple_products(
    kroger_settings,
    location_payload,
    product_payload,
):

    second_product = {
        **product_payload,
        "productId": "0001111042850",
        "upc": "0001111042850",
        "description": "Simple Truth Organic Whole Milk",
        "brand": "Simple Truth Organic",
        "items": [
            {
                "itemId": "0001111042850",
                "size": "1/2 gal",
                "price": {
                    "regular": 3.99,
                    "promo": 3.79,
                },
            }
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:

        if request.url.path == "/v1/locations/70600494":
            return httpx.Response(
                200,
                json={"data": location_payload},
            )

        assert request.url.path == "/v1/products"

        return httpx.Response(
            200,
            json={
                "data": [
                    product_payload,
                    second_product,
                ],
            },
        )

    with create_mock_client(handler) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        offers = provider.search_products(
            query="milk",
            location_id="70600494",
        )

        assert len(offers) == 2

        assert offers[0].product.product_id == "0001111082556"
        assert offers[0].regular_price == Decimal("3.69")

        assert offers[1].product.product_id == "0001111042850"
        assert offers[1].regular_price == Decimal("3.99")
        assert offers[1].promotional_price == Decimal("3.79")


def test_search_product_with_multiple_items(
    kroger_settings,
    location_payload,
    product_payload,
):

    product_payload["items"].append(
        {
            "itemId": "0001111082557",
            "size": "1 gal",
            "price": {
                "regular": 5.99,
                "promo": 5.49,
            },
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:

        if request.url.path == "/v1/locations/70600494":
            return httpx.Response(
                200,
                json={"data": location_payload},
            )

        assert request.url.path == "/v1/products"

        return httpx.Response(
            200,
            json={"data": [product_payload]},
        )

    with create_mock_client(handler) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        offers = provider.search_products(
            query="milk",
            location_id="70600494",
        )

        assert len(offers) == 2

        assert (
            offers[0].product.product_id
            == offers[1].product.product_id
        )

        assert offers[0].item_id == "0001111082556"
        assert offers[0].product.package_size == "1/2 gal"
        assert offers[0].regular_price == Decimal("3.69")

        assert offers[1].item_id == "0001111082557"
        assert offers[1].product.package_size == "1 gal"
        assert offers[1].regular_price == Decimal("5.99")


@pytest.mark.parametrize(
    "price_data,expected_regular,expected_promo",
    [
        (
            {"regular": 3.69},
            Decimal("3.69"),
            None,
        ),
        (
            {"promo": 3.29},
            None,
            Decimal("3.29"),
        ),
        ({}, None, None),
        (None, None, None),
    ],
    ids=[
        "regular-price-only",
        "promotional-price-only",
        "empty-price",
        "missing-price",
    ],
)
def test_search_products_missing_prices(
    kroger_settings,
    location_payload,
    product_payload,
    price_data,
    expected_regular,
    expected_promo,
):
    item = product_payload["items"][0]

    if price_data is None:
        item.pop("price", None)
    else:
        item["price"] = price_data

    def handler(request: httpx.Request) -> httpx.Response:

        if request.url.path == "/v1/locations/70600494":
            return httpx.Response(
                200,
                json={"data": location_payload},
            )

        assert request.url.path == "/v1/products"

        return httpx.Response(
            200,
            json={"data": [product_payload]},
        )

    with create_mock_client(handler) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        offers = provider.search_products(
            query="milk",
            location_id="70600494",
        )

        assert len(offers) == 1
        assert offers[0].regular_price == expected_regular
        assert offers[0].promotional_price == expected_promo


@pytest.mark.parametrize(
    "query,location_id,limit",
    [
        ("", "70600494", 5),
        ("   ", "70600494", 5),
        ("milk", "", 5),
        ("milk", "abc", 5),
        ("milk", "70600494", 0),
        ("milk", "70600494", -1),
    ],
    ids=[
        "empty-query",
        "blank-query",
        "empty-location-id",
        "invalid-location-id",
        "zero-limit",
        "negative-limit",
    ],
)
def test_search_products_invalid_parameters(
    kroger_settings,
    query,
    location_id,
    limit,
):

    def handler(request: httpx.Request) -> httpx.Response:
        pytest.fail("API must not be called for invalid parameters")

    with create_mock_client(handler) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        with pytest.raises(ValueError):
            provider.search_products(
                query=query,
                location_id=location_id,
                limit=limit,
            )


@pytest.mark.parametrize(
    "status_code",
    [401, 403, 429, 500, 503],
)
def test_search_products_api_failure(
    kroger_settings,
    location_payload,
    status_code,
):

    def handler(request: httpx.Request) -> httpx.Response:

        if request.url.path == "/v1/locations/70600494":
            return httpx.Response(
                200,
                json={"data": location_payload},
            )

        assert request.url.path == "/v1/products"

        return httpx.Response(
            status_code,
            json={"error": "API request failed"},
        )

    with create_mock_client(handler) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        with pytest.raises(KrogerAPIError) as exc_info:

            provider.search_products(
                query="milk",
                location_id="70600494",
            )

        assert exc_info.value.status_code == status_code


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {},
        {"data": None},
        {"data": {}},
        {"data": ["invalid-product"]},
        {"data": [{}]},
    ],
    ids=[
        "invalid-response-structure",
        "missing-data",
        "null-data",
        "invalid-data-type",
        "invalid-product-type",
        "missing-product-fields",
    ],
)
def test_search_products_invalid_response(
    kroger_settings,
    location_payload,
    payload,
):

    def handler(request: httpx.Request) -> httpx.Response:

        if request.url.path == "/v1/locations/70600494":
            return httpx.Response(
                200,
                json={"data": location_payload},
            )

        assert request.url.path == "/v1/products"

        return httpx.Response(
            200,
            json=payload,
        )

    with create_mock_client(handler) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        with pytest.raises(KrogerAPIError):

            provider.search_products(
                query="milk",
                location_id="70600494",
            )


def test_search_products_network_failure(
    kroger_settings,
    location_payload,
):

    def handler(request: httpx.Request) -> httpx.Response:

        if request.url.path == "/v1/locations/70600494":
            return httpx.Response(
                200,
                json={"data": location_payload},
            )

        assert request.url.path == "/v1/products"

        raise httpx.ConnectError(
            "Connection failed",
            request=request,
        )

    with create_mock_client(handler) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        with pytest.raises(KrogerAPIError):

            provider.search_products(
                query="milk",
                location_id="70600494",
            )


def test_get_product_offer(
    kroger_settings,
    location_payload,
    product_payload,
):

    def handler(request: httpx.Request) -> httpx.Response:

        assert request.method == "GET"

        assert request.headers["Authorization"] == (
            "Bearer test_access_token"
        )

        if request.url.path == "/v1/locations/70600494":
            return httpx.Response(
                200,
                json={"data": location_payload},
            )

        assert request.url.path == "/v1/products/0001111082556"

        assert request.url.params["filter.locationId"] == "70600494"

        return httpx.Response(
            200,
            json={"data": product_payload},
        )

    with create_mock_client(handler) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        offer = provider.get_product_offer(
            product_id="0001111082556",
            location_id="70600494",
        )

        assert isinstance(offer, RetailerOffer)

        assert offer.product.product_id == "0001111082556"
        assert offer.product.upc == "0001111082556"
        assert offer.product.brand == "Kroger"
        assert offer.product.package_size == "1/2 gal"

        assert offer.location.location_id == "70600494"

        assert offer.regular_price == Decimal("3.69")
        assert offer.promotional_price == Decimal("3.29")
        assert offer.currency == "USD"
        assert offer.in_stock is None
        assert offer.item_id == "0001111082556"

        assert offer.observed_at.tzinfo == timezone.utc


def test_get_product_offer_not_found(
    kroger_settings,
    location_payload,
):

    def handler(request: httpx.Request) -> httpx.Response:

        if request.url.path == "/v1/locations/70600494":
            return httpx.Response(
                200,
                json={"data": location_payload},
            )

        assert request.url.path == "/v1/products/0001111082556"

        return httpx.Response(
            404,
            json={"error": "Product not found"},
        )

    with create_mock_client(handler) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        offer = provider.get_product_offer(
            product_id="0001111082556",
            location_id="70600494",
        )

        assert offer is None


def test_get_product_offer_location_not_found(
    kroger_settings,
):

    def handler(request: httpx.Request) -> httpx.Response:

        assert request.url.path == "/v1/locations/70600494"

        return httpx.Response(
            404,
            json={"error": "Location not found"},
        )

    with create_mock_client(handler) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        with pytest.raises(KrogerAPIError) as exc_info:

            provider.get_product_offer(
                product_id="0001111082556",
                location_id="70600494",
            )

        assert exc_info.value.status_code == 404


@pytest.mark.parametrize(
    "product_id",
    [
        "",
        "   ",
        "abc",
        "123abc",
        "-123",
        "１２３",
    ],
    ids=[
        "empty-id",
        "blank-id",
        "alphabetic-id",
        "alphanumeric-id",
        "negative-id",
        "non-ascii-id",
    ],
)
def test_get_product_offer_invalid_product_id(
    kroger_settings,
    product_id,
):

    def handler(request: httpx.Request) -> httpx.Response:
        pytest.fail("API must not be called for invalid product IDs")

    with create_mock_client(handler) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        with pytest.raises(
            ValueError,
            match="A valid product ID is required",
        ):

            provider.get_product_offer(
                product_id=product_id,
                location_id="70600494",
            )


def test_get_product_offer_missing_prices(
    kroger_settings,
    location_payload,
    product_payload,
):

    product_payload["items"][0].pop("price", None)

    def handler(request: httpx.Request) -> httpx.Response:

        if request.url.path == "/v1/locations/70600494":
            return httpx.Response(
                200,
                json={"data": location_payload},
            )

        return httpx.Response(
            200,
            json={"data": product_payload},
        )

    with create_mock_client(handler) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        offer = provider.get_product_offer(
            product_id="0001111082556",
            location_id="70600494",
        )

        assert offer is not None
        assert offer.regular_price is None
        assert offer.promotional_price is None


def test_get_product_offer_no_items(
    kroger_settings,
    location_payload,
    product_payload,
):

    product_payload["items"] = []

    def handler(request: httpx.Request) -> httpx.Response:

        if request.url.path == "/v1/locations/70600494":
            return httpx.Response(
                200,
                json={"data": location_payload},
            )

        return httpx.Response(
            200,
            json={"data": product_payload},
        )

    with create_mock_client(handler) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        offer = provider.get_product_offer(
            product_id="0001111082556",
            location_id="70600494",
        )

        assert offer is None


def test_get_product_offer_id_mismatch(
    kroger_settings,
    location_payload,
    product_payload,
):

    product_payload["productId"] = "9999999999999"

    def handler(request: httpx.Request) -> httpx.Response:

        if request.url.path == "/v1/locations/70600494":
            return httpx.Response(
                200,
                json={"data": location_payload},
            )

        return httpx.Response(
            200,
            json={"data": product_payload},
        )

    with create_mock_client(handler) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        with pytest.raises(
            KrogerAPIError,
            match="Returned product ID does not match requested product ID",
        ):

            provider.get_product_offer(
                product_id="0001111082556",
                location_id="70600494",
            )


def test_get_product_offer_multiple_offers(
    kroger_settings,
    location_payload,
    product_payload,
):

    product_payload["items"].append(
        {
            "itemId": "0001111082557",
            "size": "1 gal",
            "price": {
                "regular": 5.99,
                "promo": 5.49,
            },
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:

        if request.url.path == "/v1/locations/70600494":
            return httpx.Response(
                200,
                json={"data": location_payload},
            )

        return httpx.Response(
            200,
            json={"data": product_payload},
        )

    with create_mock_client(handler) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        with pytest.raises(
            KrogerAPIError,
            match="Multiple offers returned for this product",
        ):

            provider.get_product_offer(
                product_id="0001111082556",
                location_id="70600494",
            )


@pytest.mark.parametrize(
    "status_code",
    [401, 403, 429, 500, 503],
)
def test_get_product_offer_api_failure(
    kroger_settings,
    location_payload,
    status_code,
):

    def handler(request: httpx.Request) -> httpx.Response:

        if request.url.path == "/v1/locations/70600494":
            return httpx.Response(
                200,
                json={"data": location_payload},
            )

        return httpx.Response(
            status_code,
            json={"error": "API request failed"},
        )

    with create_mock_client(handler) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        with pytest.raises(KrogerAPIError) as exc_info:

            provider.get_product_offer(
                product_id="0001111082556",
                location_id="70600494",
            )

        assert exc_info.value.status_code == status_code



@pytest.mark.parametrize(
    "payload",
    [
        [],
        {},
        {"data": None},
        {"data": []},
        {"data": "invalid-product"},
    ],
)
def test_get_product_offer_invalid_response(
    kroger_settings,
    location_payload,
    payload,
):

    def handler(request: httpx.Request) -> httpx.Response:

        if request.url.path == "/v1/locations/70600494":
            return httpx.Response(
                200,
                json={"data": location_payload},
            )

        return httpx.Response(
            200,
            json=payload,
        )

    with create_mock_client(handler) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        with pytest.raises(KrogerAPIError):

            provider.get_product_offer(
                product_id="0001111082556",
                location_id="70600494",
            )


def test_get_product_offer_network_failure(
    kroger_settings,
    location_payload,
):

    def handler(request: httpx.Request) -> httpx.Response:

        if request.url.path == "/v1/locations/70600494":
            return httpx.Response(
                200,
                json={"data": location_payload},
            )

        raise httpx.ConnectError(
            "Connection failed",
            request=request,
        )

    with create_mock_client(handler) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        with pytest.raises(KrogerAPIError):

            provider.get_product_offer(
                product_id="0001111082556",
                location_id="70600494",
            )


def test_get_product_offer_invalid_json(
    kroger_settings,
    location_payload,
):

    def handler(request: httpx.Request) -> httpx.Response:

        if request.url.path == "/v1/locations/70600494":
            return httpx.Response(
                200,
                json={"data": location_payload},
            )

        return httpx.Response(
            200,
            content=b"Invalid JSON response",
            headers={
                "Content-Type": "application/json",
            },
        )

    with create_mock_client(handler) as client:

        provider = KrogerProvider(
            settings=kroger_settings,
            client=client,
        )

        with pytest.raises(KrogerAPIError):

            provider.get_product_offer(
                product_id="0001111082556",
                location_id="70600494",
            )
