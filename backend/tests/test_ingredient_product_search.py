
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import Mock

import pytest

from backend.domain.ingredient_product_search import (
    IngredientSearchQuery,
    IngredientProductSearchResult,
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

from backend.services.ingredient_product_search import (
    IngredientProductSearchService,
)

import pytest

from unittest.mock import Mock

from backend.domain.ingredient_product_search import (
    IngredientSearchQuery,
)

from backend.integrations.retailers.base import (
    RetailerProvider,
)

from backend.integrations.retailers.models import (
    RetailerLocation,
)

from backend.services.ingredient_product_search import (
    IngredientProductSearchService,
)


def test_default_search_term():

    query = IngredientSearchQuery(
        ingredient_id=5,
        ingredient_name="Chickpeas",
    )

    assert query.search_term is None


def test_custom_search_term():

    query = IngredientSearchQuery(
        ingredient_id=5,
        ingredient_name="Chickpeas",
        search_term="Garbanzo Beans",
    )

    assert query.search_term == "Garbanzo Beans"


@pytest.mark.parametrize(
    "search_term",
    [
        " Garbanzo Beans ",
        "\tGarbanzo Beans\n",
        "Garbanzo Beans",
    ],
)
def test_search_term_normalization(search_term):

    query = IngredientSearchQuery(
        ingredient_id=5,
        ingredient_name="Chickpeas",
        search_term=search_term,
    )

    assert query.search_term == "Garbanzo Beans"


@pytest.mark.parametrize(
    "search_term",
    ["", " ", "\t", "\n"],
)
def test_blank_search_term(search_term):

    with pytest.raises(
        ValueError,
        match="Search term cannot be blank",
    ):
        IngredientSearchQuery(
            ingredient_id=5,
            ingredient_name="Chickpeas",
            search_term=search_term,
        )


@pytest.mark.parametrize(
    "search_term",
    [123, True, [], {}],
)
def test_invalid_search_term_type(search_term):

    with pytest.raises(
        ValueError,
        match="Search term must be a string",
    ):
        IngredientSearchQuery(
            ingredient_id=5,
            ingredient_name="Chickpeas",
            search_term=search_term,
        )


@pytest.mark.parametrize(
    "ingredient_name, search_term, expected_query",
    [
        ("Chickpeas", None, "Chickpeas"),
        ("Chickpeas", "Garbanzo Beans", "Garbanzo Beans"),
        ("Scallions", "Green Onions", "Green Onions"),
        ("Eggplant", "Aubergine", "Aubergine"),
        ("Milk", "  Whole Milk  ", "Whole Milk"),
    ],
)
def test_service_uses_effective_search_term(
    ingredient_name,
    search_term,
    expected_query,
):

    provider = Mock(spec=RetailerProvider)

    provider.retailer_name = "kroger"

    provider.search_products.return_value = ()

    location = RetailerLocation(
        retailer="kroger",
        location_id="100",
        name="Test Store",
        postal_code="87111",
    )

    query = IngredientSearchQuery(
        ingredient_id=5,
        ingredient_name=ingredient_name,
        search_term=search_term,
    )

    service = IngredientProductSearchService(
        provider=provider,
    )

    result = service.search(
        query=query,
        location=location,
        limit=10,
    )

    provider.search_products.assert_called_once_with(
        query=expected_query,
        location_id="100",
        limit=10,
    )

    assert result.query is query

    assert result.query.ingredient_id == 5

    assert result.query.ingredient_name == ingredient_name

    assert result.offers == ()

    assert result.failure_reason is None

# ============================================================
# FIXTURES
# ============================================================


@pytest.fixture
def query():

    return IngredientSearchQuery(
        ingredient_id=5,
        ingredient_name="Lactose-free 2% Milk",
    )


@pytest.fixture
def location():

    return RetailerLocation(
        retailer="kroger",
        location_id="70600450",
        name="Smith's Sycamore Retail Plaza",
        postal_code="87111",
        latitude=35.1458417,
        longitude=-106.5492129,
    )


@pytest.fixture
def product():

    return RetailerProduct(
        retailer="kroger",
        product_id="0001111082556",
        name="Kroger Lactose Free 2% Reduced Fat Milk",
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
        in_stock=None,
        observed_at=datetime(
            2026, 12, 25,
            tzinfo=timezone.utc,
        ),
    )


@pytest.fixture
def provider(offer):

    mock_provider = Mock(
        spec=RetailerProvider,
    )

    mock_provider.retailer_name = "kroger"

    mock_provider.search_products.return_value = [
        offer,
    ]

    return mock_provider


@pytest.fixture
def service(provider):

    return IngredientProductSearchService(
        provider=provider,
    )


# ============================================================
# INGREDIENT SEARCH QUERY
# ============================================================


def test_create_search_query():

    query = IngredientSearchQuery(
        ingredient_id=5,
        ingredient_name="Milk",
    )

    assert query.ingredient_id == 5
    assert query.ingredient_name == "Milk"


@pytest.mark.parametrize(
    "name,expected",
    [
        ("Milk", "Milk"),
        ("  Milk  ", "Milk"),
        ("\tMilk\n", "Milk"),
        (
            "  Lactose-free 2% Milk  ",
            "Lactose-free 2% Milk",
        ),
    ],
)
def test_search_query_name_normalization(
    name,
    expected,
):

    query = IngredientSearchQuery(
        ingredient_id=5,
        ingredient_name=name,
    )

    assert query.ingredient_name == expected


@pytest.mark.parametrize(
    "ingredient_id",
    [0, -1, -100],
)
def test_invalid_ingredient_id(
    ingredient_id,
):

    with pytest.raises(
        ValueError,
        match="Ingredient ID must be greater than zero",
    ):

        IngredientSearchQuery(
            ingredient_id=ingredient_id,
            ingredient_name="Milk",
        )


@pytest.mark.parametrize(
    "name",
    ["", "   ", "\t", "\n"],
)
def test_blank_ingredient_name(name):

    with pytest.raises(
        ValueError,
        match="Ingredient name cannot be blank",
    ):

        IngredientSearchQuery(
            ingredient_id=5,
            ingredient_name=name,
        )


def test_search_query_is_immutable(query):

    with pytest.raises(FrozenInstanceError):

        query.ingredient_name = "Rice"


def test_search_query_equality():

    first = IngredientSearchQuery(5, "Milk")
    second = IngredientSearchQuery(5, "  Milk  ")

    assert first == second

    assert hash(first) == hash(second)


# ============================================================
# SEARCH RESULT MODEL
# ============================================================


def test_create_search_result(
    query,
    location,
    offer,
):

    result = IngredientProductSearchResult(
        query=query,
        location=location,
        offers=(offer,),
    )

    assert result.query == query
    assert result.location == location
    assert result.offers == (offer,)
    assert result.failure_reason is None


def test_empty_search_result(
    query,
    location,
):

    result = IngredientProductSearchResult(
        query=query,
        location=location,
        offers=(),
    )

    assert result.offers == ()
    assert result.failure_reason is None


def test_failed_search_result(
    query,
    location,
):

    result = IngredientProductSearchResult(
        query=query,
        location=location,
        offers=(),
        failure_reason="HTTP 503",
    )

    assert result.offers == ()
    assert result.failure_reason == "HTTP 503"


def test_search_result_is_immutable(
    query,
    location,
    offer,
):

    result = IngredientProductSearchResult(
        query=query,
        location=location,
        offers=(offer,),
    )

    with pytest.raises(FrozenInstanceError):

        result.offers = ()


# ============================================================
# SERVICE INITIALIZATION AND SEARCH
# ============================================================


def test_service_dependency(
    service,
    provider,
):

    assert service.provider is provider


def test_search_products(
    service,
    provider,
    query,
    location,
    offer,
):

    result = service.search(
        query=query,
        location=location,
    )

    provider.search_products.assert_called_once_with(
        query=query.ingredient_name,
        location_id=location.location_id,
        limit=10,
    )

    assert isinstance(
        result,
        IngredientProductSearchResult,
    )

    assert result.query == query
    assert result.location == location
    assert result.offers == (offer,)
    assert result.failure_reason is None


@pytest.mark.parametrize(
    "limit",
    [1, 5, 10, 20],
)
def test_search_custom_limit(
    service,
    provider,
    query,
    location,
    limit,
):

    service.search(
        query=query,
        location=location,
        limit=limit,
    )

    provider.search_products.assert_called_once_with(
        query=query.ingredient_name,
        location_id=location.location_id,
        limit=limit,
    )


def test_search_multiple_offers(
    service,
    provider,
    query,
    location,
    offer,
):

    second_product = replace(
        offer.product,
        product_id="0004138309010",
        name="Lactaid Lactose Free 2% Milk",
    )

    second_offer = replace(
        offer,
        product=second_product,
        regular_price=Decimal("4.99"),
        promotional_price=None,
    )

    provider.search_products.return_value = [
        offer,
        second_offer,
    ]

    result = service.search(
        query=query,
        location=location,
    )

    assert len(result.offers) == 2

    assert result.offers == (
        offer,
        second_offer,
    )


def test_search_preserves_offer_order(
    service,
    provider,
    query,
    location,
    offer,
):

    second_offer = replace(
        offer,
        product=replace(
            offer.product,
            product_id="200",
        ),
    )

    third_offer = replace(
        offer,
        product=replace(
            offer.product,
            product_id="300",
        ),
    )

    provider.search_products.return_value = [
        third_offer,
        offer,
        second_offer,
    ]

    result = service.search(
        query=query,
        location=location,
    )

    assert result.offers == (
        third_offer,
        offer,
        second_offer,
    )


def test_search_returns_immutable_tuple(
    service,
    query,
    location,
):

    result = service.search(
        query=query,
        location=location,
    )

    assert isinstance(result.offers, tuple)


# ============================================================
# PARAMETER VALIDATION
# ============================================================


@pytest.mark.parametrize(
    "retailer",
    [
        "kroger",
        "KROGER",
        "Kroger",
        "  Kroger  ",
    ],
)
def test_location_retailer_normalization(
    service,
    provider,
    query,
    location,
    retailer,
):

    normalized_location = replace(
        location,
        retailer=retailer,
    )

    result = service.search(
        query=query,
        location=normalized_location,
    )

    assert result.failure_reason is None

    provider.search_products.assert_called_once()


def test_provider_retailer_normalization(
    service,
    provider,
    query,
    location,
):

    provider.retailer_name = "  KROGER  "

    result = service.search(
        query=query,
        location=location,
    )

    assert result.failure_reason is None

    provider.search_products.assert_called_once()


def test_retailer_mismatch(
    service,
    provider,
    query,
    location,
):

    walmart_location = replace(
        location,
        retailer="walmart",
    )

    with pytest.raises(
        ValueError,
        match="Location retailer must match provider retailer",
    ):

        service.search(
            query=query,
            location=walmart_location,
        )

    provider.search_products.assert_not_called()


@pytest.mark.parametrize(
    "limit",
    [0, -1, 21, 100],
)
def test_invalid_search_limit(
    service,
    provider,
    query,
    location,
    limit,
):

    with pytest.raises(
        ValueError,
        match="Search limit must be between 1 and 20",
    ):

        service.search(
            query=query,
            location=location,
            limit=limit,
        )

    provider.search_products.assert_not_called()


@pytest.mark.parametrize(
    "location_id",
    ["", "   ", "\t"],
)
def test_blank_location_id(
    service,
    provider,
    query,
    location,
    location_id,
):

    invalid_location = replace(
        location,
        location_id=location_id,
    )

    with pytest.raises(
        ValueError,
        match="Location ID cannot be blank",
    ):

        service.search(
            query=query,
            location=invalid_location,
        )

    provider.search_products.assert_not_called()


# ============================================================
# EMPTY RESULTS AND MISSING INFORMATION
# ============================================================


def test_search_no_products_found(
    service,
    provider,
    query,
    location,
):

    provider.search_products.return_value = []

    result = service.search(
        query=query,
        location=location,
    )

    assert result.query == query
    assert result.location == location
    assert result.offers == ()
    assert result.failure_reason is None


def test_search_preserves_missing_prices(
    service,
    provider,
    query,
    location,
    offer,
):

    missing_price_offer = replace(
        offer,
        regular_price=None,
        promotional_price=None,
    )

    provider.search_products.return_value = [
        missing_price_offer,
    ]

    result = service.search(
        query=query,
        location=location,
    )

    assert len(result.offers) == 1

    assert result.offers[0].regular_price is None

    assert result.offers[0].promotional_price is None


def test_search_preserves_missing_package_size(
    service,
    provider,
    query,
    location,
    offer,
):

    missing_size_product = replace(
        offer.product,
        package_size=None,
    )

    missing_size_offer = replace(
        offer,
        product=missing_size_product,
    )

    provider.search_products.return_value = [
        missing_size_offer,
    ]

    result = service.search(
        query=query,
        location=location,
    )

    assert len(result.offers) == 1

    assert result.offers[0].product.package_size is None


def test_search_preserves_unknown_stock(
    service,
    query,
    location,
):

    result = service.search(
        query=query,
        location=location,
    )

    assert result.offers[0].in_stock is None


# ============================================================
# ERROR HANDLING
# ============================================================


@pytest.mark.parametrize(
    "message",
    [
        "HTTP 401",
        "HTTP 429",
        "HTTP 500",
        "HTTP 503",
        "Network request failed",
    ],
)
def test_retailer_search_failure(
    service,
    provider,
    query,
    location,
    message,
):

    provider.search_products.side_effect = (
        RetailerProviderError(message)
    )

    result = service.search(
        query=query,
        location=location,
    )

    assert result.query == query
    assert result.location == location
    assert result.offers == ()
    assert result.failure_reason == message


def test_retry_is_not_automatic(
    service,
    provider,
    query,
    location,
):

    provider.search_products.side_effect = (
        RetailerProviderError("HTTP 503")
    )

    result = service.search(
        query=query,
        location=location,
    )

    assert result.failure_reason == "HTTP 503"

    provider.search_products.assert_called_once()


def test_unexpected_error_propagates(
    service,
    provider,
    query,
    location,
):

    provider.search_products.side_effect = (
        RuntimeError("Unexpected programming error")
    )

    with pytest.raises(
        RuntimeError,
        match="Unexpected programming error",
    ):

        service.search(
            query=query,
            location=location,
        )
