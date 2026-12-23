from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import Mock

import pytest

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

from backend.integrations.retailers.base import (
    RetailerProvider,
    RetailerProviderError,
)

from backend.integrations.retailers.models import (
    RetailerLocation,
    RetailerProduct,
    RetailerOffer,
)

from backend.services.basket_optimization import (
    BasketOptimizationService,
    BasketOptimizationResult,
    RetailerDiscoveryResult,
    StoreOfferRetrievalResult,
)


# =========================================================
# TEST HELPERS
# =========================================================


def make_location(
    location_id="100",
    retailer="kroger",
    name="Test Store",
    latitude=0.0,
    longitude=0.01,
):

    return RetailerLocation(
        retailer=retailer,
        location_id=location_id,
        name=name,
        postal_code="87111",
        latitude=latitude,
        longitude=longitude,
    )


def make_offer(
    location,
    product_id="001",
    name="Rice",
    package_size="500 g",
    regular_price=Decimal("2.00"),
    promotional_price=None,
    currency="USD",
    in_stock=True,
):

    product = RetailerProduct(
        retailer=location.retailer,
        product_id=product_id,
        name=name,
        package_size=package_size,
    )

    return RetailerOffer(
        product=product,
        location=location,
        observed_at=datetime.now(timezone.utc),
        regular_price=regular_price,
        promotional_price=promotional_price,
        currency=currency,
        in_stock=in_stock,
        item_id=product_id,
    )


def make_provider(
    retailer="kroger",
    locations=(),
    offers=None,
):

    provider = Mock(spec=RetailerProvider)

    provider.retailer_name = retailer

    provider.find_locations.return_value = list(
        locations
    )

    offers = {} if offers is None else offers

    def get_product_offer(
        product_id,
        location_id,
    ):

        result = offers.get(
            (location_id, product_id)
        )

        if isinstance(result, Exception):
            raise result

        return result

    provider.get_product_offer.side_effect = (
        get_product_offer
    )

    return provider


def make_matcher(mappings=None):

    return InMemoryIngredientProductMatcher(
        mappings=[] if mappings is None else mappings
    )


def make_service(
    providers=None,
    mappings=None,
):

    return BasketOptimizationService(
        providers=[] if providers is None else providers,
        matcher=make_matcher(mappings),
    )


def make_requirements():

    return [
        BasketRequirement(
            ingredient_id=1,
            quantity=Decimal("500"),
            unit="gram",
        ),
        BasketRequirement(
            ingredient_id=2,
            quantity=Decimal("1"),
            unit="liter",
        ),
    ]


def make_mappings():

    return [
        IngredientProductMapping(
            1,
            "kroger",
            "001",
        ),
        IngredientProductMapping(
            2,
            "kroger",
            "002",
        ),
    ]


# =========================================================
# FIXTURES
# =========================================================


@pytest.fixture
def origin():

    return GeoPoint(0, 0)


@pytest.fixture
def requirements():

    return make_requirements()


@pytest.fixture
def shopping_scenario():

    near_store = make_location(
        location_id="100",
        name="Near Store",
        longitude=0.01,
    )

    far_store = make_location(
        location_id="200",
        name="Far Store",
        longitude=0.10,
    )

    offers = {
        ("100", "001"): make_offer(
            near_store,
            product_id="001",
            name="Rice",
            package_size="500 g",
            regular_price=Decimal("2.00"),
        ),
        ("100", "002"): make_offer(
            near_store,
            product_id="002",
            name="Milk",
            package_size="1 L",
            regular_price=Decimal("6.00"),
        ),
        ("200", "001"): make_offer(
            far_store,
            product_id="001",
            name="Rice",
            package_size="500 g",
            regular_price=Decimal("5.00"),
        ),
        ("200", "002"): make_offer(
            far_store,
            product_id="002",
            name="Milk",
            package_size="1 L",
            regular_price=Decimal("3.00"),
        ),
    }

    provider = make_provider(
        locations=[near_store, far_store],
        offers=offers,
    )

    service = make_service(
        providers=[provider],
        mappings=make_mappings(),
    )

    return service, provider, near_store, far_store


# =========================================================
# STORE DISCOVERY
# =========================================================


def test_discover_single_retailer():

    location = make_location()

    provider = make_provider(
        locations=[location]
    )

    service = make_service(
        providers=[provider]
    )

    results = service.discover_stores(
        postal_code="87111",
        radius_miles=10,
        limit_per_retailer=5,
    )

    assert len(results) == 1
    assert results[0].retailer == "kroger"
    assert results[0].locations == (location,)
    assert results[0].failure_reason is None

    provider.find_locations.assert_called_once_with(
        postal_code="87111",
        radius_miles=10,
        limit=5,
    )


def test_discover_multiple_retailers():

    kroger_location = make_location(
        retailer="kroger"
    )

    walmart_location = make_location(
        retailer="walmart"
    )

    service = make_service(
        providers=[
            make_provider(
                retailer="kroger",
                locations=[kroger_location],
            ),
            make_provider(
                retailer="walmart",
                locations=[walmart_location],
            ),
        ]
    )

    results = service.discover_stores(
        postal_code="87111"
    )

    assert len(results) == 2

    assert results[0].retailer == "kroger"
    assert results[1].retailer == "walmart"

    assert results[0].locations == (
        kroger_location,
    )

    assert results[1].locations == (
        walmart_location,
    )


def test_discovery_partial_failure():

    failed_provider = make_provider(
        retailer="kroger"
    )

    failed_provider.find_locations.side_effect = (
        RetailerProviderError("Service unavailable")
    )

    location = make_location(
        retailer="walmart"
    )

    successful_provider = make_provider(
        retailer="walmart",
        locations=[location],
    )

    service = make_service(
        providers=[
            failed_provider,
            successful_provider,
        ]
    )

    results = service.discover_stores(
        postal_code="87111"
    )

    assert len(results) == 2

    assert results[0].locations == ()
    assert results[0].failure_reason == (
        "Service unavailable"
    )

    assert results[1].locations == (location,)
    assert results[1].failure_reason is None


def test_discovery_no_locations():

    provider = make_provider()

    service = make_service(
        providers=[provider]
    )

    results = service.discover_stores(
        postal_code="87111"
    )

    assert len(results) == 1
    assert results[0].locations == ()
    assert results[0].failure_reason is None


def test_discovery_no_providers():

    service = make_service()

    assert service.discover_stores(
        postal_code="87111"
    ) == ()


def test_discovery_unexpected_error():

    provider = make_provider()

    provider.find_locations.side_effect = (
        RuntimeError("Unexpected error")
    )

    service = make_service(
        providers=[provider]
    )

    with pytest.raises(RuntimeError):

        service.discover_stores(
            postal_code="87111"
        )


@pytest.mark.parametrize(
    "postal_code",
    [
        "",
        "1234",
        "123456",
        "abcde",
        "１２３４５",
    ],
)
def test_discovery_invalid_postal_code(
    postal_code,
):

    provider = make_provider()

    service = make_service(
        providers=[provider]
    )

    with pytest.raises(ValueError):

        service.discover_stores(
            postal_code=postal_code
        )

    provider.find_locations.assert_not_called()


@pytest.mark.parametrize(
    "radius",
    [0, -1],
)
def test_discovery_invalid_radius(radius):

    service = make_service()

    with pytest.raises(ValueError):

        service.discover_stores(
            postal_code="87111",
            radius_miles=radius,
        )


@pytest.mark.parametrize(
    "limit",
    [0, -1, 11],
)
def test_discovery_invalid_limit(limit):

    service = make_service()

    with pytest.raises(ValueError):

        service.discover_stores(
            postal_code="87111",
            limit_per_retailer=limit,
        )


# =========================================================
# CANDIDATE STORE SELECTION
# =========================================================


def test_collect_unique_locations():

    first = make_location(
        location_id="100"
    )

    second = make_location(
        location_id="200"
    )

    discovery_results = (
        RetailerDiscoveryResult(
            retailer="kroger",
            locations=(first, first, second),
        ),
    )

    service = make_service()

    result = service._collect_unique_locations(
        discovery_results
    )

    assert result == (first, second)


def test_duplicate_retailer_normalization():

    first = make_location(
        retailer="kroger",
        location_id="100",
    )

    duplicate = make_location(
        retailer=" KROGER ",
        location_id="100",
    )

    discovery_results = (
        RetailerDiscoveryResult(
            retailer="kroger",
            locations=(first, duplicate),
        ),
    )

    service = make_service()

    result = service._collect_unique_locations(
        discovery_results
    )

    assert result == (first,)


def test_same_location_id_different_retailers():

    kroger = make_location(
        retailer="kroger",
        location_id="100",
    )

    walmart = make_location(
        retailer="walmart",
        location_id="100",
    )

    discovery_results = (
        RetailerDiscoveryResult(
            retailer="kroger",
            locations=(kroger,),
        ),
        RetailerDiscoveryResult(
            retailer="walmart",
            locations=(walmart,),
        ),
    )

    service = make_service()

    result = service._collect_unique_locations(
        discovery_results
    )

    assert result == (kroger, walmart)


def test_select_nearest_locations(origin):

    near = make_location(
        location_id="100",
        longitude=0.01,
    )

    middle = make_location(
        location_id="200",
        longitude=0.02,
    )

    far = make_location(
        location_id="300",
        longitude=0.03,
    )

    discovery_results = (
        RetailerDiscoveryResult(
            retailer="kroger",
            locations=(far, middle, near),
        ),
    )

    service = make_service()

    result = service.select_candidate_locations(
        discovery_results=discovery_results,
        origin=origin,
        max_locations=2,
    )

    assert result == (near, middle)


def test_candidate_selection_equal_distance(
    origin,
):

    first = make_location(
        location_id="100",
        longitude=0.01,
    )

    second = make_location(
        location_id="200",
        longitude=0.01,
    )

    discovery_results = (
        RetailerDiscoveryResult(
            retailer="kroger",
            locations=(second, first),
        ),
    )

    service = make_service()

    result = service.select_candidate_locations(
        discovery_results=discovery_results,
        origin=origin,
    )

    assert result == (first, second)


def test_candidate_selection_empty(origin):

    service = make_service()

    result = service.select_candidate_locations(
        discovery_results=(),
        origin=origin,
    )

    assert result == ()


def test_candidate_selection_missing_coordinates(
    origin,
):

    unknown = make_location(
        location_id="100",
        latitude=None,
        longitude=None,
    )

    valid = make_location(
        location_id="200",
        longitude=0.01,
    )

    discovery_results = (
        RetailerDiscoveryResult(
            retailer="kroger",
            locations=(unknown, valid),
        ),
    )

    service = make_service()

    result = service.select_candidate_locations(
        discovery_results=discovery_results,
        origin=origin,
    )

    assert result == (valid, unknown)


@pytest.mark.parametrize(
    "latitude,longitude",
    [
        (None, 0),
        (0, None),
        (None, None),
        (100, 0),
        (0, 200),
        (float("nan"), 0),
        (0, float("inf")),
    ],
)
def test_invalid_location_distance(
    origin,
    latitude,
    longitude,
):

    service = make_service()

    location = make_location(
        latitude=latitude,
        longitude=longitude,
    )

    distance = service._get_location_distance(
        origin,
        location,
    )

    assert distance == Decimal("Infinity")


@pytest.mark.parametrize(
    "limit",
    [0, -1, 11],
)
def test_invalid_candidate_limit(
    origin,
    limit,
):

    service = make_service()

    with pytest.raises(ValueError):

        service.select_candidate_locations(
            discovery_results=(),
            origin=origin,
            max_locations=limit,
        )


# =========================================================
# PRODUCT MAPPING
# =========================================================


def test_collect_product_ids(requirements):

    service = make_service(
        mappings=make_mappings()
    )

    result = service._collect_product_ids(
        requirements=requirements,
        retailer="kroger",
    )

    assert result == ("001", "002")


def test_collect_multiple_products_per_ingredient():

    requirements = [
        BasketRequirement(
            1,
            Decimal("500"),
            "gram",
        )
    ]

    service = make_service(
        mappings=[
            IngredientProductMapping(
                1, "kroger", "001"
            ),
            IngredientProductMapping(
                1, "kroger", "002"
            ),
        ]
    )

    result = service._collect_product_ids(
        requirements,
        "kroger",
    )

    assert result == ("001", "002")


def test_collect_product_ids_removes_duplicates(
    requirements,
):

    service = make_service(
        mappings=[
            IngredientProductMapping(
                1, "kroger", "001"
            ),
            IngredientProductMapping(
                2, "kroger", "001"
            ),
            IngredientProductMapping(
                2, "kroger", "002"
            ),
        ]
    )

    result = service._collect_product_ids(
        requirements,
        "kroger",
    )

    assert result == ("001", "002")


def test_collect_unmapped_products(requirements):

    service = make_service()

    result = service._collect_product_ids(
        requirements,
        "kroger",
    )

    assert result == ()


def test_collect_products_by_retailer(
    requirements,
):

    service = make_service(
        mappings=[
            IngredientProductMapping(
                1,
                "kroger",
                "001",
            ),
            IngredientProductMapping(
                1,
                "walmart",
                "900",
            ),
        ]
    )

    assert service._collect_product_ids(
        requirements,
        "kroger",
    ) == ("001",)


# =========================================================
# PRODUCT OFFER RETRIEVAL
# =========================================================


def test_retrieve_store_offers_success(
    shopping_scenario,
    requirements,
):

    service, provider, near, far = (
        shopping_scenario
    )

    result = service.retrieve_store_offers(
        provider=provider,
        location=near,
        requirements=requirements,
    )

    assert isinstance(
        result,
        StoreOfferRetrievalResult,
    )

    assert result.location == near
    assert len(result.offers) == 2
    assert result.retrieval_failures == ()
    assert result.products_without_offers == ()

    assert provider.get_product_offer.call_count == 2


def test_retrieve_store_offers_partial_failure(
    requirements,
):

    location = make_location()

    offer = make_offer(
        location,
        product_id="001",
    )

    provider = make_provider(
        locations=[location],
        offers={
            ("100", "001"): offer,
            ("100", "002"): RetailerProviderError(
                "HTTP 503"
            ),
        },
    )

    service = make_service(
        providers=[provider],
        mappings=make_mappings(),
    )

    result = service.retrieve_store_offers(
        provider=provider,
        location=location,
        requirements=requirements,
    )

    assert result.offers == (offer,)

    assert len(result.retrieval_failures) == 1

    failure = result.retrieval_failures[0]

    assert failure.product_id == "002"
    assert failure.reason == "HTTP 503"

    assert result.products_without_offers == ()


def test_retrieve_product_without_offer(
    requirements,
):

    location = make_location()

    provider = make_provider(
        locations=[location]
    )

    service = make_service(
        providers=[provider],
        mappings=make_mappings(),
    )

    result = service.retrieve_store_offers(
        provider=provider,
        location=location,
        requirements=requirements,
    )

    assert result.offers == ()
    assert result.retrieval_failures == ()

    assert result.products_without_offers == (
        "001",
        "002",
    )


def test_retrieve_offer_without_price():

    location = make_location()

    offer = make_offer(
        location,
        regular_price=None,
        promotional_price=None,
    )

    provider = make_provider(
        locations=[location],
        offers={
            ("100", "001"): offer
        },
    )

    service = make_service(
        providers=[provider],
        mappings=[
            IngredientProductMapping(
                1,
                "kroger",
                "001",
            )
        ],
    )

    result = service.retrieve_store_offers(
        provider=provider,
        location=location,
        requirements=[
            BasketRequirement(
                1,
                Decimal("500"),
                "gram",
            )
        ],
    )

    assert result.offers == (offer,)
    assert result.retrieval_failures == ()
    assert result.products_without_offers == ()


def test_retrieve_unmapped_ingredient(
    requirements,
):

    location = make_location()

    provider = make_provider(
        locations=[location]
    )

    service = make_service(
        providers=[provider]
    )

    result = service.retrieve_store_offers(
        provider=provider,
        location=location,
        requirements=requirements,
    )

    assert result.offers == ()

    provider.get_product_offer.assert_not_called()


def test_retrieve_provider_retailer_mismatch(
    requirements,
):

    location = make_location(
        retailer="walmart"
    )

    provider = make_provider(
        retailer="kroger"
    )

    service = make_service()

    with pytest.raises(ValueError):

        service.retrieve_store_offers(
            provider=provider,
            location=location,
            requirements=requirements,
        )

    provider.get_product_offer.assert_not_called()


def test_retrieve_unexpected_error(
    requirements,
):

    location = make_location()

    provider = make_provider(
        offers={
            ("100", "001"): RuntimeError(
                "Programming error"
            )
        }
    )

    service = make_service(
        providers=[provider],
        mappings=make_mappings(),
    )

    with pytest.raises(RuntimeError):

        service.retrieve_store_offers(
            provider=provider,
            location=location,
            requirements=requirements,
        )


def test_retrieve_candidate_offers(
    shopping_scenario,
    requirements,
):

    service, provider, near, far = (
        shopping_scenario
    )

    results = service.retrieve_candidate_offers(
        locations=(near, far),
        requirements=requirements,
    )

    assert len(results) == 2
    assert results[0].location == near
    assert results[1].location == far

    assert len(results[0].offers) == 2
    assert len(results[1].offers) == 2

    assert provider.get_product_offer.call_count == 4


def test_retrieve_candidate_offers_missing_provider(
    requirements,
):

    location = make_location(
        retailer="walmart"
    )

    service = make_service(
        providers=[
            make_provider("kroger")
        ]
    )

    with pytest.raises(ValueError):

        service.retrieve_candidate_offers(
            locations=(location,),
            requirements=requirements,
        )


def test_retrieve_candidate_offers_duplicate_provider(
    requirements,
):

    location = make_location()

    service = make_service(
        providers=[
            make_provider("kroger"),
            make_provider(" KROGER "),
        ]
    )

    with pytest.raises(ValueError):

        service.retrieve_candidate_offers(
            locations=(location,),
            requirements=requirements,
        )


def test_retrieve_empty_candidates(requirements):

    service = make_service()

    result = service.retrieve_candidate_offers(
        locations=(),
        requirements=requirements,
    )

    assert result == ()


# =========================================================
# INDIVIDUAL STORE BASKET CALCULATIONS
# =========================================================


def test_calculate_candidate_baskets(
    shopping_scenario,
    requirements,
):

    service, provider, near, far = (
        shopping_scenario
    )

    offer_results = (
        service.retrieve_candidate_offers(
            locations=(near, far),
            requirements=requirements,
        )
    )

    results = service.calculate_candidate_baskets(
        requirements=requirements,
        offer_results=offer_results,
    )

    assert len(results) == 2

    assert all(
        result.is_complete
        for result in results
    )

    assert results[0].total_cost == Decimal("8.00")
    assert results[1].total_cost == Decimal("8.00")

    assert len(results[0].purchases) == 2
    assert len(results[1].purchases) == 2


def test_calculate_partial_candidate_basket(
    requirements,
):

    location = make_location()

    offer = make_offer(
        location,
        product_id="001",
    )

    service = make_service(
        mappings=make_mappings()
    )

    offer_results = (
        StoreOfferRetrievalResult(
            location=location,
            offers=(offer,),
            retrieval_failures=(),
            products_without_offers=("002",),
        ),
    )

    results = service.calculate_candidate_baskets(
        requirements=requirements,
        offer_results=offer_results,
    )

    assert len(results) == 1

    result = results[0]

    assert result.is_complete is False
    assert result.subtotal == Decimal("2.00")
    assert result.total_cost is None
    assert len(result.purchases) == 1
    assert len(result.unfulfilled_items) == 1


@pytest.mark.parametrize(
    "allow_promotional,expected_cost",
    [
        (True, Decimal("1.50")),
        (False, Decimal("2.00")),
    ],
)
def test_calculate_basket_promotion_preference(
    allow_promotional,
    expected_cost,
):

    location = make_location()

    offer = make_offer(
        location,
        regular_price=Decimal("2.00"),
        promotional_price=Decimal("1.50"),
    )

    service = make_service(
        mappings=[
            IngredientProductMapping(
                1,
                "kroger",
                "001",
            )
        ]
    )

    result = service.calculate_candidate_baskets(
        requirements=[
            BasketRequirement(
                1,
                Decimal("500"),
                "gram",
            )
        ],
        offer_results=(
            StoreOfferRetrievalResult(
                location=location,
                offers=(offer,),
                retrieval_failures=(),
                products_without_offers=(),
            ),
        ),
        allow_promotional=allow_promotional,
    )

    assert result[0].total_cost == expected_cost


@pytest.mark.parametrize(
    "allow_unknown_stock,expected_complete",
    [
        (True, True),
        (False, False),
    ],
)
def test_calculate_basket_stock_preference(
    allow_unknown_stock,
    expected_complete,
):

    location = make_location()

    offer = make_offer(
        location,
        in_stock=None,
    )

    service = make_service(
        mappings=[
            IngredientProductMapping(
                1,
                "kroger",
                "001",
            )
        ]
    )

    result = service.calculate_candidate_baskets(
        requirements=[
            BasketRequirement(
                1,
                Decimal("500"),
                "gram",
            )
        ],
        offer_results=(
            StoreOfferRetrievalResult(
                location=location,
                offers=(offer,),
                retrieval_failures=(),
                products_without_offers=(),
            ),
        ),
        allow_unknown_stock=allow_unknown_stock,
    )

    assert result[0].is_complete is (
        expected_complete
    )


# =========================================================
# COMPLETE SERVICE ORCHESTRATION
# =========================================================


def test_optimize_end_to_end(
    shopping_scenario,
    requirements,
    origin,
):

    service, provider, near, far = (
        shopping_scenario
    )

    result = service.optimize(
        requirements=requirements,
        postal_code="87111",
        origin=origin,
        cost_per_mile=Decimal("0"),
        max_stores=2,
    )

    assert isinstance(
        result,
        BasketOptimizationResult,
    )

    assert len(result.discovery_results) == 1
    assert len(result.candidate_locations) == 2
    assert len(result.offer_results) == 2

    assert result.optimization.is_complete

    best = result.optimization.best_plan

    assert best is not None

    assert best.grocery_cost == Decimal("5.00")
    assert best.travel_cost == Decimal("0")
    assert best.total_cost == Decimal("5.00")

    assert best.basket_plan.store_count == 2

    provider.find_locations.assert_called_once()

    assert provider.get_product_offer.call_count == 4


def test_transportation_changes_recommendation(
    shopping_scenario,
    requirements,
    origin,
):

    service, provider, near, far = (
        shopping_scenario
    )

    without_travel = service.optimize(
        requirements=requirements,
        postal_code="87111",
        origin=origin,
        cost_per_mile=Decimal("0"),
        max_stores=2,
    )

    with_travel = service.optimize(
        requirements=requirements,
        postal_code="87111",
        origin=origin,
        cost_per_mile=Decimal("0.50"),
        max_stores=2,
    )

    first = without_travel.optimization.best_plan

    second = with_travel.optimization.best_plan

    assert first is not None
    assert second is not None

    assert first.basket_plan.store_count == 2

    assert second.basket_plan.store_count == 1

    assert second.route.locations == (near,)

    assert first.grocery_cost == Decimal("5.00")

    assert second.grocery_cost == Decimal("8.00")

    assert second.travel_cost > Decimal("0")


def test_optimize_respects_max_stores(
    shopping_scenario,
    requirements,
    origin,
):

    service, provider, near, far = (
        shopping_scenario
    )

    result = service.optimize(
        requirements=requirements,
        postal_code="87111",
        origin=origin,
        cost_per_mile=Decimal("0"),
        max_stores=1,
    )

    best = result.optimization.best_plan

    assert best is not None
    assert best.basket_plan.store_count == 1
    assert best.grocery_cost == Decimal("8.00")


def test_optimize_respects_candidate_limit(
    shopping_scenario,
    requirements,
    origin,
):

    service, provider, near, far = (
        shopping_scenario
    )

    result = service.optimize(
        requirements=requirements,
        postal_code="87111",
        origin=origin,
        cost_per_mile=Decimal("0"),
        max_locations=1,
    )

    assert result.candidate_locations == (near,)

    assert len(result.offer_results) == 1

    assert provider.get_product_offer.call_count == 2


def test_optimize_no_available_stores(
    requirements,
    origin,
):

    provider = make_provider()

    service = make_service(
        providers=[provider],
        mappings=make_mappings(),
    )

    result = service.optimize(
        requirements=requirements,
        postal_code="87111",
        origin=origin,
        cost_per_mile=Decimal("0.50"),
    )

    assert result.candidate_locations == ()
    assert result.offer_results == ()
    assert result.optimization.is_complete is False
    assert result.optimization.best_plan is None

    provider.get_product_offer.assert_not_called()


def test_optimize_missing_product_mappings(
    requirements,
    origin,
):

    location = make_location()

    provider = make_provider(
        locations=[location]
    )

    service = make_service(
        providers=[provider]
    )

    result = service.optimize(
        requirements=requirements,
        postal_code="87111",
        origin=origin,
        cost_per_mile=Decimal("0.50"),
    )

    assert result.optimization.is_complete is False
    assert result.optimization.best_plan is None

    provider.get_product_offer.assert_not_called()


def test_optimize_empty_requirements(
    shopping_scenario,
    origin,
):

    service, provider, near, far = (
        shopping_scenario
    )

    result = service.optimize(
        requirements=[],
        postal_code="87111",
        origin=origin,
        cost_per_mile=Decimal("0.50"),
    )

    assert result.optimization.is_complete

    best = result.optimization.best_plan

    assert best is not None
    assert best.grocery_cost == Decimal("0")
    assert best.travel_cost == Decimal("0")
    assert best.total_cost == Decimal("0")
    assert best.route.locations == ()

    provider.get_product_offer.assert_not_called()


def test_optimize_discovery_failure_preserved(
    requirements,
    origin,
):

    provider = make_provider()

    provider.find_locations.side_effect = (
        RetailerProviderError("HTTP 503")
    )

    service = make_service(
        providers=[provider],
        mappings=make_mappings(),
    )

    result = service.optimize(
        requirements=requirements,
        postal_code="87111",
        origin=origin,
        cost_per_mile=Decimal("0.50"),
    )

    assert len(result.discovery_results) == 1

    assert result.discovery_results[0].failure_reason == (
        "HTTP 503"
    )

    assert result.optimization.best_plan is None


def test_optimize_retrieval_failure_preserved(
    origin,
):

    location = make_location()

    provider = make_provider(
        locations=[location],
        offers={
            ("100", "001"): RetailerProviderError(
                "HTTP 503"
            )
        },
    )

    service = make_service(
        providers=[provider],
        mappings=[
            IngredientProductMapping(
                1,
                "kroger",
                "001",
            )
        ],
    )

    result = service.optimize(
        requirements=[
            BasketRequirement(
                1,
                Decimal("500"),
                "gram",
            )
        ],
        postal_code="87111",
        origin=origin,
        cost_per_mile=Decimal("0.50"),
    )

    assert len(result.offer_results) == 1

    failures = (
        result.offer_results[0].retrieval_failures
    )

    assert len(failures) == 1
    assert failures[0].product_id == "001"
    assert failures[0].reason == "HTTP 503"

    assert result.optimization.best_plan is None


def test_optimize_invalid_coordinates_excluded(
    origin,
):

    location = make_location(
        latitude=None,
        longitude=None,
    )

    provider = make_provider(
        locations=[location],
        offers={
            ("100", "001"): make_offer(
                location
            )
        },
    )

    service = make_service(
        providers=[provider],
        mappings=[
            IngredientProductMapping(
                1,
                "kroger",
                "001",
            )
        ],
    )

    result = service.optimize(
        requirements=[
            BasketRequirement(
                1,
                Decimal("500"),
                "gram",
            )
        ],
        postal_code="87111",
        origin=origin,
        cost_per_mile=Decimal("0.50"),
    )

    assert result.optimization.is_complete is False
    assert result.optimization.best_plan is None

    assert len(
        result.optimization.excluded_plans
    ) == 1


# =========================================================
# INPUT VALIDATION
# =========================================================


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_locations", 0),
        ("max_locations", -1),
        ("max_locations", 11),
        ("max_stores", 0),
        ("max_stores", -1),
        ("max_stores", 4),
        ("cost_per_mile", Decimal("-1")),
        ("cost_per_mile", Decimal("NaN")),
        ("cost_per_mile", Decimal("sNaN")),
        ("cost_per_mile", Decimal("Infinity")),
        ("cost_per_mile", Decimal("-Infinity")),
        ("currency", ""),
        ("currency", "   "),
        ("postal_code", ""),
        ("postal_code", "abcde"),
        ("radius_miles", 0),
        ("limit_per_retailer", 0),
        ("limit_per_retailer", 11),
    ],
)
def test_optimize_invalid_parameters(
    field,
    value,
    requirements,
    origin,
):

    provider = make_provider()

    service = make_service(
        providers=[provider]
    )

    arguments = {
        "requirements": requirements,
        "postal_code": "87111",
        "origin": origin,
        "cost_per_mile": Decimal("0.50"),
    }

    arguments[field] = value

    with pytest.raises(ValueError):

        service.optimize(**arguments)

    provider.find_locations.assert_not_called()
    provider.get_product_offer.assert_not_called()


# =========================================================
# RESULT IMMUTABILITY
# =========================================================


def test_optimization_result_collections_are_immutable(
    shopping_scenario,
    requirements,
    origin,
):

    service, provider, near, far = (
        shopping_scenario
    )

    result = service.optimize(
        requirements=requirements,
        postal_code="87111",
        origin=origin,
        cost_per_mile=Decimal("0"),
    )

    assert isinstance(
        result.discovery_results,
        tuple,
    )

    assert isinstance(
        result.candidate_locations,
        tuple,
    )

    assert isinstance(
        result.offer_results,
        tuple,
    )

    assert isinstance(
        result.optimization.ranked_plans,
        tuple,
    )

    with pytest.raises(AttributeError):

        result.candidate_locations = ()