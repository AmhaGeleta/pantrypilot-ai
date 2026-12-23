from dataclasses import replace, FrozenInstanceError
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from backend.domain.basket_cost_calculator import (
    BasketRequirement,
    calculate_store_basket,
)

from backend.domain.ingredient_product_matcher import (
    IngredientProductMapping,
    InMemoryIngredientProductMatcher,
)

from backend.domain.multi_store_basket_optimizer import (
    optimize_basket,
)

from backend.domain.combined_cost_optimizer import (
    CombinedShoppingPlan,
    ExcludedShoppingPlan,
    CombinedOptimizationResult,
    optimize_combined_cost,
)

from backend.domain.shopping_route_optimizer import (
    optimize_shopping_route,
)

from backend.domain.travel_cost_calculator import (
    TravelCostEstimate,
)

from backend.domain.travel_distance_calculator import (
    GeoPoint,
)

from backend.integrations.retailers.models import (
    RetailerLocation,
    RetailerProduct,
    RetailerOffer,
)


ORIGIN = GeoPoint(0, 0)

RICE = BasketRequirement(
    1,
    Decimal("750"),
    "gram",
)

MILK = BasketRequirement(
    2,
    Decimal("1.5"),
    "liter",
)

EGGS = BasketRequirement(
    3,
    Decimal("8"),
    "piece",
)

REQUIREMENTS = [RICE, MILK, EGGS]

PRODUCTS = {
    1: ("Rice", "1 kg"),
    2: ("Milk", "1 L"),
    3: ("Eggs", "12 ct"),
}


def make_store_result(
    retailer,
    location_id,
    longitude,
    prices,
    *,
    latitude=0,
    currency="USD",
):

    location = RetailerLocation(
        retailer=retailer,
        location_id=location_id,
        name=retailer,
        postal_code="87111",
        latitude=latitude,
        longitude=longitude,
    )

    matcher = InMemoryIngredientProductMatcher(
        mappings=[
            IngredientProductMapping(
                ingredient_id=ingredient_id,
                retailer=retailer,
                product_id=f"{retailer}-{ingredient_id}",
            )
            for ingredient_id in PRODUCTS
        ]
    )

    offers = []

    for ingredient_id, price in prices.items():

        name, package_size = PRODUCTS[ingredient_id]

        offers.append(
            RetailerOffer(
                product=RetailerProduct(
                    retailer=retailer,
                    product_id=(
                        f"{retailer}-{ingredient_id}"
                    ),
                    name=name,
                    package_size=package_size,
                ),
                location=location,
                observed_at=datetime.now(timezone.utc),
                regular_price=Decimal(price),
                promotional_price=None,
                currency=currency,
                in_stock=True,
            )
        )

    return calculate_store_basket(
        requirements=REQUIREMENTS,
        location=location,
        offers=offers,
        matcher=matcher,
        currency=currency,
    )


@pytest.fixture
def store_results():

    return [
        make_store_result(
            "kroger",
            "100",
            0.01,
            {
                1: "7.00",
                2: "2.50",
                3: "3.60",
            },
        ),
        make_store_result(
            "walmart",
            "200",
            0.05,
            {
                1: "8.00",
                2: "2.00",
                3: "4.20",
            },
        ),
        make_store_result(
            "target",
            "300",
            0.10,
            {
                1: "9.00",
                2: "3.00",
                3: "3.00",
            },
        ),
    ]


@pytest.fixture
def basket_result(store_results):

    return optimize_basket(
        requirements=REQUIREMENTS,
        store_results=store_results,
        max_stores=3,
    )


@pytest.fixture
def combined_plan(basket_result):

    result = optimize_combined_cost(
        basket_result=basket_result,
        origin=ORIGIN,
        cost_per_mile=Decimal("0.50"),
    )

    return result.best_plan


@pytest.mark.parametrize(
    "cost_per_mile,expected_stores,expected_grocery,expected_total",
    [
        ("0", 3, "14.00", "14.00"),
        ("0.10", 2, "14.60", "15.29"),
        ("0.50", 1, "15.60", "16.29"),
    ],
    ids=[
        "free-transportation",
        "low-transportation-cost",
        "high-transportation-cost",
    ],
)
def test_combined_optimization(
    basket_result,
    cost_per_mile,
    expected_stores,
    expected_grocery,
    expected_total,
):

    result = optimize_combined_cost(
        basket_result=basket_result,
        origin=ORIGIN,
        cost_per_mile=Decimal(cost_per_mile),
    )

    assert isinstance(
        result,
        CombinedOptimizationResult,
    )

    assert result.is_complete is True
    assert result.best_plan is not None
    assert len(result.ranked_plans) == 7
    assert result.excluded_plans == ()

    best = result.best_plan

    assert isinstance(best, CombinedShoppingPlan)

    assert best.basket_plan.store_count == (
        expected_stores
    )

    assert best.grocery_cost == Decimal(
        expected_grocery
    )

    assert round(best.total_cost, 2) == Decimal(
        expected_total
    )


def test_combined_cost_calculation(combined_plan):

    assert combined_plan.total_cost == (
        combined_plan.grocery_cost
        + combined_plan.travel_cost
    )


def test_grocery_cost_property(combined_plan):

    assert combined_plan.grocery_cost == (
        combined_plan.basket_plan.total_cost
    )


def test_travel_cost_property(combined_plan):

    assert combined_plan.travel_cost == (
        combined_plan.travel_estimate.total_cost
    )


def test_travel_estimate_matches_route(combined_plan):

    assert (
        combined_plan.travel_estimate.distance_miles
        == combined_plan.route.total_distance_miles
    )


def test_travel_cost_uses_requested_rate(combined_plan):

    assert (
        combined_plan.travel_estimate.cost_per_mile
        == Decimal("0.50")
    )

    expected_cost = (
        combined_plan.route.total_distance_miles
        * Decimal("0.50")
    )

    assert combined_plan.travel_cost == expected_cost


def test_best_plan_is_first_ranked(basket_result):

    result = optimize_combined_cost(
        basket_result,
        ORIGIN,
        Decimal("0.50"),
    )

    assert result.best_plan == result.ranked_plans[0]


def test_ranked_plans_sorted_by_combined_cost(
    basket_result,
):

    result = optimize_combined_cost(
        basket_result,
        ORIGIN,
        Decimal("0.50"),
    )

    costs = [
        plan.total_cost
        for plan in result.ranked_plans
    ]

    assert costs == sorted(costs)


def test_free_travel_preserves_grocery_minimum(
    basket_result,
):

    result = optimize_combined_cost(
        basket_result,
        ORIGIN,
        Decimal("0"),
    )

    assert result.best_plan.grocery_cost == (
        basket_result.best_plan.total_cost
    )

    assert result.best_plan.travel_cost == Decimal("0")


def test_transportation_changes_recommendation(
    basket_result,
):

    free_travel = optimize_combined_cost(
        basket_result,
        ORIGIN,
        Decimal("0"),
    )

    paid_travel = optimize_combined_cost(
        basket_result,
        ORIGIN,
        Decimal("0.50"),
    )

    assert free_travel.best_plan.basket_plan.store_count == 3

    assert paid_travel.best_plan.basket_plan.store_count == 1

    assert paid_travel.best_plan.grocery_cost == (
        Decimal("15.60")
    )


def test_preserves_original_basket_result(
    basket_result,
):

    result = optimize_combined_cost(
        basket_result,
        ORIGIN,
        Decimal("0.50"),
    )

    assert result.basket_result == basket_result


def test_route_preserves_origin(basket_result):

    origin = GeoPoint(0, -0.01)

    result = optimize_combined_cost(
        basket_result,
        origin,
        Decimal("0.50"),
    )

    for plan in result.ranked_plans:
        assert plan.route.origin == origin


def test_every_plan_fulfills_all_requirements(
    basket_result,
):

    result = optimize_combined_cost(
        basket_result,
        ORIGIN,
        Decimal("0.50"),
    )

    for plan in result.ranked_plans:

        purchased_requirements = [
            item.requirement
            for item in plan.basket_plan.purchases
        ]

        assert purchased_requirements == REQUIREMENTS


def test_empty_basket():

    basket = optimize_basket(
        requirements=[],
        store_results=[],
    )

    result = optimize_combined_cost(
        basket,
        ORIGIN,
        Decimal("0.12"),
    )

    assert result.is_complete is True
    assert result.best_plan is not None
    assert len(result.ranked_plans) == 1
    assert result.excluded_plans == ()

    assert result.best_plan.grocery_cost == Decimal("0")
    assert result.best_plan.travel_cost == Decimal("0")
    assert result.best_plan.total_cost == Decimal("0")

    assert result.best_plan.route.locations == ()


def test_no_available_stores():

    basket = optimize_basket(
        requirements=REQUIREMENTS,
        store_results=[],
    )

    result = optimize_combined_cost(
        basket,
        ORIGIN,
        Decimal("0.50"),
    )

    assert result.is_complete is False
    assert result.best_plan is None
    assert result.ranked_plans == ()
    assert result.excluded_plans == ()


def test_incomplete_grocery_basket():

    store = make_store_result(
        "kroger",
        "100",
        0.01,
        {
            1: "7.00",
        },
    )

    basket = optimize_basket(
        REQUIREMENTS,
        [store],
    )

    result = optimize_combined_cost(
        basket,
        ORIGIN,
        Decimal("0.50"),
    )

    assert result.is_complete is False
    assert result.best_plan is None


def test_missing_coordinates_excludes_affected_plans(
    store_results,
):

    invalid_store = make_store_result(
        "target",
        "300",
        None,
        {
            1: "9.00",
            2: "3.00",
            3: "3.00",
        },
    )

    basket = optimize_basket(
        REQUIREMENTS,
        [
            store_results[0],
            store_results[1],
            invalid_store,
        ],
        max_stores=3,
    )

    result = optimize_combined_cost(
        basket,
        ORIGIN,
        Decimal("0.50"),
    )

    assert result.is_complete is True
    assert len(result.ranked_plans) == 3
    assert len(result.excluded_plans) == 4

    for excluded in result.excluded_plans:

        assert isinstance(
            excluded,
            ExcludedShoppingPlan,
        )

        assert "Missing coordinates" in excluded.reason

        assert any(
            location.location_id == "300"
            for location in excluded.basket_plan.locations
        )


def test_all_plans_excluded():

    store = make_store_result(
        "kroger",
        "100",
        None,
        {
            1: "7.00",
            2: "2.50",
            3: "3.60",
        },
    )

    basket = optimize_basket(
        REQUIREMENTS,
        [store],
    )

    result = optimize_combined_cost(
        basket,
        ORIGIN,
        Decimal("0.50"),
    )

    assert basket.is_complete is True
    assert result.is_complete is False
    assert result.best_plan is None
    assert result.ranked_plans == ()
    assert len(result.excluded_plans) == 1


@pytest.mark.parametrize(
    "latitude,longitude",
    [
        (100, 0),
        (0, 200),
        (float("nan"), 0),
    ],
)
def test_invalid_store_coordinates_exclude_plan(
    latitude,
    longitude,
):

    store = make_store_result(
        "kroger",
        "100",
        longitude,
        {
            1: "7.00",
            2: "2.50",
            3: "3.60",
        },
        latitude=latitude,
    )

    basket = optimize_basket(
        REQUIREMENTS,
        [store],
    )

    result = optimize_combined_cost(
        basket,
        ORIGIN,
        Decimal("0.50"),
    )

    assert result.best_plan is None
    assert len(result.excluded_plans) == 1


def test_all_candidate_plans_accounted_for(
    basket_result,
):

    result = optimize_combined_cost(
        basket_result,
        ORIGIN,
        Decimal("0.50"),
    )

    assert (
        len(result.ranked_plans)
        + len(result.excluded_plans)
        == len(basket_result.plans)
    )


@pytest.mark.parametrize(
    "cost_per_mile",
    [
        Decimal("-1"),
        Decimal("-0.01"),
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ],
)
def test_invalid_cost_per_mile(
    basket_result,
    cost_per_mile,
):

    with pytest.raises(
        ValueError,
        match="Cost per mile must be finite and non-negative",
    ):
        optimize_combined_cost(
            basket_result,
            ORIGIN,
            cost_per_mile,
        )


@pytest.mark.parametrize(
    "currency",
    ["", "   "],
)
def test_invalid_result_currency(
    basket_result,
    currency,
):

    invalid_result = replace(
        basket_result,
        currency=currency,
    )

    with pytest.raises(
        ValueError,
        match="Currency cannot be blank",
    ):
        optimize_combined_cost(
            invalid_result,
            ORIGIN,
            Decimal("0.50"),
        )


def test_basket_plan_currency_mismatch(
    basket_result,
):

    invalid_plan = replace(
        basket_result.plans[0],
        currency="EUR",
    )

    invalid_result = replace(
        basket_result,
        plans=(invalid_plan,),
    )

    with pytest.raises(
        ValueError,
        match="Basket plan currency mismatch",
    ):
        optimize_combined_cost(
            invalid_result,
            ORIGIN,
            Decimal("0.50"),
        )


def test_combined_plan_currency_mismatch(
    combined_plan,
):

    invalid_estimate = replace(
        combined_plan.travel_estimate,
        currency="EUR",
    )

    with pytest.raises(
        ValueError,
        match="Basket and travel currencies must match",
    ):
        replace(
            combined_plan,
            travel_estimate=invalid_estimate,
        )


def test_currency_normalization(basket_result):

    normalized_result = replace(
        basket_result,
        currency=" usd ",
    )

    result = optimize_combined_cost(
        normalized_result,
        ORIGIN,
        Decimal("0.50"),
    )

    assert (
        result.best_plan.travel_estimate.currency
        == "USD"
    )


def test_non_usd_currency():

    store = make_store_result(
        "kroger",
        "100",
        0.01,
        {
            1: "7.00",
            2: "2.50",
            3: "3.60",
        },
        currency="EUR",
    )

    basket = optimize_basket(
        REQUIREMENTS,
        [store],
        currency="EUR",
    )

    result = optimize_combined_cost(
        basket,
        ORIGIN,
        Decimal("0.50"),
    )

    assert result.is_complete is True

    assert (
        result.best_plan.travel_estimate.currency
        == "EUR"
    )


def test_route_locations_mismatch(combined_plan):

    invalid_route = replace(
        combined_plan.route,
        locations=(),
    )

    with pytest.raises(
        ValueError,
        match="Basket and route locations must match",
    ):
        replace(
            combined_plan,
            route=invalid_route,
        )


def test_duplicate_route_locations(combined_plan):

    location = combined_plan.route.locations[0]

    invalid_route = replace(
        combined_plan.route,
        locations=(location, location),
    )

    with pytest.raises(
        ValueError,
        match="Basket and route locations must match",
    ):
        replace(
            combined_plan,
            route=invalid_route,
        )


def test_duplicate_basket_locations(combined_plan):

    location = combined_plan.basket_plan.locations[0]

    invalid_basket_plan = replace(
        combined_plan.basket_plan,
        locations=(location, location),
    )

    with pytest.raises(
        ValueError,
        match="Basket and route locations must match",
    ):
        replace(
            combined_plan,
            basket_plan=invalid_basket_plan,
        )


def test_route_and_travel_distance_mismatch(
    combined_plan,
):

    invalid_estimate = replace(
        combined_plan.travel_estimate,
        distance_miles=(
            combined_plan.travel_estimate.distance_miles
            + Decimal("1")
        ),
    )

    with pytest.raises(
        ValueError,
        match="Route and travel estimate distances must match",
    ):
        replace(
            combined_plan,
            travel_estimate=invalid_estimate,
        )


def test_different_store_order_allowed(basket_result):

    basket_plan = basket_result.best_plan

    route = optimize_shopping_route(
        ORIGIN,
        basket_plan.locations,
    )

    reversed_route = replace(
        route,
        locations=tuple(reversed(route.locations)),
    )

    estimate = TravelCostEstimate(
        distance_miles=reversed_route.total_distance_miles,
        cost_per_mile=Decimal("0.50"),
        currency=basket_plan.currency,
    )

    plan = CombinedShoppingPlan(
        basket_plan=basket_plan,
        route=reversed_route,
        travel_estimate=estimate,
    )

    assert len(plan.route.locations) == (
        len(plan.basket_plan.locations)
    )


def test_prefers_fewer_stores_when_costs_equal():

    store_results = [
        make_store_result(
            "kroger",
            "100",
            0.01,
            {
                1: "7.00",
                2: "2.50",
                3: "3.60",
            },
        ),
        make_store_result(
            "target",
            "200",
            0.05,
            {
                1: "7.00",
            },
        ),
        make_store_result(
            "walmart",
            "300",
            0.10,
            {
                2: "2.50",
                3: "3.60",
            },
        ),
    ]

    basket = optimize_basket(
        REQUIREMENTS,
        store_results,
        max_stores=2,
    )

    result = optimize_combined_cost(
        basket,
        ORIGIN,
        Decimal("0"),
    )

    assert result.best_plan.total_cost == Decimal("15.60")
    assert result.best_plan.basket_plan.store_count == 1

    assert any(
        plan.basket_plan.store_count == 2
        and plan.total_cost == Decimal("15.60")
        for plan in result.ranked_plans
    )


def test_prefers_shorter_distance_when_costs_equal():

    prices = {
        1: "7.00",
        2: "2.50",
        3: "3.60",
    }

    stores = [
        make_store_result(
            "kroger",
            "100",
            0.10,
            prices,
        ),
        make_store_result(
            "walmart",
            "200",
            0.01,
            prices,
        ),
    ]

    basket = optimize_basket(
        REQUIREMENTS,
        stores,
        max_stores=1,
    )

    result = optimize_combined_cost(
        basket,
        ORIGIN,
        Decimal("0"),
    )

    assert result.best_plan.route.locations[0].retailer == (
        "walmart"
    )


def test_deterministic_ranking(basket_result):

    original = optimize_combined_cost(
        basket_result,
        ORIGIN,
        Decimal("0.50"),
    )

    reversed_basket_result = replace(
        basket_result,
        plans=tuple(reversed(basket_result.plans)),
    )

    reversed_result = optimize_combined_cost(
        reversed_basket_result,
        ORIGIN,
        Decimal("0.50"),
    )

    assert (
        original.ranked_plans
        == reversed_result.ranked_plans
    )

    assert original.best_plan == reversed_result.best_plan


def test_equal_cost_and_distance_store_tie_breaker():

    prices = {
        1: "7.00",
        2: "2.50",
        3: "3.60",
    }

    stores = [
        make_store_result(
            "walmart",
            "200",
            0.01,
            prices,
        ),
        make_store_result(
            "kroger",
            "100",
            0.01,
            prices,
        ),
    ]

    basket = optimize_basket(
        REQUIREMENTS,
        stores,
        max_stores=1,
    )

    result = optimize_combined_cost(
        basket,
        ORIGIN,
        Decimal("0.50"),
    )

    assert result.best_plan.route.locations[0].retailer == (
        "kroger"
    )


def test_total_cost_retains_decimal_precision(
    combined_plan,
):

    assert isinstance(
        combined_plan.total_cost,
        Decimal,
    )

    assert combined_plan.total_cost == (
        combined_plan.basket_plan.total_cost
        + combined_plan.route.total_distance_miles
        * combined_plan.travel_estimate.cost_per_mile
    )


def test_combined_plan_is_immutable(combined_plan):

    with pytest.raises(FrozenInstanceError):
        combined_plan.route = None


def test_result_collections_are_immutable(
    basket_result,
):

    result = optimize_combined_cost(
        basket_result,
        ORIGIN,
        Decimal("0.50"),
    )

    assert isinstance(result.ranked_plans, tuple)
    assert isinstance(result.excluded_plans, tuple)

    with pytest.raises(FrozenInstanceError):
        result.ranked_plans = ()