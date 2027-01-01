from dataclasses import replace
from datetime import datetime, UTC
from decimal import Decimal
from unittest.mock import Mock

import pytest

from langgraph.graph.state import CompiledStateGraph

from backend.domain.basket_cost_calculator import (
    BasketRequirement,
)

from backend.domain.ingredient_constraint import (
    IngredientConstraintSet,
)

from backend.domain.ingredient_product_matcher import (
    IngredientProductMatcher,
)

from backend.domain.product_acceptance_policy import (
    ProductAcceptanceBatchResult,
)

from backend.domain.combined_cost_optimizer import (
    CombinedOptimizationResult,
    CombinedShoppingPlan,
)

from backend.domain.travel_distance_calculator import (
    GeoPoint,
)

from backend.integrations.retailers.models import (
    RetailerLocation,
    RetailerProduct,
    RetailerOffer,
)

from backend.services.basket_optimization import (
    BasketOptimizationService,
)


# ============================================================
# Test data
# ============================================================


ORIGIN = GeoPoint(
    latitude=0,
    longitude=0,
)

STORE_A = RetailerLocation(
    retailer="kroger",
    location_id="100",
    name="Nearby Store",
    postal_code="87111",
    latitude=0,
    longitude=0.01,
)

STORE_B = RetailerLocation(
    retailer="kroger",
    location_id="200",
    name="Distant Store",
    postal_code="87111",
    latitude=0,
    longitude=0.10,
)

MILK = BasketRequirement(
    ingredient_id=1,
    quantity=Decimal("2500"),
    unit="milliliter",
)

RICE = BasketRequirement(
    ingredient_id=2,
    quantity=Decimal("750"),
    unit="gram",
)

PRODUCTS = {
    1: {
        "name": "Milk",
        "package_size": "1 L",
    },
    2: {
        "name": "Rice",
        "package_size": "1 kg",
    },
}


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def service():

    return BasketOptimizationService(
        providers=[],
        matcher=Mock(
            spec=IngredientProductMatcher
        ),
    )


@pytest.fixture
def search_graph():

    return Mock(
        spec=CompiledStateGraph
    )


@pytest.fixture
def optimization_inputs(search_graph):

    requirements = [
        MILK,
        RICE,
    ]

    return {
        "requirements": requirements,

        "ingredient_names": {
            1: "Milk",
            2: "Rice",
        },

        "constraint_sets": {
            requirement: IngredientConstraintSet(
                requirement=requirement,
                constraints=(),
                is_confirmed=True,
            )
            for requirement in requirements
        },

        "locations": (
            STORE_A,
            STORE_B,
        ),

        "search_graphs": {
            "kroger": search_graph,
        },

        "origin": ORIGIN,
    }


@pytest.fixture
def prices():

    return {
        STORE_A.location_id: {
            1: "4.00",
            2: "2.00",
        },
        STORE_B.location_id: {
            1: "2.00",
            2: "5.00",
        },
    }


# ============================================================
# Helpers
# ============================================================


def make_offer(
    location,
    ingredient_id,
    price,
):

    product = PRODUCTS[ingredient_id]

    product_id = (
        f"product-{ingredient_id}"
    )

    return RetailerOffer(
        product=RetailerProduct(
            retailer=location.retailer,
            product_id=product_id,
            name=product["name"],
            package_size=product["package_size"],
        ),
        location=location,
        observed_at=datetime(
            2026,
            1,
            1,
            tzinfo=UTC,
        ),
        regular_price=Decimal(price),
        promotional_price=None,
        currency="USD",
        in_stock=True,
        item_id=f"item-{ingredient_id}",
    )


def configure_search_graph(
    search_graph,
    prices,
):

    def invoke(
        state,
        config=None,
    ):

        location = state["location"]

        requirement = state["requirement"]

        store_prices = prices.get(
            location.location_id,
            {},
        )

        price = store_prices.get(
            requirement.ingredient_id
        )

        if price is None:

            return {
                "status": "search_exhausted",
                "acceptance_result": None,
            }

        offer = make_offer(
            location=location,
            ingredient_id=requirement.ingredient_id,
            price=price,
        )

        acceptance_result = Mock(
            spec=ProductAcceptanceBatchResult
        )

        acceptance_result.accepted_offers = (
            offer,
        )

        return {
            "status": "accepted",
            "acceptance_result": acceptance_result,
        }

    search_graph.invoke.side_effect = invoke


# ============================================================
# Complete combined optimization
# ============================================================


def test_complete_agentic_optimization(
    service,
    search_graph,
    optimization_inputs,
    prices,
):

    configure_search_graph(
        search_graph,
        prices,
    )

    result = service.optimize_agentic_baskets(
        **optimization_inputs,
        cost_per_mile=Decimal("0"),
    )

    assert isinstance(
        result,
        CombinedOptimizationResult,
    )

    assert result.is_complete is True

    assert result.best_plan is not None

    assert isinstance(
        result.best_plan,
        CombinedShoppingPlan,
    )

    assert len(result.ranked_plans) > 0

    assert result.excluded_plans == ()

    assert search_graph.invoke.call_count == 4


def test_cheapest_multi_store_plan_without_travel_cost(
    service,
    search_graph,
    optimization_inputs,
    prices,
):

    configure_search_graph(
        search_graph,
        prices,
    )

    result = service.optimize_agentic_baskets(
        **optimization_inputs,
        cost_per_mile=Decimal("0"),
        max_stores=2,
    )

    best_plan = result.best_plan

    assert best_plan is not None

    assert best_plan.basket_plan.store_count == 2

    assert set(
        best_plan.basket_plan.locations
    ) == {
        STORE_A,
        STORE_B,
    }

    assert best_plan.grocery_cost == Decimal("8.00")

    assert best_plan.travel_cost == Decimal("0")

    assert best_plan.total_cost == Decimal("8.00")

    purchases = {
        purchase.requirement.ingredient_id: purchase
        for purchase in best_plan.basket_plan.purchases
    }

    milk_purchase = purchases[MILK.ingredient_id]

    rice_purchase = purchases[RICE.ingredient_id]

    assert milk_purchase.offer.location == STORE_B

    assert milk_purchase.purchase.package_count == 3

    assert milk_purchase.purchase.total_cost == (
        Decimal("6.00")
    )

    assert rice_purchase.offer.location == STORE_A

    assert rice_purchase.purchase.total_cost == (
        Decimal("2.00")
    )


def test_maximum_one_store_selects_cheapest_complete_store(
    service,
    search_graph,
    optimization_inputs,
    prices,
):

    configure_search_graph(
        search_graph,
        prices,
    )

    result = service.optimize_agentic_baskets(
        **optimization_inputs,
        cost_per_mile=Decimal("0"),
        max_stores=1,
    )

    best_plan = result.best_plan

    assert best_plan is not None

    assert best_plan.basket_plan.store_count == 1

    assert best_plan.basket_plan.locations == (
        STORE_B,
    )

    assert best_plan.grocery_cost == Decimal("11.00")

    assert best_plan.total_cost == Decimal("11.00")

    assert all(
        plan.basket_plan.store_count <= 1
        for plan in result.ranked_plans
    )


def test_transportation_changes_optimal_plan(
    service,
    search_graph,
    optimization_inputs,
    prices,
):

    configure_search_graph(
        search_graph,
        prices,
    )

    without_travel_cost = (
        service.optimize_agentic_baskets(
            **optimization_inputs,
            cost_per_mile=Decimal("0"),
            max_stores=2,
        )
    )

    with_travel_cost = (
        service.optimize_agentic_baskets(
            **optimization_inputs,
            cost_per_mile=Decimal("1.00"),
            max_stores=2,
        )
    )

    assert without_travel_cost.best_plan is not None

    assert with_travel_cost.best_plan is not None

    assert (
        without_travel_cost
        .best_plan
        .basket_plan
        .store_count
        == 2
    )

    assert (
        with_travel_cost
        .best_plan
        .basket_plan
        .locations
        == (STORE_A,)
    )

    assert (
        with_travel_cost.best_plan.grocery_cost
        == Decimal("14.00")
    )

    assert (
        with_travel_cost.best_plan.travel_cost
        > Decimal("0")
    )

    assert with_travel_cost.best_plan.total_cost == (
        with_travel_cost.best_plan.grocery_cost
        + with_travel_cost.best_plan.travel_cost
    )


def test_single_candidate_store(
    service,
    search_graph,
    optimization_inputs,
    prices,
):

    configure_search_graph(
        search_graph,
        prices,
    )

    inputs = {
        **optimization_inputs,
        "locations": (STORE_A,),
    }

    result = service.optimize_agentic_baskets(
        **inputs,
        cost_per_mile=Decimal("0"),
    )

    assert result.is_complete is True

    assert result.best_plan is not None

    assert result.best_plan.basket_plan.locations == (
        STORE_A,
    )

    assert result.best_plan.total_cost == Decimal("14.00")

    assert search_graph.invoke.call_count == 2


# ============================================================
# Combined cost and route calculations
# ============================================================


def test_combined_cost_equals_grocery_and_travel_cost(
    service,
    search_graph,
    optimization_inputs,
    prices,
):

    configure_search_graph(
        search_graph,
        prices,
    )

    result = service.optimize_agentic_baskets(
        **optimization_inputs,
        cost_per_mile=Decimal("0.50"),
    )

    assert result.is_complete is True

    for plan in result.ranked_plans:

        assert plan.total_cost == (
            plan.grocery_cost
            + plan.travel_cost
        )

        assert plan.grocery_cost == (
            plan.basket_plan.total_cost
        )

        assert plan.travel_cost == (
            plan.travel_estimate.total_cost
        )

        assert plan.route.total_distance_miles == (
            plan.travel_estimate.distance_miles
        )


def test_plans_are_ranked_by_combined_cost(
    service,
    search_graph,
    optimization_inputs,
    prices,
):

    configure_search_graph(
        search_graph,
        prices,
    )

    result = service.optimize_agentic_baskets(
        **optimization_inputs,
        cost_per_mile=Decimal("0.50"),
    )

    costs = [
        plan.total_cost
        for plan in result.ranked_plans
    ]

    assert len(costs) > 1

    assert costs == sorted(costs)

    assert result.best_plan == (
        result.ranked_plans[0]
    )


def test_route_uses_selected_basket_locations(
    service,
    search_graph,
    optimization_inputs,
    prices,
):

    configure_search_graph(
        search_graph,
        prices,
    )

    result = service.optimize_agentic_baskets(
        **optimization_inputs,
        cost_per_mile=Decimal("0.50"),
    )

    assert result.is_complete is True

    for plan in result.ranked_plans:

        assert set(plan.route.locations) == set(
            plan.basket_plan.locations
        )


@pytest.mark.parametrize(
    "max_stores",
    [
        1,
        2,
        3,
    ],
)
def test_respects_maximum_store_count(
    service,
    search_graph,
    optimization_inputs,
    prices,
    max_stores,
):

    configure_search_graph(
        search_graph,
        prices,
    )

    result = service.optimize_agentic_baskets(
        **optimization_inputs,
        cost_per_mile=Decimal("0"),
        max_stores=max_stores,
    )

    assert result.is_complete is True

    assert all(
        plan.basket_plan.store_count <= max_stores
        for plan in result.ranked_plans
    )


# ============================================================
# Partial and unavailable baskets
# ============================================================


def test_partial_store_baskets_combine_successfully(
    service,
    search_graph,
    optimization_inputs,
):

    prices = {
        STORE_A.location_id: {
            RICE.ingredient_id: "2.00",
        },
        STORE_B.location_id: {
            MILK.ingredient_id: "2.00",
        },
    }

    configure_search_graph(
        search_graph,
        prices,
    )

    result = service.optimize_agentic_baskets(
        **optimization_inputs,
        cost_per_mile=Decimal("0"),
        max_stores=2,
    )

    assert result.is_complete is True

    assert result.best_plan is not None

    assert result.best_plan.basket_plan.store_count == 2

    assert len(
        result.best_plan.basket_plan.purchases
    ) == 2

    assert result.best_plan.grocery_cost == (
        Decimal("8.00")
    )


def test_partial_baskets_cannot_complete_with_one_store(
    service,
    search_graph,
    optimization_inputs,
):

    prices = {
        STORE_A.location_id: {
            RICE.ingredient_id: "2.00",
        },
        STORE_B.location_id: {
            MILK.ingredient_id: "2.00",
        },
    }

    configure_search_graph(
        search_graph,
        prices,
    )

    result = service.optimize_agentic_baskets(
        **optimization_inputs,
        cost_per_mile=Decimal("0"),
        max_stores=1,
    )

    assert result.is_complete is False

    assert result.best_plan is None

    assert result.ranked_plans == ()


def test_unavailable_ingredient_prevents_complete_plan(
    service,
    search_graph,
    optimization_inputs,
):

    prices = {
        STORE_A.location_id: {
            RICE.ingredient_id: "2.00",
        },
        STORE_B.location_id: {
            RICE.ingredient_id: "5.00",
        },
    }

    configure_search_graph(
        search_graph,
        prices,
    )

    result = service.optimize_agentic_baskets(
        **optimization_inputs,
        cost_per_mile=Decimal("0.50"),
    )

    assert result.is_complete is False

    assert result.best_plan is None

    assert result.ranked_plans == ()

    assert MILK in (
        result.basket_result.unavailable_requirements
    )


def test_no_accepted_products(
    service,
    search_graph,
    optimization_inputs,
):

    configure_search_graph(
        search_graph,
        prices={},
    )

    result = service.optimize_agentic_baskets(
        **optimization_inputs,
        cost_per_mile=Decimal("0.50"),
    )

    assert result.is_complete is False

    assert result.best_plan is None

    assert result.ranked_plans == ()

    assert search_graph.invoke.call_count == 4


def test_missing_store_coordinates_excludes_plan(
    service,
    search_graph,
    optimization_inputs,
    prices,
):

    store_without_coordinates = replace(
        STORE_B,
        latitude=None,
        longitude=None,
    )

    inputs = {
        **optimization_inputs,
        "locations": (
            STORE_A,
            store_without_coordinates,
        ),
    }

    configure_search_graph(
        search_graph,
        prices,
    )

    result = service.optimize_agentic_baskets(
        **inputs,
        cost_per_mile=Decimal("0.50"),
    )

    assert result.is_complete is True

    assert result.best_plan is not None

    assert result.best_plan.basket_plan.locations == (
        STORE_A,
    )

    assert len(result.excluded_plans) > 0

    assert any(
        store_without_coordinates
        in excluded.basket_plan.locations
        for excluded in result.excluded_plans
    )


def test_no_valid_route_prevents_combined_plan(
    service,
    search_graph,
    optimization_inputs,
    prices,
):

    store_without_coordinates = replace(
        STORE_A,
        latitude=None,
        longitude=None,
    )

    inputs = {
        **optimization_inputs,
        "locations": (
            store_without_coordinates,
        ),
    }

    configure_search_graph(
        search_graph,
        prices,
    )

    result = service.optimize_agentic_baskets(
        **inputs,
        cost_per_mile=Decimal("0.50"),
    )

    assert result.is_complete is False

    assert result.best_plan is None

    assert result.ranked_plans == ()

    assert len(result.excluded_plans) == 1


# ============================================================
# Input validation
# ============================================================


@pytest.mark.parametrize(
    "max_stores",
    [
        -1,
        0,
        4,
        100,
    ],
)
def test_invalid_maximum_stores(
    service,
    search_graph,
    optimization_inputs,
    max_stores,
):

    with pytest.raises(
        ValueError,
        match="Maximum stores must be between 1 and 3",
    ):

        service.optimize_agentic_baskets(
            **optimization_inputs,
            cost_per_mile=Decimal("0.50"),
            max_stores=max_stores,
        )

    search_graph.invoke.assert_not_called()


@pytest.mark.parametrize(
    "cost_per_mile",
    [
        Decimal("-1"),
        Decimal("-0.01"),
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ],
)
def test_invalid_transportation_cost(
    service,
    search_graph,
    optimization_inputs,
    cost_per_mile,
):

    with pytest.raises(
        ValueError,
        match="Cost per mile must be finite and non-negative",
    ):

        service.optimize_agentic_baskets(
            **optimization_inputs,
            cost_per_mile=cost_per_mile,
        )

    search_graph.invoke.assert_not_called()


@pytest.mark.parametrize(
    "limit",
    [
        0,
        21,
    ],
)
def test_invalid_search_limit(
    service,
    search_graph,
    optimization_inputs,
    limit,
):

    with pytest.raises(
        ValueError,
        match="Search limit must be between 1 and 20",
    ):

        service.optimize_agentic_baskets(
            **optimization_inputs,
            cost_per_mile=Decimal("0.50"),
            limit=limit,
        )

    search_graph.invoke.assert_not_called()


def test_missing_candidate_locations(
    service,
    search_graph,
    optimization_inputs,
):

    inputs = {
        **optimization_inputs,
        "locations": (),
    }

    with pytest.raises(
        ValueError,
        match="At least one location is required",
    ):

        service.optimize_agentic_baskets(
            **inputs,
            cost_per_mile=Decimal("0.50"),
        )

    search_graph.invoke.assert_not_called()


# ============================================================
# Reliability and input preservation
# ============================================================


def test_forwards_custom_search_limit(
    service,
    search_graph,
    optimization_inputs,
    prices,
):

    configure_search_graph(
        search_graph,
        prices,
    )

    result = service.optimize_agentic_baskets(
        **optimization_inputs,
        cost_per_mile=Decimal("0.50"),
        limit=5,
    )

    assert result.is_complete is True

    for call in search_graph.invoke.call_args_list:

        assert call.args[0]["limit"] == 5


def test_unexpected_agent_error_propagates(
    service,
    search_graph,
    optimization_inputs,
):

    search_graph.invoke.side_effect = RuntimeError(
        "Unexpected agent error"
    )

    with pytest.raises(
        RuntimeError,
        match="Unexpected agent error",
    ):

        service.optimize_agentic_baskets(
            **optimization_inputs,
            cost_per_mile=Decimal("0.50"),
        )


def test_preserves_input_requirements(
    service,
    search_graph,
    optimization_inputs,
    prices,
):

    configure_search_graph(
        search_graph,
        prices,
    )

    original_requirements = (
        optimization_inputs["requirements"].copy()
    )

    original_constraints = (
        optimization_inputs["constraint_sets"].copy()
    )

    original_names = (
        optimization_inputs["ingredient_names"].copy()
    )

    original_locations = (
        optimization_inputs["locations"]
    )

    service.optimize_agentic_baskets(
        **optimization_inputs,
        cost_per_mile=Decimal("0.50"),
    )

    assert optimization_inputs["requirements"] == (
        original_requirements
    )

    assert optimization_inputs["constraint_sets"] == (
        original_constraints
    )

    assert optimization_inputs["ingredient_names"] == (
        original_names
    )

    assert optimization_inputs["locations"] == (
        original_locations
    )