from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock, sentinel

import pytest

from langgraph.graph.state import (
    CompiledStateGraph,
)

from backend.services.grocery_list_optimization import (
    GroceryListOptimizationService,
)

from backend.services.grocery_list import (
    GroceryListService,
)

from backend.services.basket_optimization import (
    BasketOptimizationService,
)

from backend.domain.basket_cost_calculator import (
    BasketRequirement,
)

from backend.domain.ingredient_constraint import (
    IngredientConstraint,
    IngredientConstraintSet,
)

from backend.domain.travel_distance_calculator import (
    GeoPoint,
)

from backend.integrations.retailers.models import (
    RetailerLocation,
)


# ============================================================
# Test data
# ============================================================


ORIGIN = GeoPoint(
    latitude=35.13,
    longitude=-106.52,
)

MILK = BasketRequirement(
    ingredient_id=1,
    quantity=Decimal("2500"),
    unit="milliliter",
)

EGGS = BasketRequirement(
    ingredient_id=2,
    quantity=Decimal("8"),
    unit="piece",
)

LOCATION = RetailerLocation(
    retailer="kroger",
    location_id="100",
    name="Test Store",
    postal_code="87111",
    latitude=35.14,
    longitude=-106.51,
)

OTHER_LOCATION = RetailerLocation(
    retailer="kroger",
    location_id="200",
    name="Other Test Store",
    postal_code="87111",
    latitude=35.15,
    longitude=-106.52,
)


def make_item(
    ingredient_id,
    ingredient_name,
    quantity,
    unit,
):

    return SimpleNamespace(
        ingredient_id=ingredient_id,
        ingredient=SimpleNamespace(
            id=ingredient_id,
            name=ingredient_name,
        ),
        quantity=Decimal(quantity),
        unit=unit,
    )


def make_constraint_set(
    requirement,
    constraints=(),
    is_confirmed=True,
):

    return IngredientConstraintSet(
        requirement=requirement,
        constraints=constraints,
        is_confirmed=is_confirmed,
    )


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def grocery_list():

    return SimpleNamespace(
        id=10,
        user_id=20,
        name="Weekly Groceries",
        items=[
            make_item(
                1,
                "Milk",
                "1",
                "liter",
            ),
            make_item(
                1,
                "Milk",
                "1500",
                "milliliter",
            ),
            make_item(
                2,
                "Eggs",
                "8",
                "piece",
            ),
        ],
    )


@pytest.fixture
def grocery_list_service(grocery_list):

    service = Mock(
        spec=GroceryListService,
    )

    service.get_grocery_list_by_id.return_value = (
        grocery_list
    )

    return service


@pytest.fixture
def basket_optimization_service():

    service = Mock(
        spec=BasketOptimizationService,
    )

    service.discover_stores.return_value = (
        sentinel.discovery_results
    )

    service.select_candidate_locations.return_value = (
        LOCATION,
        OTHER_LOCATION,
    )

    service.optimize_agentic_baskets.return_value = (
        sentinel.agentic_result
    )

    service.optimize.return_value = (
        sentinel.traditional_result
    )

    return service


@pytest.fixture
def service(
    grocery_list_service,
    basket_optimization_service,
):

    return GroceryListOptimizationService(
        grocery_list_service=grocery_list_service,
        basket_optimization_service=(
            basket_optimization_service
        ),
    )


@pytest.fixture
def constraint_sets():

    return {
        MILK: make_constraint_set(MILK),
        EGGS: make_constraint_set(EGGS),
    }


@pytest.fixture
def search_graphs():

    return {
        "kroger": Mock(
            spec=CompiledStateGraph,
        ),
    }


@pytest.fixture
def arguments(
    constraint_sets,
    search_graphs,
):

    return {
        "grocery_list_id": 10,
        "user_id": 20,
        "postal_code": "87111",
        "origin": ORIGIN,
        "cost_per_mile": Decimal("0.50"),
        "constraint_sets": constraint_sets,
        "search_graphs": search_graphs,
    }


def get_optimization_arguments(
    basket_optimization_service,
):

    return (
        basket_optimization_service
        .optimize_agentic_baskets
        .call_args
        .kwargs
    )


def assert_optimization_not_started(
    basket_optimization_service,
):

    basket_optimization_service.discover_stores.assert_not_called()

    basket_optimization_service.select_candidate_locations.assert_not_called()

    basket_optimization_service.optimize_agentic_baskets.assert_not_called()


# ============================================================
# Service dependencies
# ============================================================


def test_service_dependencies(
    service,
    grocery_list_service,
    basket_optimization_service,
):

    assert (
        service.grocery_list_service
        is grocery_list_service
    )

    assert (
        service.basket_optimization_service
        is basket_optimization_service
    )


# ============================================================
# Successful optimization
# ============================================================


def test_successful_agentic_grocery_list_optimization(
    service,
    arguments,
    basket_optimization_service,
):

    result = service.optimize_agentic_grocery_list(
        **arguments
    )

    assert result is sentinel.agentic_result

    basket_optimization_service.optimize_agentic_baskets.assert_called_once()


def test_retrieves_correct_grocery_list(
    service,
    arguments,
    grocery_list_service,
):

    service.optimize_agentic_grocery_list(
        **arguments
    )

    grocery_list_service.get_grocery_list_by_id.assert_called_once_with(
        grocery_list_id=10,
        user_id=20,
    )


def test_aggregates_compatible_requirements(
    service,
    arguments,
    basket_optimization_service,
):

    service.optimize_agentic_grocery_list(
        **arguments
    )

    call_arguments = get_optimization_arguments(
        basket_optimization_service
    )

    requirements = call_arguments["requirements"]

    assert len(requirements) == 2

    assert set(requirements) == {
        MILK,
        EGGS,
    }


def test_extracts_ingredient_names(
    service,
    arguments,
    basket_optimization_service,
):

    service.optimize_agentic_grocery_list(
        **arguments
    )

    call_arguments = get_optimization_arguments(
        basket_optimization_service
    )

    assert call_arguments["ingredient_names"] == {
        1: "Milk",
        2: "Eggs",
    }


def test_ingredient_names_are_dynamic(
    service,
    arguments,
    grocery_list,
    basket_optimization_service,
):

    grocery_list.items = [
        make_item(
            99,
            "Unfamiliar Ingredient",
            "500",
            "gram",
        ),
    ]

    requirement = BasketRequirement(
        ingredient_id=99,
        quantity=Decimal("500"),
        unit="gram",
    )

    arguments["constraint_sets"] = {
        requirement: make_constraint_set(
            requirement
        ),
    }

    service.optimize_agentic_grocery_list(
        **arguments
    )

    call_arguments = get_optimization_arguments(
        basket_optimization_service
    )

    assert call_arguments["ingredient_names"] == {
        99: "Unfamiliar Ingredient",
    }

    assert call_arguments["requirements"] == [
        requirement,
    ]


def test_single_ingredient_grocery_list(
    service,
    arguments,
    grocery_list,
    basket_optimization_service,
):

    grocery_list.items = [
        make_item(
            2,
            "Eggs",
            "8",
            "piece",
        ),
    ]

    arguments["constraint_sets"] = {
        EGGS: make_constraint_set(EGGS),
    }

    result = service.optimize_agentic_grocery_list(
        **arguments
    )

    assert result is sentinel.agentic_result

    call_arguments = get_optimization_arguments(
        basket_optimization_service
    )

    assert call_arguments["requirements"] == [
        EGGS,
    ]

    assert call_arguments["ingredient_names"] == {
        2: "Eggs",
    }


# ============================================================
# Mandatory constraints
# ============================================================


def test_preserves_constraint_sets(
    service,
    arguments,
    constraint_sets,
    basket_optimization_service,
):

    service.optimize_agentic_grocery_list(
        **arguments
    )

    call_arguments = get_optimization_arguments(
        basket_optimization_service
    )

    assert (
        call_arguments["constraint_sets"]
        is constraint_sets
    )


def test_preserves_explicit_mandatory_constraints(
    service,
    arguments,
    basket_optimization_service,
):

    milk_constraints = IngredientConstraintSet(
        requirement=MILK,
        constraints=(
            IngredientConstraint(
                attribute="lactose_free",
                expected_value="true",
            ),
            IngredientConstraint(
                attribute="fat_percentage",
                expected_value="2",
            ),
        ),
        is_confirmed=True,
    )

    arguments["constraint_sets"][MILK] = (
        milk_constraints
    )

    service.optimize_agentic_grocery_list(
        **arguments
    )

    call_arguments = get_optimization_arguments(
        basket_optimization_service
    )

    forwarded_constraints = (
        call_arguments["constraint_sets"][MILK]
    )

    assert forwarded_constraints is milk_constraints

    assert forwarded_constraints.is_confirmed is True

    assert len(forwarded_constraints.constraints) == 2

    assert (
        forwarded_constraints
        .get_constraint("lactose_free")
        .expected_value
        == "true"
    )

    assert (
        forwarded_constraints
        .get_constraint("fat_percentage")
        .expected_value
        == "2"
    )


def test_unconfirmed_constraints_are_not_confirmed_automatically(
    service,
    arguments,
    basket_optimization_service,
):

    arguments["constraint_sets"][MILK] = (
        make_constraint_set(
            MILK,
            is_confirmed=False,
        )
    )

    service.optimize_agentic_grocery_list(
        **arguments
    )

    call_arguments = get_optimization_arguments(
        basket_optimization_service
    )

    assert (
        call_arguments["constraint_sets"][MILK]
        .is_confirmed
        is False
    )


def test_preserves_distinct_constraints_per_requirement(
    service,
    arguments,
    basket_optimization_service,
):

    milk_constraints = make_constraint_set(
        MILK,
        constraints=(
            IngredientConstraint(
                "lactose_free",
                "true",
            ),
        ),
    )

    egg_constraints = make_constraint_set(
        EGGS,
        constraints=(
            IngredientConstraint(
                "organic",
                "true",
            ),
        ),
    )

    arguments["constraint_sets"] = {
        MILK: milk_constraints,
        EGGS: egg_constraints,
    }

    service.optimize_agentic_grocery_list(
        **arguments
    )

    call_arguments = get_optimization_arguments(
        basket_optimization_service
    )

    forwarded = call_arguments["constraint_sets"]

    assert forwarded[MILK] is milk_constraints

    assert forwarded[EGGS] is egg_constraints

    assert forwarded[MILK].get_constraint(
        "organic"
    ) is None

    assert forwarded[EGGS].get_constraint(
        "lactose_free"
    ) is None


# ============================================================
# Store discovery
# ============================================================


def test_discovers_stores_with_default_parameters(
    service,
    arguments,
    basket_optimization_service,
):

    service.optimize_agentic_grocery_list(
        **arguments
    )

    basket_optimization_service.discover_stores.assert_called_once_with(
        postal_code="87111",
        radius_miles=10,
        limit_per_retailer=5,
    )


def test_forwards_custom_store_discovery_parameters(
    service,
    arguments,
    basket_optimization_service,
):

    service.optimize_agentic_grocery_list(
        **arguments,
        radius_miles=15,
        limit_per_retailer=3,
    )

    basket_optimization_service.discover_stores.assert_called_once_with(
        postal_code="87111",
        radius_miles=15,
        limit_per_retailer=3,
    )


def test_selects_candidate_locations(
    service,
    arguments,
    basket_optimization_service,
):

    service.optimize_agentic_grocery_list(
        **arguments
    )

    basket_optimization_service.select_candidate_locations.assert_called_once_with(
        discovery_results=sentinel.discovery_results,
        origin=ORIGIN,
        max_locations=10,
    )


def test_forwards_custom_maximum_locations(
    service,
    arguments,
    basket_optimization_service,
):

    service.optimize_agentic_grocery_list(
        **arguments,
        max_locations=2,
    )

    basket_optimization_service.select_candidate_locations.assert_called_once_with(
        discovery_results=sentinel.discovery_results,
        origin=ORIGIN,
        max_locations=2,
    )


def test_forwards_selected_locations_to_optimizer(
    service,
    arguments,
    basket_optimization_service,
):

    service.optimize_agentic_grocery_list(
        **arguments
    )

    call_arguments = get_optimization_arguments(
        basket_optimization_service
    )

    assert call_arguments["locations"] == (
        LOCATION,
        OTHER_LOCATION,
    )


def test_store_discovery_precedes_optimization(
    service,
    arguments,
    basket_optimization_service,
):

    service.optimize_agentic_grocery_list(
        **arguments
    )

    method_names = [
        method_call[0]
        for method_call
        in basket_optimization_service.method_calls
    ]

    assert method_names == [
        "discover_stores",
        "select_candidate_locations",
        "optimize_agentic_baskets",
    ]


# ============================================================
# Optimization parameters
# ============================================================


def test_forwards_search_graphs(
    service,
    arguments,
    search_graphs,
    basket_optimization_service,
):

    service.optimize_agentic_grocery_list(
        **arguments
    )

    call_arguments = get_optimization_arguments(
        basket_optimization_service
    )

    assert (
        call_arguments["search_graphs"]
        is search_graphs
    )


def test_forwards_origin_and_transportation_cost(
    service,
    arguments,
    basket_optimization_service,
):

    service.optimize_agentic_grocery_list(
        **arguments
    )

    call_arguments = get_optimization_arguments(
        basket_optimization_service
    )

    assert call_arguments["origin"] == ORIGIN

    assert (
        call_arguments["cost_per_mile"]
        == Decimal("0.50")
    )


@pytest.mark.parametrize(
    "max_stores",
    [1, 2, 3],
)
def test_forwards_maximum_stores(
    service,
    arguments,
    basket_optimization_service,
    max_stores,
):

    service.optimize_agentic_grocery_list(
        **arguments,
        max_stores=max_stores,
    )

    call_arguments = get_optimization_arguments(
        basket_optimization_service
    )

    assert call_arguments["max_stores"] == max_stores


@pytest.mark.parametrize(
    "limit",
    [1, 5, 10, 20],
)
def test_forwards_search_limit(
    service,
    arguments,
    basket_optimization_service,
    limit,
):

    service.optimize_agentic_grocery_list(
        **arguments,
        limit=limit,
    )

    call_arguments = get_optimization_arguments(
        basket_optimization_service
    )

    assert call_arguments["limit"] == limit


def test_default_optimization_parameters(
    service,
    arguments,
    basket_optimization_service,
):

    service.optimize_agentic_grocery_list(
        **arguments
    )

    call_arguments = get_optimization_arguments(
        basket_optimization_service
    )

    assert call_arguments["max_stores"] == 2

    assert call_arguments["limit"] == 10


def test_zero_transportation_cost_is_valid(
    service,
    arguments,
    basket_optimization_service,
):

    arguments["cost_per_mile"] = Decimal("0")

    result = service.optimize_agentic_grocery_list(
        **arguments
    )

    assert result is sentinel.agentic_result

    call_arguments = get_optimization_arguments(
        basket_optimization_service
    )

    assert (
        call_arguments["cost_per_mile"]
        == Decimal("0")
    )


def test_does_not_use_traditional_optimizer(
    service,
    arguments,
    basket_optimization_service,
):

    service.optimize_agentic_grocery_list(
        **arguments
    )

    basket_optimization_service.optimize.assert_not_called()


def test_does_not_invoke_graph_directly(
    service,
    arguments,
    search_graphs,
):

    service.optimize_agentic_grocery_list(
        **arguments
    )

    search_graphs["kroger"].invoke.assert_not_called()


# ============================================================
# Input validation
# ============================================================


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
    arguments,
    basket_optimization_service,
    cost_per_mile,
):

    arguments["cost_per_mile"] = cost_per_mile

    with pytest.raises(ValueError):

        service.optimize_agentic_grocery_list(
            **arguments
        )

    assert_optimization_not_started(
        basket_optimization_service
    )


@pytest.mark.parametrize(
    "max_stores",
    [-1, 0, 4, 100],
)
def test_invalid_maximum_stores(
    service,
    arguments,
    basket_optimization_service,
    max_stores,
):

    with pytest.raises(ValueError):

        service.optimize_agentic_grocery_list(
            **arguments,
            max_stores=max_stores,
        )

    assert_optimization_not_started(
        basket_optimization_service
    )


@pytest.mark.parametrize(
    "limit",
    [-1, 0, 21, 100],
)
def test_invalid_search_limit(
    service,
    arguments,
    basket_optimization_service,
    limit,
):

    with pytest.raises(ValueError):

        service.optimize_agentic_grocery_list(
            **arguments,
            limit=limit,
        )

    assert_optimization_not_started(
        basket_optimization_service
    )


def test_empty_grocery_list(
    service,
    arguments,
    grocery_list,
    basket_optimization_service,
):

    grocery_list.items = []

    arguments["constraint_sets"] = {}

    with pytest.raises(
        ValueError,
        match="Grocery list cannot be empty",
    ):

        service.optimize_agentic_grocery_list(
            **arguments
        )

    assert_optimization_not_started(
        basket_optimization_service
    )


def test_missing_constraint_set(
    service,
    arguments,
    basket_optimization_service,
):

    del arguments["constraint_sets"][EGGS]

    with pytest.raises(ValueError):

        service.optimize_agentic_grocery_list(
            **arguments
        )

    assert_optimization_not_started(
        basket_optimization_service
    )


def test_empty_constraint_mapping(
    service,
    arguments,
    basket_optimization_service,
):

    arguments["constraint_sets"] = {}

    with pytest.raises(ValueError):

        service.optimize_agentic_grocery_list(
            **arguments
        )

    assert_optimization_not_started(
        basket_optimization_service
    )


def test_unrequested_constraint_set(
    service,
    arguments,
    basket_optimization_service,
):

    extra_requirement = BasketRequirement(
        ingredient_id=99,
        quantity=Decimal("500"),
        unit="gram",
    )

    arguments["constraint_sets"][extra_requirement] = (
        make_constraint_set(extra_requirement)
    )

    with pytest.raises(ValueError):

        service.optimize_agentic_grocery_list(
            **arguments
        )

    assert_optimization_not_started(
        basket_optimization_service
    )


def test_mismatched_constraint_set_requirement(
    service,
    arguments,
    basket_optimization_service,
):

    arguments["constraint_sets"][MILK] = (
        make_constraint_set(EGGS)
    )

    with pytest.raises(ValueError):

        service.optimize_agentic_grocery_list(
            **arguments
        )

    assert_optimization_not_started(
        basket_optimization_service
    )


def test_constraint_sets_must_match_aggregated_requirements(
    service,
    arguments,
    basket_optimization_service,
):

    unaggregated_milk = BasketRequirement(
        ingredient_id=1,
        quantity=Decimal("1"),
        unit="liter",
    )

    arguments["constraint_sets"] = {
        unaggregated_milk: make_constraint_set(
            unaggregated_milk
        ),
        EGGS: make_constraint_set(EGGS),
    }

    with pytest.raises(ValueError):

        service.optimize_agentic_grocery_list(
            **arguments
        )

    assert_optimization_not_started(
        basket_optimization_service
    )


# ============================================================
# Error propagation
# ============================================================


def test_grocery_list_retrieval_failure(
    service,
    arguments,
    grocery_list_service,
    basket_optimization_service,
):

    grocery_list_service.get_grocery_list_by_id.side_effect = (
        RuntimeError("Grocery list retrieval failed")
    )

    with pytest.raises(
        RuntimeError,
        match="Grocery list retrieval failed",
    ):

        service.optimize_agentic_grocery_list(
            **arguments
        )

    assert_optimization_not_started(
        basket_optimization_service
    )


def test_store_discovery_failure(
    service,
    arguments,
    basket_optimization_service,
):

    basket_optimization_service.discover_stores.side_effect = (
        RuntimeError("Store discovery failed")
    )

    with pytest.raises(
        RuntimeError,
        match="Store discovery failed",
    ):

        service.optimize_agentic_grocery_list(
            **arguments
        )

    basket_optimization_service.select_candidate_locations.assert_not_called()

    basket_optimization_service.optimize_agentic_baskets.assert_not_called()


def test_candidate_location_selection_failure(
    service,
    arguments,
    basket_optimization_service,
):

    basket_optimization_service.select_candidate_locations.side_effect = (
        RuntimeError("Location selection failed")
    )

    with pytest.raises(
        RuntimeError,
        match="Location selection failed",
    ):

        service.optimize_agentic_grocery_list(
            **arguments
        )

    basket_optimization_service.optimize_agentic_baskets.assert_not_called()


def test_agentic_optimization_failure(
    service,
    arguments,
    basket_optimization_service,
):

    basket_optimization_service.optimize_agentic_baskets.side_effect = (
        RuntimeError("Optimization failed")
    )

    with pytest.raises(
        RuntimeError,
        match="Optimization failed",
    ):

        service.optimize_agentic_grocery_list(
            **arguments
        )


def test_no_candidate_locations_error_is_propagated(
    service,
    arguments,
    basket_optimization_service,
):

    basket_optimization_service.select_candidate_locations.return_value = ()

    basket_optimization_service.optimize_agentic_baskets.side_effect = (
        ValueError("At least one location is required")
    )

    with pytest.raises(
        ValueError,
        match="At least one location is required",
    ):

        service.optimize_agentic_grocery_list(
            **arguments
        )

    call_arguments = get_optimization_arguments(
        basket_optimization_service
    )

    assert call_arguments["locations"] == ()


# ============================================================
# Input preservation
# ============================================================


def test_does_not_modify_grocery_list_items(
    service,
    arguments,
    grocery_list,
):

    original_items = tuple(
        (
            item.ingredient_id,
            item.ingredient.name,
            item.quantity,
            item.unit,
        )
        for item in grocery_list.items
    )

    service.optimize_agentic_grocery_list(
        **arguments
    )

    current_items = tuple(
        (
            item.ingredient_id,
            item.ingredient.name,
            item.quantity,
            item.unit,
        )
        for item in grocery_list.items
    )

    assert current_items == original_items


def test_does_not_modify_constraint_mapping(
    service,
    arguments,
):

    original_constraints = dict(
        arguments["constraint_sets"]
    )

    service.optimize_agentic_grocery_list(
        **arguments
    )

    assert (
        arguments["constraint_sets"]
        == original_constraints
    )


def test_does_not_modify_search_graph_mapping(
    service,
    arguments,
):

    original_graphs = dict(
        arguments["search_graphs"]
    )

    service.optimize_agentic_grocery_list(
        **arguments
    )

    assert (
        arguments["search_graphs"]
        == original_graphs
    )


# ============================================================
# Backward compatibility
# ============================================================


def test_traditional_grocery_list_optimization_still_works(
    service,
    grocery_list_service,
    basket_optimization_service,
):

    result = service.optimize_grocery_list(
        grocery_list_id=10,
        user_id=20,
        postal_code="87111",
        origin=ORIGIN,
        cost_per_mile=Decimal("0.50"),
    )

    assert result is sentinel.traditional_result

    grocery_list_service.get_grocery_list_by_id.assert_called_once_with(
        grocery_list_id=10,
        user_id=20,
    )

    basket_optimization_service.optimize.assert_called_once()

    basket_optimization_service.optimize_agentic_baskets.assert_not_called()


def test_traditional_optimization_preserves_requirements(
    service,
    basket_optimization_service,
):

    service.optimize_grocery_list(
        grocery_list_id=10,
        user_id=20,
        postal_code="87111",
        origin=ORIGIN,
        cost_per_mile=Decimal("0.50"),
    )

    call_arguments = (
        basket_optimization_service
        .optimize
        .call_args
        .kwargs
    )

    assert set(call_arguments["requirements"]) == {
        MILK,
        EGGS,
    }


def test_traditional_optimization_preserves_custom_parameters(
    service,
    basket_optimization_service,
):

    service.optimize_grocery_list(
        grocery_list_id=10,
        user_id=20,
        postal_code="87111",
        origin=ORIGIN,
        cost_per_mile=Decimal("0.75"),
        radius_miles=15,
        limit_per_retailer=3,
        max_locations=4,
        max_stores=1,
        currency="USD",
        allow_promotional=False,
        allow_unknown_stock=False,
    )

    basket_optimization_service.optimize.assert_called_once_with(
        requirements=[
            MILK,
            EGGS,
        ],
        postal_code="87111",
        origin=ORIGIN,
        cost_per_mile=Decimal("0.75"),
        radius_miles=15,
        limit_per_retailer=3,
        max_locations=4,
        max_stores=1,
        currency="USD",
        allow_promotional=False,
        allow_unknown_stock=False,
    )