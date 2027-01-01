from dataclasses import replace
from datetime import datetime, UTC
from decimal import Decimal
from unittest.mock import Mock

import pytest

from langgraph.graph.state import CompiledStateGraph

from backend.domain.basket_cost_calculator import (
    BasketRequirement,
    StoreBasketResult,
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


STORE_A = RetailerLocation(
    retailer="kroger",
    location_id="100",
    name="Store A",
    postal_code="87111",
)

STORE_B = RetailerLocation(
    retailer="kroger",
    location_id="200",
    name="Store B",
    postal_code="87111",
)

STORE_C = RetailerLocation(
    retailer="other-retailer",
    location_id="300",
    name="Store C",
    postal_code="87111",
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
def kroger_graph():

    return Mock(
        spec=CompiledStateGraph
    )


@pytest.fixture
def other_graph():

    return Mock(
        spec=CompiledStateGraph
    )


@pytest.fixture
def basket_inputs():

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
    }


# ============================================================
# Helpers
# ============================================================


def make_offer(
    location,
    product_id,
    name,
    package_size,
    price,
):

    return RetailerOffer(
        product=RetailerProduct(
            retailer=location.retailer,
            product_id=product_id,
            name=name,
            package_size=package_size,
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
        item_id=f"item-{product_id}",
    )


def make_graph_result(*offers):

    acceptance_result = Mock(
        spec=ProductAcceptanceBatchResult
    )

    acceptance_result.accepted_offers = tuple(
        offers
    )

    return {
        "status": "accepted",
        "acceptance_result": acceptance_result,
    }


def make_store_responses(
    location,
    milk_price="2.50",
    rice_price="3.00",
):

    milk_offer = make_offer(
        location=location,
        product_id="milk",
        name="Milk",
        package_size="1 L",
        price=milk_price,
    )

    rice_offer = make_offer(
        location=location,
        product_id="rice",
        name="Rice",
        package_size="1 kg",
        price=rice_price,
    )

    return [
        make_graph_result(milk_offer),
        make_graph_result(rice_offer),
    ]


# ============================================================
# Successful multi-store calculations
# ============================================================


def test_single_store(
    service,
    kroger_graph,
    basket_inputs,
):

    kroger_graph.invoke.side_effect = (
        make_store_responses(STORE_A)
    )

    results = service.calculate_agentic_candidate_baskets(
        **basket_inputs,
        locations=(STORE_A,),
        search_graphs={
            "kroger": kroger_graph,
        },
    )

    assert isinstance(results, tuple)

    assert len(results) == 1

    result = results[0]

    assert isinstance(
        result,
        StoreBasketResult,
    )

    assert result.location == STORE_A

    assert result.is_complete is True

    assert len(result.purchases) == 2

    assert result.total_cost == Decimal("10.50")

    assert kroger_graph.invoke.call_count == 2


def test_multiple_stores_same_retailer(
    service,
    kroger_graph,
    basket_inputs,
):

    kroger_graph.invoke.side_effect = (
        make_store_responses(
            STORE_A,
            milk_price="2.50",
            rice_price="3.00",
        )
        + make_store_responses(
            STORE_B,
            milk_price="2.00",
            rice_price="4.00",
        )
    )

    results = service.calculate_agentic_candidate_baskets(
        **basket_inputs,
        locations=(
            STORE_A,
            STORE_B,
        ),
        search_graphs={
            "kroger": kroger_graph,
        },
    )

    assert len(results) == 2

    first, second = results

    assert first.location == STORE_A

    assert second.location == STORE_B

    assert first.is_complete is True

    assert second.is_complete is True

    assert first.total_cost == Decimal("10.50")

    assert second.total_cost == Decimal("10.00")

    assert kroger_graph.invoke.call_count == 4


def test_multiple_retailers_use_correct_graph(
    service,
    kroger_graph,
    other_graph,
    basket_inputs,
):

    kroger_graph.invoke.side_effect = (
        make_store_responses(STORE_A)
    )

    other_graph.invoke.side_effect = (
        make_store_responses(
            STORE_C,
            milk_price="3.00",
            rice_price="2.00",
        )
    )

    results = service.calculate_agentic_candidate_baskets(
        **basket_inputs,
        locations=(
            STORE_A,
            STORE_C,
        ),
        search_graphs={
            "kroger": kroger_graph,
            "other-retailer": other_graph,
        },
    )

    assert len(results) == 2

    assert results[0].location == STORE_A

    assert results[1].location == STORE_C

    assert results[0].total_cost == Decimal("10.50")

    assert results[1].total_cost == Decimal("11.00")

    assert kroger_graph.invoke.call_count == 2

    assert other_graph.invoke.call_count == 2

    for call in kroger_graph.invoke.call_args_list:

        assert call.args[0]["location"] == STORE_A

    for call in other_graph.invoke.call_args_list:

        assert call.args[0]["location"] == STORE_C


def test_preserves_store_order(
    service,
    kroger_graph,
    other_graph,
    basket_inputs,
):

    kroger_graph.invoke.side_effect = (
        make_store_responses(STORE_B)
        + make_store_responses(STORE_A)
    )

    other_graph.invoke.side_effect = (
        make_store_responses(STORE_C)
    )

    locations = (
        STORE_C,
        STORE_B,
        STORE_A,
    )

    results = service.calculate_agentic_candidate_baskets(
        **basket_inputs,
        locations=locations,
        search_graphs={
            "kroger": kroger_graph,
            "other-retailer": other_graph,
        },
    )

    assert tuple(
        result.location
        for result in results
    ) == locations


def test_same_location_id_at_different_retailers(
    service,
    kroger_graph,
    other_graph,
    basket_inputs,
):

    other_location = replace(
        STORE_C,
        location_id=STORE_A.location_id,
    )

    kroger_graph.invoke.side_effect = (
        make_store_responses(STORE_A)
    )

    other_graph.invoke.side_effect = (
        make_store_responses(other_location)
    )

    results = service.calculate_agentic_candidate_baskets(
        **basket_inputs,
        locations=(
            STORE_A,
            other_location,
        ),
        search_graphs={
            "kroger": kroger_graph,
            "other-retailer": other_graph,
        },
    )

    assert len(results) == 2

    assert results[0].location == STORE_A

    assert results[1].location == other_location

    assert all(
        result.is_complete
        for result in results
    )


# ============================================================
# Agent orchestration
# ============================================================


def test_each_store_receives_independent_agent_states(
    service,
    kroger_graph,
    basket_inputs,
):

    kroger_graph.invoke.side_effect = (
        make_store_responses(STORE_A)
        + make_store_responses(STORE_B)
    )

    service.calculate_agentic_candidate_baskets(
        **basket_inputs,
        locations=(
            STORE_A,
            STORE_B,
        ),
        search_graphs={
            "kroger": kroger_graph,
        },
    )

    states = [
        call.args[0]
        for call in kroger_graph.invoke.call_args_list
    ]

    assert len(states) == 4

    assert len({
        id(state)
        for state in states
    }) == 4

    assert [
        (
            state["location"],
            state["requirement"],
        )
        for state in states
    ] == [
        (STORE_A, MILK),
        (STORE_A, RICE),
        (STORE_B, MILK),
        (STORE_B, RICE),
    ]

    assert all(
        "attempted_queries" not in state
        for state in states
    )

    assert all(
        "acceptance_result" not in state
        for state in states
    )


def test_preserves_constraint_sets_across_stores(
    service,
    kroger_graph,
    basket_inputs,
):

    kroger_graph.invoke.side_effect = (
        make_store_responses(STORE_A)
        + make_store_responses(STORE_B)
    )

    service.calculate_agentic_candidate_baskets(
        **basket_inputs,
        locations=(
            STORE_A,
            STORE_B,
        ),
        search_graphs={
            "kroger": kroger_graph,
        },
    )

    for call in kroger_graph.invoke.call_args_list:

        state = call.args[0]

        requirement = state["requirement"]

        expected_constraints = (
            basket_inputs["constraint_sets"][requirement]
        )

        assert state["constraint_set"] == (
            expected_constraints
        )


@pytest.mark.parametrize(
    "limit",
    [
        1,
        5,
        10,
        20,
    ],
)
def test_forwards_search_limit_to_every_store(
    service,
    kroger_graph,
    basket_inputs,
    limit,
):

    kroger_graph.invoke.side_effect = (
        make_store_responses(STORE_A)
        + make_store_responses(STORE_B)
    )

    service.calculate_agentic_candidate_baskets(
        **basket_inputs,
        locations=(
            STORE_A,
            STORE_B,
        ),
        search_graphs={
            "kroger": kroger_graph,
        },
        limit=limit,
    )

    assert kroger_graph.invoke.call_count == 4

    for call in kroger_graph.invoke.call_args_list:

        assert call.args[0]["limit"] == limit


def test_unused_retailer_graph_is_not_invoked(
    service,
    kroger_graph,
    other_graph,
    basket_inputs,
):

    kroger_graph.invoke.side_effect = (
        make_store_responses(STORE_A)
    )

    service.calculate_agentic_candidate_baskets(
        **basket_inputs,
        locations=(STORE_A,),
        search_graphs={
            "kroger": kroger_graph,
            "other-retailer": other_graph,
        },
    )

    assert kroger_graph.invoke.call_count == 2

    other_graph.invoke.assert_not_called()


# ============================================================
# Store isolation
# ============================================================


def test_store_offers_remain_isolated(
    service,
    kroger_graph,
    basket_inputs,
):

    kroger_graph.invoke.side_effect = (
        make_store_responses(
            STORE_A,
            milk_price="5.00",
        )
        + make_store_responses(
            STORE_B,
            milk_price="1.00",
        )
    )

    results = service.calculate_agentic_candidate_baskets(
        **basket_inputs,
        locations=(
            STORE_A,
            STORE_B,
        ),
        search_graphs={
            "kroger": kroger_graph,
        },
    )

    first, second = results

    assert first.total_cost == Decimal("18.00")

    assert second.total_cost == Decimal("6.00")

    for result in results:

        for purchase in result.purchases:

            assert purchase.offer.location == (
                result.location
            )


# ============================================================
# Partial and unsuccessful baskets
# ============================================================


def test_partial_store_basket_is_preserved(
    service,
    kroger_graph,
    basket_inputs,
):

    responses = make_store_responses(STORE_A)

    responses[1] = {
        "status": "search_exhausted",
        "acceptance_result": None,
    }

    kroger_graph.invoke.side_effect = (
        responses
        + make_store_responses(STORE_B)
    )

    results = service.calculate_agentic_candidate_baskets(
        **basket_inputs,
        locations=(
            STORE_A,
            STORE_B,
        ),
        search_graphs={
            "kroger": kroger_graph,
        },
    )

    first, second = results

    assert first.is_complete is False

    assert first.total_cost is None

    assert first.subtotal == Decimal("7.50")

    assert len(first.purchases) == 1

    assert len(first.unfulfilled_items) == 1

    assert first.unfulfilled_items[0].requirement == (
        RICE
    )

    assert second.is_complete is True

    assert second.total_cost == Decimal("10.50")


def test_unsuccessful_store_does_not_block_other_store(
    service,
    kroger_graph,
    basket_inputs,
):

    kroger_graph.invoke.side_effect = [
        {
            "status": "search_failed",
            "acceptance_result": None,
        },
        {
            "status": "search_failed",
            "acceptance_result": None,
        },
        *make_store_responses(STORE_B),
    ]

    results = service.calculate_agentic_candidate_baskets(
        **basket_inputs,
        locations=(
            STORE_A,
            STORE_B,
        ),
        search_graphs={
            "kroger": kroger_graph,
        },
    )

    first, second = results

    assert first.is_complete is False

    assert first.purchases == ()

    assert len(first.unfulfilled_items) == 2

    assert second.is_complete is True

    assert second.total_cost == Decimal("10.50")

    assert kroger_graph.invoke.call_count == 4


def test_empty_requirements_do_not_invoke_agents(
    service,
    kroger_graph,
):

    results = service.calculate_agentic_candidate_baskets(
        requirements=[],
        ingredient_names={},
        constraint_sets={},
        locations=(
            STORE_A,
            STORE_B,
        ),
        search_graphs={
            "kroger": kroger_graph,
        },
    )

    assert len(results) == 2

    assert all(
        result.is_complete
        for result in results
    )

    assert all(
        result.total_cost == Decimal("0")
        for result in results
    )

    kroger_graph.invoke.assert_not_called()


# ============================================================
# Validation
# ============================================================


@pytest.mark.parametrize(
    "limit",
    [
        -1,
        0,
        21,
        100,
    ],
)
def test_invalid_search_limit(
    service,
    kroger_graph,
    basket_inputs,
    limit,
):

    with pytest.raises(
        ValueError,
        match="Search limit must be between 1 and 20",
    ):

        service.calculate_agentic_candidate_baskets(
            **basket_inputs,
            locations=(STORE_A,),
            search_graphs={
                "kroger": kroger_graph,
            },
            limit=limit,
        )

    kroger_graph.invoke.assert_not_called()


def test_empty_locations(
    service,
    kroger_graph,
    basket_inputs,
):

    with pytest.raises(
        ValueError,
        match="At least one location is required",
    ):

        service.calculate_agentic_candidate_baskets(
            **basket_inputs,
            locations=(),
            search_graphs={
                "kroger": kroger_graph,
            },
        )

    kroger_graph.invoke.assert_not_called()


@pytest.mark.parametrize(
    "retailer",
    [
        "",
        " ",
        "KROGER",
        "Kroger",
        " kroger",
        "kroger ",
    ],
)
def test_invalid_retailer_graph_key(
    service,
    kroger_graph,
    basket_inputs,
    retailer,
):

    with pytest.raises(
        ValueError,
        match="Invalid retailer name",
    ):

        service.calculate_agentic_candidate_baskets(
            **basket_inputs,
            locations=(STORE_A,),
            search_graphs={
                retailer: kroger_graph,
            },
        )

    kroger_graph.invoke.assert_not_called()


def test_missing_retailer_graph(
    service,
    basket_inputs,
):

    with pytest.raises(
        ValueError,
        match="No search graph configured for retailer: kroger",
    ):

        service.calculate_agentic_candidate_baskets(
            **basket_inputs,
            locations=(STORE_A,),
            search_graphs={},
        )


def test_all_graphs_validated_before_agent_invocation(
    service,
    kroger_graph,
    basket_inputs,
):

    with pytest.raises(
        ValueError,
        match=(
            "No search graph configured for "
            "retailer: other-retailer"
        ),
    ):

        service.calculate_agentic_candidate_baskets(
            **basket_inputs,
            locations=(
                STORE_A,
                STORE_C,
            ),
            search_graphs={
                "kroger": kroger_graph,
            },
        )

    kroger_graph.invoke.assert_not_called()


def test_duplicate_store_locations(
    service,
    kroger_graph,
    basket_inputs,
):

    with pytest.raises(
        ValueError,
        match="Duplicate store locations",
    ):

        service.calculate_agentic_candidate_baskets(
            **basket_inputs,
            locations=(
                STORE_A,
                STORE_A,
            ),
            search_graphs={
                "kroger": kroger_graph,
            },
        )

    kroger_graph.invoke.assert_not_called()


def test_duplicate_store_identity_with_different_name(
    service,
    kroger_graph,
    basket_inputs,
):

    duplicate = replace(
        STORE_A,
        name="Different Store Name",
    )

    with pytest.raises(
        ValueError,
        match="Duplicate store locations",
    ):

        service.calculate_agentic_candidate_baskets(
            **basket_inputs,
            locations=(
                STORE_A,
                duplicate,
            ),
            search_graphs={
                "kroger": kroger_graph,
            },
        )

    kroger_graph.invoke.assert_not_called()


# ============================================================
# Reliability
# ============================================================


def test_unexpected_error_propagates(
    service,
    kroger_graph,
    basket_inputs,
):

    kroger_graph.invoke.side_effect = RuntimeError(
        "Unexpected agent failure"
    )

    with pytest.raises(
        RuntimeError,
        match="Unexpected agent failure",
    ):

        service.calculate_agentic_candidate_baskets(
            **basket_inputs,
            locations=(STORE_A,),
            search_graphs={
                "kroger": kroger_graph,
            },
        )


def test_does_not_modify_input_collections(
    service,
    kroger_graph,
    basket_inputs,
):

    locations = (
        STORE_A,
        STORE_B,
    )

    search_graphs = {
        "kroger": kroger_graph,
    }

    original_requirements = (
        basket_inputs["requirements"].copy()
    )

    original_names = (
        basket_inputs["ingredient_names"].copy()
    )

    original_constraints = (
        basket_inputs["constraint_sets"].copy()
    )

    original_graphs = search_graphs.copy()

    kroger_graph.invoke.side_effect = (
        make_store_responses(STORE_A)
        + make_store_responses(STORE_B)
    )

    service.calculate_agentic_candidate_baskets(
        **basket_inputs,
        locations=locations,
        search_graphs=search_graphs,
    )

    assert basket_inputs["requirements"] == (
        original_requirements
    )

    assert basket_inputs["ingredient_names"] == (
        original_names
    )

    assert basket_inputs["constraint_sets"] == (
        original_constraints
    )

    assert search_graphs == original_graphs