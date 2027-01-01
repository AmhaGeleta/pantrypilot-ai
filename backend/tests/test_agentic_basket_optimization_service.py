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
    IngredientConstraint,
    IngredientConstraintSet,
)

from backend.domain.ingredient_product_matcher import (
    IngredientProductMatcher,
)

from backend.domain.ingredient_product_search import (
    IngredientSearchQuery,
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


LOCATION = RetailerLocation(
    retailer="kroger",
    location_id="100",
    name="Test Store",
    postal_code="87111",
)

OTHER_LOCATION = RetailerLocation(
    retailer="kroger",
    location_id="200",
    name="Other Store",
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

EGGS = BasketRequirement(
    ingredient_id=3,
    quantity=Decimal("8"),
    unit="piece",
)


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def matcher():

    return Mock(
        spec=IngredientProductMatcher
    )


@pytest.fixture
def service(matcher):

    return BasketOptimizationService(
        providers=[],
        matcher=matcher,
    )


@pytest.fixture
def search_graph():

    return Mock(
        spec=CompiledStateGraph
    )


@pytest.fixture
def ingredient_names():

    return {
        1: "Milk",
        2: "Rice",
        3: "Eggs",
    }


@pytest.fixture
def constraint_sets():

    return {
        requirement: IngredientConstraintSet(
            requirement=requirement,
            constraints=(),
            is_confirmed=True,
        )
        for requirement in (
            MILK,
            RICE,
            EGGS,
        )
    }


# ============================================================
# Helpers
# ============================================================


def make_offer(
    product_id,
    name,
    package_size,
    price,
    *,
    location=LOCATION,
    promotional_price=None,
    in_stock=True,
):

    return RetailerOffer(
        product=RetailerProduct(
            retailer="kroger",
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
        promotional_price=(
            Decimal(promotional_price)
            if promotional_price is not None
            else None
        ),
        currency="USD",
        in_stock=in_stock,
        item_id=f"item-{product_id}",
    )


def make_graph_result(
    *,
    status="accepted",
    offers=(),
):

    acceptance_result = Mock(
        spec=ProductAcceptanceBatchResult
    )

    acceptance_result.accepted_offers = tuple(
        offers
    )

    return {
        "status": status,
        "acceptance_result": acceptance_result,
    }


@pytest.fixture
def milk_offer():

    return make_offer(
        product_id="100",
        name="Milk",
        package_size="1 L",
        price="2.50",
    )


@pytest.fixture
def rice_offer():

    return make_offer(
        product_id="200",
        name="Rice",
        package_size="1 kg",
        price="3.00",
    )


@pytest.fixture
def egg_offer():

    return make_offer(
        product_id="300",
        name="Eggs",
        package_size="12 ct",
        price="3.50",
    )


# ============================================================
# Successful basket calculations
# ============================================================


def test_complete_multi_ingredient_basket(
    service,
    search_graph,
    ingredient_names,
    constraint_sets,
    milk_offer,
    rice_offer,
    egg_offer,
):

    search_graph.invoke.side_effect = [
        make_graph_result(
            offers=(milk_offer,),
        ),
        make_graph_result(
            offers=(rice_offer,),
        ),
        make_graph_result(
            offers=(egg_offer,),
        ),
    ]

    result = service.calculate_agentic_store_basket(
        requirements=[MILK, RICE, EGGS],
        ingredient_names=ingredient_names,
        constraint_sets=constraint_sets,
        location=LOCATION,
        search_graph=search_graph,
    )

    assert isinstance(
        result,
        StoreBasketResult,
    )

    assert result.location == LOCATION

    assert result.currency == "USD"

    assert result.is_complete is True

    assert result.unfulfilled_items == ()

    assert len(result.purchases) == 3

    assert result.subtotal == Decimal("14.00")

    assert result.total_cost == Decimal("14.00")

    milk, rice, eggs = result.purchases

    assert milk.requirement == MILK

    assert milk.offer == milk_offer

    assert milk.purchase.package_count == 3

    assert milk.purchase.total_cost == (
        Decimal("7.50")
    )

    assert rice.requirement == RICE

    assert rice.offer == rice_offer

    assert rice.purchase.package_count == 1

    assert rice.purchase.total_cost == (
        Decimal("3.00")
    )

    assert eggs.requirement == EGGS

    assert eggs.offer == egg_offer

    assert eggs.purchase.package_count == 1

    assert eggs.purchase.total_cost == (
        Decimal("3.50")
    )

    assert search_graph.invoke.call_count == 3


def test_single_ingredient_basket(
    service,
    search_graph,
    ingredient_names,
    constraint_sets,
    milk_offer,
):

    search_graph.invoke.return_value = (
        make_graph_result(
            offers=(milk_offer,),
        )
    )

    result = service.calculate_agentic_store_basket(
        requirements=[MILK],
        ingredient_names=ingredient_names,
        constraint_sets=constraint_sets,
        location=LOCATION,
        search_graph=search_graph,
    )

    assert result.is_complete is True

    assert len(result.purchases) == 1

    assert result.total_cost == Decimal("7.50")

    search_graph.invoke.assert_called_once()


def test_selects_cheapest_accepted_offer_per_requirement(
    service,
    search_graph,
    ingredient_names,
    constraint_sets,
    milk_offer,
    rice_offer,
):

    cheaper_milk = make_offer(
        product_id="101",
        name="Alternative Milk Brand",
        package_size="1 L",
        price="2.00",
    )

    cheaper_rice = make_offer(
        product_id="201",
        name="Alternative Rice Brand",
        package_size="1 kg",
        price="2.50",
    )

    search_graph.invoke.side_effect = [
        make_graph_result(
            offers=(
                milk_offer,
                cheaper_milk,
            ),
        ),
        make_graph_result(
            offers=(
                rice_offer,
                cheaper_rice,
            ),
        ),
    ]

    result = service.calculate_agentic_store_basket(
        requirements=[MILK, RICE],
        ingredient_names=ingredient_names,
        constraint_sets=constraint_sets,
        location=LOCATION,
        search_graph=search_graph,
    )

    assert result.is_complete is True

    assert result.purchases[0].offer == cheaper_milk

    assert result.purchases[1].offer == cheaper_rice

    assert result.total_cost == Decimal("8.50")


def test_empty_basket_does_not_invoke_agent(
    service,
    search_graph,
):

    result = service.calculate_agentic_store_basket(
        requirements=[],
        ingredient_names={},
        constraint_sets={},
        location=LOCATION,
        search_graph=search_graph,
    )

    assert result.is_complete is True

    assert result.purchases == ()

    assert result.unfulfilled_items == ()

    assert result.total_cost == Decimal("0")

    search_graph.invoke.assert_not_called()


# ============================================================
# Agent orchestration
# ============================================================


def test_agent_receives_correct_initial_state(
    service,
    search_graph,
    ingredient_names,
    constraint_sets,
    milk_offer,
):

    search_graph.invoke.return_value = (
        make_graph_result(
            offers=(milk_offer,),
        )
    )

    service.calculate_agentic_store_basket(
        requirements=[MILK],
        ingredient_names=ingredient_names,
        constraint_sets=constraint_sets,
        location=LOCATION,
        search_graph=search_graph,
    )

    search_graph.invoke.assert_called_once_with(
        {
            "query": IngredientSearchQuery(
                ingredient_id=MILK.ingredient_id,
                ingredient_name="Milk",
            ),
            "requirement": MILK,
            "constraint_set": constraint_sets[MILK],
            "location": LOCATION,
            "limit": 10,
        },
        config={
            "recursion_limit": 40,
        },
    )


def test_each_ingredient_receives_independent_state(
    service,
    search_graph,
    ingredient_names,
    constraint_sets,
    milk_offer,
    rice_offer,
):

    search_graph.invoke.side_effect = [
        make_graph_result(
            offers=(milk_offer,),
        ),
        make_graph_result(
            offers=(rice_offer,),
        ),
    ]

    service.calculate_agentic_store_basket(
        requirements=[MILK, RICE],
        ingredient_names=ingredient_names,
        constraint_sets=constraint_sets,
        location=LOCATION,
        search_graph=search_graph,
    )

    first_state = (
        search_graph.invoke.call_args_list[0].args[0]
    )

    second_state = (
        search_graph.invoke.call_args_list[1].args[0]
    )

    assert first_state is not second_state

    assert first_state["requirement"] == MILK

    assert second_state["requirement"] == RICE

    assert first_state["query"].ingredient_name == (
        "Milk"
    )

    assert second_state["query"].ingredient_name == (
        "Rice"
    )

    assert first_state["constraint_set"] == (
        constraint_sets[MILK]
    )

    assert second_state["constraint_set"] == (
        constraint_sets[RICE]
    )

    assert "attempted_queries" not in first_state

    assert "attempted_queries" not in second_state

    assert "acceptance_result" not in first_state

    assert "acceptance_result" not in second_state


@pytest.mark.parametrize(
    "limit",
    [
        1,
        5,
        10,
        20,
    ],
)
def test_forwards_search_limit(
    service,
    search_graph,
    ingredient_names,
    constraint_sets,
    milk_offer,
    limit,
):

    search_graph.invoke.return_value = (
        make_graph_result(
            offers=(milk_offer,),
        )
    )

    service.calculate_agentic_store_basket(
        requirements=[MILK],
        ingredient_names=ingredient_names,
        constraint_sets=constraint_sets,
        location=LOCATION,
        search_graph=search_graph,
        limit=limit,
    )

    state = search_graph.invoke.call_args.args[0]

    assert state["limit"] == limit


def test_preserves_explicit_mandatory_constraints(
    service,
    search_graph,
    ingredient_names,
    constraint_sets,
    milk_offer,
):

    constraint_set = IngredientConstraintSet(
        requirement=MILK,
        constraints=(
            IngredientConstraint(
                attribute="package_size",
                expected_value="1 L",
            ),
        ),
        is_confirmed=True,
    )

    constraint_sets[MILK] = constraint_set

    search_graph.invoke.return_value = (
        make_graph_result(
            offers=(milk_offer,),
        )
    )

    service.calculate_agentic_store_basket(
        requirements=[MILK],
        ingredient_names=ingredient_names,
        constraint_sets=constraint_sets,
        location=LOCATION,
        search_graph=search_graph,
    )

    state = search_graph.invoke.call_args.args[0]

    assert state["constraint_set"] == constraint_set

    assert state["constraint_set"].constraints == (
        constraint_set.constraints
    )

    assert state["constraint_set"].is_confirmed is True


def test_does_not_use_static_product_matcher(
    service,
    matcher,
    search_graph,
    ingredient_names,
    constraint_sets,
    milk_offer,
):

    search_graph.invoke.return_value = (
        make_graph_result(
            offers=(milk_offer,),
        )
    )

    result = service.calculate_agentic_store_basket(
        requirements=[MILK],
        ingredient_names=ingredient_names,
        constraint_sets=constraint_sets,
        location=LOCATION,
        search_graph=search_graph,
    )

    assert result.is_complete is True

    matcher.find_product_ids.assert_not_called()


# ============================================================
# Requirement-to-offer isolation
# ============================================================


def test_offers_do_not_cross_ingredient_requirements(
    service,
    search_graph,
):

    first_requirement = BasketRequirement(
        ingredient_id=10,
        quantity=Decimal("500"),
        unit="gram",
    )

    second_requirement = BasketRequirement(
        ingredient_id=20,
        quantity=Decimal("500"),
        unit="gram",
    )

    first_offer = make_offer(
        product_id="100",
        name="First Ingredient",
        package_size="500 g",
        price="5.00",
    )

    second_offer = make_offer(
        product_id="200",
        name="Second Ingredient",
        package_size="500 g",
        price="1.00",
    )

    names = {
        10: "First Ingredient",
        20: "Second Ingredient",
    }

    constraints = {
        requirement: IngredientConstraintSet(
            requirement=requirement,
            constraints=(),
            is_confirmed=True,
        )
        for requirement in (
            first_requirement,
            second_requirement,
        )
    }

    search_graph.invoke.side_effect = [
        make_graph_result(
            offers=(first_offer,),
        ),
        make_graph_result(
            offers=(second_offer,),
        ),
    ]

    result = service.calculate_agentic_store_basket(
        requirements=[
            first_requirement,
            second_requirement,
        ],
        ingredient_names=names,
        constraint_sets=constraints,
        location=LOCATION,
        search_graph=search_graph,
    )

    assert result.is_complete is True

    assert result.purchases[0].requirement == (
        first_requirement
    )

    assert result.purchases[0].offer == first_offer

    assert result.purchases[1].requirement == (
        second_requirement
    )

    assert result.purchases[1].offer == second_offer

    assert result.total_cost == Decimal("6.00")


def test_offer_from_other_store_is_excluded(
    service,
    search_graph,
    ingredient_names,
    constraint_sets,
    milk_offer,
):

    wrong_location_offer = replace(
        milk_offer,
        location=OTHER_LOCATION,
        regular_price=Decimal("0.50"),
    )

    search_graph.invoke.return_value = (
        make_graph_result(
            offers=(
                wrong_location_offer,
                milk_offer,
            ),
        )
    )

    result = service.calculate_agentic_store_basket(
        requirements=[MILK],
        ingredient_names=ingredient_names,
        constraint_sets=constraint_sets,
        location=LOCATION,
        search_graph=search_graph,
    )

    assert result.is_complete is True

    assert result.purchases[0].offer == milk_offer

    assert result.total_cost == Decimal("7.50")


# ============================================================
# Unfulfilled requirements
# ============================================================


def test_partial_basket(
    service,
    search_graph,
    ingredient_names,
    constraint_sets,
    milk_offer,
):

    search_graph.invoke.side_effect = [
        make_graph_result(
            offers=(milk_offer,),
        ),
        {
            "status": "search_exhausted",
            "acceptance_result": None,
        },
    ]

    result = service.calculate_agentic_store_basket(
        requirements=[MILK, RICE],
        ingredient_names=ingredient_names,
        constraint_sets=constraint_sets,
        location=LOCATION,
        search_graph=search_graph,
    )

    assert result.is_complete is False

    assert result.total_cost is None

    assert result.subtotal == Decimal("7.50")

    assert len(result.purchases) == 1

    assert len(result.unfulfilled_items) == 1

    assert result.purchases[0].requirement == MILK

    assert result.unfulfilled_items[0].requirement == (
        RICE
    )

    assert result.unfulfilled_items[0].reason == (
        "No accepted product offers found"
    )

    assert search_graph.invoke.call_count == 2


@pytest.mark.parametrize(
    "status",
    [
        "search_failed",
        "search_exhausted",
        "revision_failed",
        "relevance_failed",
        "assessment_failed",
        "constraints_unconfirmed",
        "approval_required",
        "no_acceptable_products",
    ],
)
def test_unsuccessful_agent_result_is_unfulfilled(
    service,
    search_graph,
    ingredient_names,
    constraint_sets,
    status,
):

    search_graph.invoke.return_value = {
        "status": status,
        "acceptance_result": None,
    }

    result = service.calculate_agentic_store_basket(
        requirements=[MILK],
        ingredient_names=ingredient_names,
        constraint_sets=constraint_sets,
        location=LOCATION,
        search_graph=search_graph,
    )

    assert result.is_complete is False

    assert result.purchases == ()

    assert result.total_cost is None

    assert result.subtotal == Decimal("0")

    assert len(result.unfulfilled_items) == 1

    assert result.unfulfilled_items[0].requirement == (
        MILK
    )


def test_accepted_status_without_acceptance_result(
    service,
    search_graph,
    ingredient_names,
    constraint_sets,
):

    search_graph.invoke.return_value = {
        "status": "accepted",
        "acceptance_result": None,
    }

    result = service.calculate_agentic_store_basket(
        requirements=[MILK],
        ingredient_names=ingredient_names,
        constraint_sets=constraint_sets,
        location=LOCATION,
        search_graph=search_graph,
    )

    assert result.is_complete is False

    assert result.purchases == ()

    assert result.total_cost is None


def test_accepted_status_with_empty_offers(
    service,
    search_graph,
    ingredient_names,
    constraint_sets,
):

    search_graph.invoke.return_value = (
        make_graph_result(
            offers=(),
        )
    )

    result = service.calculate_agentic_store_basket(
        requirements=[MILK],
        ingredient_names=ingredient_names,
        constraint_sets=constraint_sets,
        location=LOCATION,
        search_graph=search_graph,
    )

    assert result.is_complete is False

    assert result.purchases == ()

    assert result.total_cost is None


def test_nonaccepted_status_cannot_authorize_purchase(
    service,
    search_graph,
    ingredient_names,
    constraint_sets,
    milk_offer,
):

    # Simulate an inconsistent graph result.
    # The status still must not authorize a purchase.

    search_graph.invoke.return_value = (
        make_graph_result(
            status="approval_required",
            offers=(milk_offer,),
        )
    )

    result = service.calculate_agentic_store_basket(
        requirements=[MILK],
        ingredient_names=ingredient_names,
        constraint_sets=constraint_sets,
        location=LOCATION,
        search_graph=search_graph,
    )

    assert result.is_complete is False

    assert result.purchases == ()

    assert result.total_cost is None


def test_unconfirmed_constraints_are_preserved(
    service,
    search_graph,
    ingredient_names,
    constraint_sets,
):

    unconfirmed = replace(
        constraint_sets[MILK],
        is_confirmed=False,
    )

    constraint_sets[MILK] = unconfirmed

    search_graph.invoke.return_value = {
        "status": "constraints_unconfirmed",
        "acceptance_result": None,
    }

    result = service.calculate_agentic_store_basket(
        requirements=[MILK],
        ingredient_names=ingredient_names,
        constraint_sets=constraint_sets,
        location=LOCATION,
        search_graph=search_graph,
    )

    state = search_graph.invoke.call_args.args[0]

    assert state["constraint_set"] == unconfirmed

    assert state["constraint_set"].is_confirmed is False

    assert result.is_complete is False

    assert result.purchases == ()


# ============================================================
# Pricing and stock policies
# ============================================================


def test_promotional_pricing_is_enabled(
    service,
    search_graph,
    ingredient_names,
    constraint_sets,
    milk_offer,
):

    promotional_offer = replace(
        milk_offer,
        promotional_price=Decimal("2.00"),
    )

    search_graph.invoke.return_value = (
        make_graph_result(
            offers=(promotional_offer,),
        )
    )

    result = service.calculate_agentic_store_basket(
        requirements=[MILK],
        ingredient_names=ingredient_names,
        constraint_sets=constraint_sets,
        location=LOCATION,
        search_graph=search_graph,
    )

    assert result.is_complete is True

    assert result.total_cost == Decimal("6.00")


def test_unknown_stock_is_allowed(
    service,
    search_graph,
    ingredient_names,
    constraint_sets,
    milk_offer,
):

    unknown_stock_offer = replace(
        milk_offer,
        in_stock=None,
    )

    search_graph.invoke.return_value = (
        make_graph_result(
            offers=(unknown_stock_offer,),
        )
    )

    result = service.calculate_agentic_store_basket(
        requirements=[MILK],
        ingredient_names=ingredient_names,
        constraint_sets=constraint_sets,
        location=LOCATION,
        search_graph=search_graph,
    )

    assert result.is_complete is True

    assert result.total_cost == Decimal("7.50")


def test_out_of_stock_offer_is_excluded(
    service,
    search_graph,
    ingredient_names,
    constraint_sets,
    milk_offer,
):

    unavailable_offer = replace(
        milk_offer,
        in_stock=False,
    )

    search_graph.invoke.return_value = (
        make_graph_result(
            offers=(unavailable_offer,),
        )
    )

    result = service.calculate_agentic_store_basket(
        requirements=[MILK],
        ingredient_names=ingredient_names,
        constraint_sets=constraint_sets,
        location=LOCATION,
        search_graph=search_graph,
    )

    assert result.is_complete is False

    assert result.purchases == ()


# ============================================================
# Input validation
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
    search_graph,
    ingredient_names,
    constraint_sets,
    limit,
):

    with pytest.raises(
        ValueError,
        match="Search limit must be between 1 and 20",
    ):

        service.calculate_agentic_store_basket(
            requirements=[MILK],
            ingredient_names=ingredient_names,
            constraint_sets=constraint_sets,
            location=LOCATION,
            search_graph=search_graph,
            limit=limit,
        )

    search_graph.invoke.assert_not_called()


def test_missing_ingredient_name(
    service,
    search_graph,
    constraint_sets,
):

    with pytest.raises(
        ValueError,
        match="Ingredient name is missing",
    ):

        service.calculate_agentic_store_basket(
            requirements=[MILK],
            ingredient_names={},
            constraint_sets=constraint_sets,
            location=LOCATION,
            search_graph=search_graph,
        )

    search_graph.invoke.assert_not_called()


@pytest.mark.parametrize(
    "name",
    [
        "",
        " ",
        "\t",
    ],
)
def test_blank_ingredient_name(
    service,
    search_graph,
    constraint_sets,
    name,
):

    with pytest.raises(ValueError):

        service.calculate_agentic_store_basket(
            requirements=[MILK],
            ingredient_names={
                MILK.ingredient_id: name,
            },
            constraint_sets=constraint_sets,
            location=LOCATION,
            search_graph=search_graph,
        )

    search_graph.invoke.assert_not_called()


def test_missing_constraint_set(
    service,
    search_graph,
    ingredient_names,
):

    with pytest.raises(
        ValueError,
        match="Constraint set is missing",
    ):

        service.calculate_agentic_store_basket(
            requirements=[MILK],
            ingredient_names=ingredient_names,
            constraint_sets={},
            location=LOCATION,
            search_graph=search_graph,
        )

    search_graph.invoke.assert_not_called()


def test_mismatched_constraint_set(
    service,
    search_graph,
    ingredient_names,
    constraint_sets,
):

    constraint_sets[MILK] = constraint_sets[RICE]

    with pytest.raises(
        ValueError,
        match="Constraint set must match the basket requirement",
    ):

        service.calculate_agentic_store_basket(
            requirements=[MILK],
            ingredient_names=ingredient_names,
            constraint_sets=constraint_sets,
            location=LOCATION,
            search_graph=search_graph,
        )

    search_graph.invoke.assert_not_called()


@pytest.mark.parametrize(
    "quantity",
    [
        Decimal("0"),
        Decimal("-1"),
        Decimal("NaN"),
        Decimal("Infinity"),
    ],
)
def test_invalid_requirement_quantity(
    service,
    search_graph,
    ingredient_names,
    quantity,
):

    requirement = replace(
        MILK,
        quantity=quantity,
    )

    with pytest.raises(
        ValueError,
        match="Required quantity must be finite",
    ):

        service.calculate_agentic_store_basket(
            requirements=[requirement],
            ingredient_names=ingredient_names,
            constraint_sets={},
            location=LOCATION,
            search_graph=search_graph,
        )

    search_graph.invoke.assert_not_called()


def test_invalid_ingredient_id(
    service,
    search_graph,
):

    requirement = replace(
        MILK,
        ingredient_id=0,
    )

    with pytest.raises(
        ValueError,
        match="Ingredient ID must be greater than zero",
    ):

        service.calculate_agentic_store_basket(
            requirements=[requirement],
            ingredient_names={},
            constraint_sets={},
            location=LOCATION,
            search_graph=search_graph,
        )

    search_graph.invoke.assert_not_called()


def test_invalid_requirement_unit(
    service,
    search_graph,
    ingredient_names,
):

    requirement = replace(
        MILK,
        unit="invalid-unit",
    )

    with pytest.raises(ValueError):

        service.calculate_agentic_store_basket(
            requirements=[requirement],
            ingredient_names=ingredient_names,
            constraint_sets={},
            location=LOCATION,
            search_graph=search_graph,
        )

    search_graph.invoke.assert_not_called()


def test_duplicate_requirements(
    service,
    search_graph,
    ingredient_names,
    constraint_sets,
):

    with pytest.raises(
        ValueError,
        match="Compatible ingredient requirements must be aggregated",
    ):

        service.calculate_agentic_store_basket(
            requirements=[MILK, MILK],
            ingredient_names=ingredient_names,
            constraint_sets=constraint_sets,
            location=LOCATION,
            search_graph=search_graph,
        )

    search_graph.invoke.assert_not_called()


def test_all_ingredients_validated_before_agent_invocation(
    service,
    search_graph,
    ingredient_names,
    constraint_sets,
):

    del ingredient_names[RICE.ingredient_id]

    with pytest.raises(
        ValueError,
        match="Ingredient name is missing",
    ):

        service.calculate_agentic_store_basket(
            requirements=[MILK, RICE],
            ingredient_names=ingredient_names,
            constraint_sets=constraint_sets,
            location=LOCATION,
            search_graph=search_graph,
        )

    search_graph.invoke.assert_not_called()


def test_all_constraint_sets_validated_before_invocation(
    service,
    search_graph,
    ingredient_names,
    constraint_sets,
):

    del constraint_sets[RICE]

    with pytest.raises(
        ValueError,
        match="Constraint set is missing",
    ):

        service.calculate_agentic_store_basket(
            requirements=[MILK, RICE],
            ingredient_names=ingredient_names,
            constraint_sets=constraint_sets,
            location=LOCATION,
            search_graph=search_graph,
        )

    search_graph.invoke.assert_not_called()


# ============================================================
# Reliability and state isolation
# ============================================================


def test_unexpected_agent_error_propagates(
    service,
    search_graph,
    ingredient_names,
    constraint_sets,
):

    search_graph.invoke.side_effect = RuntimeError(
        "Unexpected agent failure"
    )

    with pytest.raises(
        RuntimeError,
        match="Unexpected agent failure",
    ):

        service.calculate_agentic_store_basket(
            requirements=[MILK],
            ingredient_names=ingredient_names,
            constraint_sets=constraint_sets,
            location=LOCATION,
            search_graph=search_graph,
        )


def test_does_not_modify_input_collections(
    service,
    search_graph,
    ingredient_names,
    constraint_sets,
    milk_offer,
    rice_offer,
):

    requirements = [MILK, RICE]

    original_requirements = requirements.copy()

    original_names = ingredient_names.copy()

    original_constraints = constraint_sets.copy()

    search_graph.invoke.side_effect = [
        make_graph_result(
            offers=(milk_offer,),
        ),
        make_graph_result(
            offers=(rice_offer,),
        ),
    ]

    service.calculate_agentic_store_basket(
        requirements=requirements,
        ingredient_names=ingredient_names,
        constraint_sets=constraint_sets,
        location=LOCATION,
        search_graph=search_graph,
    )

    assert requirements == original_requirements

    assert ingredient_names == original_names

    assert constraint_sets == original_constraints


def test_separate_baskets_do_not_share_offers(
    service,
    search_graph,
    ingredient_names,
    constraint_sets,
    milk_offer,
):

    search_graph.invoke.side_effect = [
        make_graph_result(
            offers=(milk_offer,),
        ),
        {
            "status": "search_exhausted",
            "acceptance_result": None,
        },
    ]

    first_result = service.calculate_agentic_store_basket(
        requirements=[MILK],
        ingredient_names=ingredient_names,
        constraint_sets=constraint_sets,
        location=LOCATION,
        search_graph=search_graph,
    )

    second_result = service.calculate_agentic_store_basket(
        requirements=[MILK],
        ingredient_names=ingredient_names,
        constraint_sets=constraint_sets,
        location=LOCATION,
        search_graph=search_graph,
    )

    assert first_result.is_complete is True

    assert first_result.total_cost == Decimal("7.50")

    assert second_result.is_complete is False

    assert second_result.total_cost is None

    assert second_result.purchases == ()