from dataclasses import replace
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
    MultiStoreBasketPlan,
    MultiStoreOptimizationResult,
    optimize_basket,
)

from backend.integrations.retailers.models import (
    RetailerLocation,
    RetailerProduct,
    RetailerOffer,
)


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
    prices,
    *,
    name=None,
    currency="USD",
    requirements=None,
):

    if requirements is None:
        requirements = REQUIREMENTS

    location = RetailerLocation(
        retailer=retailer,
        location_id=location_id,
        name=name or retailer,
        postal_code="87111",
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

        product_name, package_size = PRODUCTS[
            ingredient_id
        ]

        offer = RetailerOffer(
            product=RetailerProduct(
                retailer=retailer,
                product_id=f"{retailer}-{ingredient_id}",
                name=product_name,
                package_size=package_size,
            ),
            location=location,
            observed_at=datetime.now(timezone.utc),
            regular_price=Decimal(price),
            promotional_price=None,
            currency=currency,
            in_stock=True,
        )

        offers.append(offer)

    return calculate_store_basket(
        requirements=requirements,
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
            "70600494",
            {
                1: "7.00",
                2: "2.50",
                3: "3.60",
            },
            name="Smith's",
        ),
        make_store_result(
            "walmart",
            "walmart-1",
            {
                1: "8.00",
                2: "2.00",
                3: "4.20",
            },
            name="Walmart",
        ),
        make_store_result(
            "target",
            "target-1",
            {
                1: "9.00",
                2: "3.00",
                3: "3.00",
            },
            name="Target",
        ),
    ]


@pytest.mark.parametrize(
    "max_stores,expected_cost,expected_count,expected_plans",
    [
        (1, "15.60", 1, 3),
        (2, "14.60", 2, 6),
        (3, "14.00", 3, 7),
    ],
    ids=[
        "single-store",
        "two-stores",
        "three-stores",
    ],
)
def test_optimize_basket(
    store_results,
    max_stores,
    expected_cost,
    expected_count,
    expected_plans,
):

    result = optimize_basket(
        requirements=REQUIREMENTS,
        store_results=store_results,
        max_stores=max_stores,
    )

    assert isinstance(
        result,
        MultiStoreOptimizationResult,
    )

    assert result.is_complete is True
    assert result.best_plan is not None
    assert result.unavailable_requirements == ()
    assert result.currency == "USD"

    assert isinstance(
        result.best_plan,
        MultiStoreBasketPlan,
    )

    assert result.best_plan.total_cost == (
        Decimal(expected_cost)
    )

    assert result.best_plan.store_count == expected_count
    assert len(result.plans) == expected_plans
    assert len(result.best_plan.purchases) == 3


def test_two_store_product_selection(store_results):

    result = optimize_basket(
        REQUIREMENTS,
        store_results,
        max_stores=2,
    )

    purchases = {
        item.requirement.ingredient_id: item
        for item in result.best_plan.purchases
    }

    assert purchases[1].offer.location.retailer == (
        "kroger"
    )

    assert purchases[2].offer.location.retailer == (
        "walmart"
    )

    assert purchases[3].offer.location.retailer == (
        "kroger"
    )

    assert purchases[1].purchase.total_cost == (
        Decimal("7.00")
    )

    assert purchases[2].purchase.total_cost == (
        Decimal("4.00")
    )

    assert purchases[3].purchase.total_cost == (
        Decimal("3.60")
    )


def test_three_store_product_selection(store_results):

    result = optimize_basket(
        REQUIREMENTS,
        store_results,
        max_stores=3,
    )

    purchases = {
        item.requirement.ingredient_id: item
        for item in result.best_plan.purchases
    }

    assert purchases[1].offer.location.retailer == (
        "kroger"
    )

    assert purchases[2].offer.location.retailer == (
        "walmart"
    )

    assert purchases[3].offer.location.retailer == (
        "target"
    )


def test_plans_ranked_by_cost(store_results):

    result = optimize_basket(
        REQUIREMENTS,
        store_results,
        max_stores=3,
    )

    costs = [
        plan.total_cost
        for plan in result.plans
    ]

    assert costs == sorted(costs)

    assert costs == [
        Decimal("14.00"),
        Decimal("14.60"),
        Decimal("15.00"),
        Decimal("15.00"),
        Decimal("15.60"),
        Decimal("16.20"),
        Decimal("18.00"),
    ]


def test_best_plan_is_first_ranked_plan(store_results):

    result = optimize_basket(
        REQUIREMENTS,
        store_results,
        max_stores=3,
    )

    assert result.best_plan == result.plans[0]


def test_complete_plan_has_every_requirement(store_results):

    result = optimize_basket(
        REQUIREMENTS,
        store_results,
        max_stores=3,
    )

    for plan in result.plans:

        purchased_requirements = [
            item.requirement
            for item in plan.purchases
        ]

        assert purchased_requirements == REQUIREMENTS


def test_combines_incomplete_store_baskets():

    store_results = [
        make_store_result(
            "kroger",
            "1",
            {
                1: "7.00",
                3: "3.60",
            },
        ),
        make_store_result(
            "walmart",
            "2",
            {
                2: "2.00",
            },
        ),
    ]

    assert store_results[0].is_complete is False
    assert store_results[1].is_complete is False

    result = optimize_basket(
        REQUIREMENTS,
        store_results,
        max_stores=2,
    )

    assert result.is_complete is True
    assert result.best_plan.store_count == 2
    assert result.best_plan.total_cost == Decimal("14.60")


def test_store_limit_prevents_complete_basket():

    store_results = [
        make_store_result(
            "kroger",
            "1",
            {
                1: "7.00",
                3: "3.60",
            },
        ),
        make_store_result(
            "walmart",
            "2",
            {
                2: "2.00",
            },
        ),
    ]

    result = optimize_basket(
        REQUIREMENTS,
        store_results,
        max_stores=1,
    )

    assert result.is_complete is False
    assert result.best_plan is None
    assert result.plans == ()

    # Every ingredient is available somewhere,
    # but not within the allowed number of stores.
    assert result.unavailable_requirements == ()


def test_unavailable_ingredient():

    store_results = [
        make_store_result(
            "kroger",
            "1",
            {
                1: "7.00",
                2: "2.50",
            },
        ),
        make_store_result(
            "walmart",
            "2",
            {
                1: "8.00",
                2: "2.00",
            },
        ),
    ]

    result = optimize_basket(
        REQUIREMENTS,
        store_results,
        max_stores=2,
    )

    assert result.is_complete is False
    assert result.best_plan is None
    assert result.plans == ()
    assert result.unavailable_requirements == (EGGS,)


def test_no_available_stores():

    result = optimize_basket(
        REQUIREMENTS,
        [],
    )

    assert result.is_complete is False
    assert result.best_plan is None
    assert result.plans == ()

    assert result.unavailable_requirements == (
        tuple(REQUIREMENTS)
    )


def test_all_stores_without_offers():

    store_results = [
        make_store_result(
            "kroger",
            "1",
            {},
        ),
        make_store_result(
            "walmart",
            "2",
            {},
        ),
    ]

    result = optimize_basket(
        REQUIREMENTS,
        store_results,
    )

    assert result.is_complete is False

    assert result.unavailable_requirements == (
        tuple(REQUIREMENTS)
    )


def test_empty_basket():

    result = optimize_basket(
        [],
        [],
    )

    assert result.is_complete is True
    assert result.best_plan is not None
    assert result.best_plan.total_cost == Decimal("0")
    assert result.best_plan.store_count == 0
    assert result.best_plan.purchases == ()
    assert result.best_plan.locations == ()
    assert len(result.plans) == 1


def test_empty_basket_with_stores():

    store_results = [
        make_store_result(
            "kroger",
            "1",
            {},
            requirements=[],
        )
    ]

    result = optimize_basket(
        [],
        store_results,
    )

    assert result.is_complete is True
    assert result.best_plan.store_count == 0
    assert result.best_plan.total_cost == Decimal("0")


def test_unused_stores_removed():

    store_results = [
        make_store_result(
            "kroger",
            "1",
            {
                1: "5.00",
                2: "2.00",
                3: "3.00",
            },
        ),
        make_store_result(
            "walmart",
            "2",
            {
                1: "9.00",
                2: "4.00",
                3: "6.00",
            },
        ),
    ]

    result = optimize_basket(
        REQUIREMENTS,
        store_results,
        max_stores=2,
    )

    assert result.best_plan.store_count == 1
    assert result.best_plan.locations[0].retailer == (
        "kroger"
    )

    assert result.best_plan.total_cost == Decimal("12.00")


def test_duplicate_plans_removed():

    store_results = [
        make_store_result(
            "kroger",
            "1",
            {
                1: "5.00",
                2: "2.00",
                3: "3.00",
            },
        ),
        make_store_result(
            "walmart",
            "2",
            {
                1: "9.00",
                2: "4.00",
                3: "6.00",
            },
        ),
    ]

    result = optimize_basket(
        REQUIREMENTS,
        store_results,
        max_stores=2,
    )

    # Three combinations exist, but the combined
    # plan is identical to the cheaper single store.
    assert len(result.plans) == 2


def test_prefers_fewer_stores_when_costs_equal():

    store_results = [
        make_store_result(
            "kroger",
            "1",
            {
                1: "7.00",
                2: "2.50",
                3: "3.60",
            },
        ),
        make_store_result(
            "target",
            "2",
            {
                1: "7.00",
            },
        ),
        make_store_result(
            "walmart",
            "3",
            {
                2: "2.50",
                3: "3.60",
            },
        ),
    ]

    result = optimize_basket(
        REQUIREMENTS,
        store_results,
        max_stores=2,
    )

    assert result.best_plan.total_cost == Decimal("15.60")
    assert result.best_plan.store_count == 1

    assert any(
        plan.store_count == 2
        and plan.total_cost == Decimal("15.60")
        for plan in result.plans
    )


def test_deterministic_store_order(store_results):

    original = optimize_basket(
        REQUIREMENTS,
        store_results,
        max_stores=3,
    )

    reversed_result = optimize_basket(
        REQUIREMENTS,
        list(reversed(store_results)),
        max_stores=3,
    )

    assert original.plans == reversed_result.plans
    assert original.best_plan == reversed_result.best_plan


def test_same_retailer_different_locations():

    store_results = [
        make_store_result(
            "kroger",
            "store-1",
            {
                1: "7.00",
                2: "4.00",
                3: "3.60",
            },
        ),
        make_store_result(
            "kroger",
            "store-2",
            {
                1: "9.00",
                2: "2.00",
                3: "3.00",
            },
        ),
    ]

    result = optimize_basket(
        REQUIREMENTS,
        store_results,
        max_stores=2,
    )

    assert result.best_plan.store_count == 2

    assert result.best_plan.total_cost == (
        Decimal("14.00")
    )


def test_same_location_id_different_retailers():

    store_results = [
        make_store_result(
            "kroger",
            "100",
            {
                1: "7.00",
                3: "3.60",
            },
        ),
        make_store_result(
            "walmart",
            "100",
            {
                2: "2.00",
            },
        ),
    ]

    result = optimize_basket(
        REQUIREMENTS,
        store_results,
        max_stores=2,
    )

    assert result.is_complete is True
    assert result.best_plan.store_count == 2
    assert result.best_plan.total_cost == Decimal("14.60")


def test_duplicate_location_rejected(store_results):

    with pytest.raises(
        ValueError,
        match="Duplicate store location",
    ):
        optimize_basket(
            REQUIREMENTS,
            [store_results[0], store_results[0]],
        )


def test_currency_normalization(store_results):

    result = optimize_basket(
        REQUIREMENTS,
        store_results,
        currency=" usd ",
    )

    assert result.currency == "USD"
    assert result.best_plan.currency == "USD"


def test_currency_mismatch(store_results):

    euro_store = make_store_result(
        "target",
        "euro-store",
        {
            1: "9.00",
            2: "3.00",
            3: "3.00",
        },
        currency="EUR",
    )

    with pytest.raises(
        ValueError,
        match="Store result currency mismatch",
    ):
        optimize_basket(
            REQUIREMENTS,
            [store_results[0], euro_store],
        )


@pytest.mark.parametrize(
    "currency",
    ["", "   "],
)
def test_invalid_currency(currency):

    with pytest.raises(
        ValueError,
        match="Currency cannot be blank",
    ):
        optimize_basket(
            REQUIREMENTS,
            [],
            currency=currency,
        )


@pytest.mark.parametrize(
    "max_stores",
    [0, -1, 4, 10],
)
def test_invalid_max_stores(max_stores):

    with pytest.raises(
        ValueError,
        match="Maximum stores must be between 1 and 3",
    ):
        optimize_basket(
            REQUIREMENTS,
            [],
            max_stores=max_stores,
        )


def test_too_many_candidate_locations():

    store_results = [
        make_store_result(
            "kroger",
            str(index),
            {
                1: "7.00",
                2: "2.50",
                3: "3.60",
            },
        )
        for index in range(11)
    ]

    with pytest.raises(
        ValueError,
        match="Cannot evaluate more than 10 store locations",
    ):
        optimize_basket(
            REQUIREMENTS,
            store_results,
        )


def test_max_stores_exceeds_available_locations(store_results):

    result = optimize_basket(
        REQUIREMENTS,
        [store_results[0]],
        max_stores=3,
    )

    assert result.is_complete is True
    assert result.best_plan.store_count == 1
    assert len(result.plans) == 1


@pytest.mark.parametrize(
    "ingredient_id",
    [0, -1],
)
def test_invalid_ingredient_id(ingredient_id):

    requirement = BasketRequirement(
        ingredient_id,
        Decimal("100"),
        "gram",
    )

    with pytest.raises(
        ValueError,
        match="Ingredient ID must be greater than zero",
    ):
        optimize_basket(
            [requirement],
            [],
        )


@pytest.mark.parametrize(
    "quantity",
    [
        Decimal("0"),
        Decimal("-1"),
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ],
)
def test_invalid_quantity(quantity):

    requirement = BasketRequirement(
        1,
        quantity,
        "gram",
    )

    with pytest.raises(
        ValueError,
        match="Required quantity must be finite and greater than zero",
    ):
        optimize_basket(
            [requirement],
            [],
        )


@pytest.mark.parametrize(
    "unit",
    ["", "xyz"],
)
def test_invalid_unit(unit):

    requirement = BasketRequirement(
        1,
        Decimal("100"),
        unit,
    )

    with pytest.raises(ValueError):
        optimize_basket(
            [requirement],
            [],
        )


@pytest.mark.parametrize(
    "duplicate",
    [
        BasketRequirement(
            1,
            Decimal("250"),
            "gram",
        ),
        BasketRequirement(
            1,
            Decimal("0.25"),
            "kg",
        ),
    ],
    ids=[
        "same-unit",
        "compatible-unit",
    ],
)
def test_duplicate_requirements(duplicate):

    with pytest.raises(
        ValueError,
        match="Compatible ingredient requirements must be aggregated",
    ):
        optimize_basket(
            [RICE, duplicate],
            [],
        )


def test_store_result_requirements_mismatch(store_results):

    with pytest.raises(
        ValueError,
        match="Store result requirements do not match basket requirements",
    ):
        optimize_basket(
            [RICE],
            store_results,
        )


def test_store_result_missing_requirement(store_results):

    invalid_store = replace(
        store_results[0],
        purchases=store_results[0].purchases[:2],
    )

    with pytest.raises(
        ValueError,
        match="Store result requirements do not match basket requirements",
    ):
        optimize_basket(
            REQUIREMENTS,
            [invalid_store],
        )


def test_store_result_duplicate_purchase(store_results):

    invalid_store = replace(
        store_results[0],
        purchases=(
            store_results[0].purchases[0],
            store_results[0].purchases[0],
            store_results[0].purchases[2],
        ),
    )

    with pytest.raises(
        ValueError,
        match="Store result requirements do not match basket requirements",
    ):
        optimize_basket(
            REQUIREMENTS,
            [invalid_store],
        )


def test_purchase_location_mismatch(store_results):

    store = store_results[0]

    original_item = store.purchases[0]

    invalid_offer = replace(
        original_item.offer,
        location=store_results[1].location,
    )

    invalid_item = replace(
        original_item,
        offer=invalid_offer,
    )

    invalid_store = replace(
        store,
        purchases=(
            invalid_item,
            *store.purchases[1:],
        ),
    )

    with pytest.raises(
        ValueError,
        match="Purchase location does not match store result",
    ):
        optimize_basket(
            REQUIREMENTS,
            [invalid_store],
        )


@pytest.mark.parametrize(
    "cost",
    [
        Decimal("-1"),
        Decimal("NaN"),
        Decimal("Infinity"),
    ],
)
def test_invalid_purchase_cost(
    store_results,
    cost,
):

    store = store_results[0]

    original_item = store.purchases[0]

    invalid_purchase = replace(
        original_item.purchase,
        total_cost=cost,
    )

    invalid_item = replace(
        original_item,
        purchase=invalid_purchase,
    )

    invalid_store = replace(
        store,
        purchases=(
            invalid_item,
            *store.purchases[1:],
        ),
    )

    with pytest.raises(
        ValueError,
        match="Purchase cost must be finite and non-negative",
    ):
        optimize_basket(
            REQUIREMENTS,
            [invalid_store],
        )


def test_zero_cost_basket():

    store_results = [
        make_store_result(
            "kroger",
            "1",
            {
                1: "0",
                2: "0",
                3: "0",
            },
        )
    ]

    result = optimize_basket(
        REQUIREMENTS,
        store_results,
    )

    assert result.is_complete is True
    assert result.best_plan.total_cost == Decimal("0")


def test_result_collections_are_immutable(store_results):

    result = optimize_basket(
        REQUIREMENTS,
        store_results,
        max_stores=3,
    )

    assert isinstance(result.requirements, tuple)
    assert isinstance(result.store_results, tuple)
    assert isinstance(result.plans, tuple)

    assert isinstance(
        result.unavailable_requirements,
        tuple,
    )

    assert isinstance(
        result.best_plan.locations,
        tuple,
    )

    assert isinstance(
        result.best_plan.purchases,
        tuple,
    )