from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from backend.domain.basket_cost_calculator import (
    BasketRequirement,
    BasketItemPurchase,
    UnfulfilledBasketItem,
    StoreBasketResult,
    calculate_store_basket,
    calculate_store_basket_from_accepted_offers,
)

from backend.domain.ingredient_product_matcher import (
    IngredientProductMapping,
    InMemoryIngredientProductMatcher,
)

from backend.integrations.retailers.models import (
    RetailerLocation,
    RetailerProduct,
    RetailerOffer,
)


LOCATION = RetailerLocation(
    retailer="kroger",
    location_id="70600494",
    name="Smith's Eubank",
    postal_code="87111",
)

OTHER_LOCATION = RetailerLocation(
    retailer="kroger",
    location_id="70600439",
    name="Smith's Tramway",
    postal_code="87111",
)

RICE = BasketRequirement(
    ingredient_id=1,
    quantity=Decimal("750"),
    unit="gram",
)

MILK = BasketRequirement(
    ingredient_id=2,
    quantity=Decimal("1.5"),
    unit="liter",
)

EGGS = BasketRequirement(
    ingredient_id=3,
    quantity=Decimal("8"),
    unit="piece",
)


def make_offer(
    product_id="100",
    name="Test Product",
    package_size="1 kg",
    regular_price="7.00",
    promotional_price=None,
    location=LOCATION,
    retailer="kroger",
    currency="USD",
    in_stock=True,
    item_id=None,
):

    return RetailerOffer(
        product=RetailerProduct(
            retailer=retailer,
            product_id=product_id,
            name=name,
            package_size=package_size,
        ),
        location=location,
        observed_at=datetime(
            2026,
            1,
            1,
            tzinfo=timezone.utc,
        ),
        regular_price=(
            Decimal(regular_price)
            if regular_price is not None
            else None
        ),
        promotional_price=(
            Decimal(promotional_price)
            if promotional_price is not None
            else None
        ),
        currency=currency,
        in_stock=in_stock,
        item_id=item_id,
    )


def test_complete_agentic_basket():

    rice_offer = make_offer(
        product_id="100",
        name="Rice",
        package_size="1 kg",
        regular_price="7.00",
    )

    milk_offer = make_offer(
        product_id="200",
        name="Milk",
        package_size="1 L",
        regular_price="2.50",
    )

    egg_offer = make_offer(
        product_id="300",
        name="Eggs",
        package_size="12 ct",
        regular_price="3.60",
    )

    result = calculate_store_basket_from_accepted_offers(
        requirements=[RICE, MILK, EGGS],
        location=LOCATION,
        accepted_offers={
            RICE: (rice_offer,),
            MILK: (milk_offer,),
            EGGS: (egg_offer,),
        },
    )

    assert isinstance(result, StoreBasketResult)

    assert result.location == LOCATION

    assert result.currency == "USD"

    assert result.is_complete is True

    assert result.subtotal == Decimal("15.60")

    assert result.total_cost == Decimal("15.60")

    assert result.unfulfilled_items == ()

    assert len(result.purchases) == 3

    rice, milk, eggs = result.purchases

    assert isinstance(rice, BasketItemPurchase)

    assert rice.requirement == RICE

    assert rice.offer == rice_offer

    assert rice.purchase.package_count == 1

    assert rice.purchase.purchased_quantity == Decimal(
        "1000"
    )

    assert rice.purchase.surplus_quantity == Decimal(
        "250"
    )

    assert rice.purchase.total_cost == Decimal("7.00")

    assert milk.requirement == MILK

    assert milk.offer == milk_offer

    assert milk.purchase.package_count == 2

    assert milk.purchase.purchased_quantity == Decimal(
        "2"
    )

    assert milk.purchase.surplus_quantity == Decimal(
        "0.5"
    )

    assert milk.purchase.total_cost == Decimal("5.00")

    assert eggs.requirement == EGGS

    assert eggs.offer == egg_offer

    assert eggs.purchase.package_count == 1

    assert eggs.purchase.purchased_quantity == Decimal(
        "12"
    )

    assert eggs.purchase.surplus_quantity == Decimal(
        "4"
    )

    assert eggs.purchase.total_cost == Decimal("3.60")


def test_selects_lowest_actual_purchase_cost():

    offers = (
        make_offer(
            product_id="100",
            package_size="500 g",
            regular_price="4.50",
        ),
        make_offer(
            product_id="101",
            package_size="1 kg",
            regular_price="7.00",
        ),
        make_offer(
            product_id="102",
            package_size="2 kg",
            regular_price="12.00",
        ),
    )

    result = calculate_store_basket_from_accepted_offers(
        requirements=[RICE],
        location=LOCATION,
        accepted_offers={
            RICE: offers,
        },
    )

    selected = result.purchases[0]

    assert selected.offer.product.product_id == "101"

    assert selected.purchase.total_cost == Decimal(
        "7.00"
    )


def test_selection_is_not_based_on_offer_order():

    expensive = make_offer(
        product_id="100",
        regular_price="10.00",
    )

    cheap = make_offer(
        product_id="101",
        regular_price="5.00",
    )

    first_result = (
        calculate_store_basket_from_accepted_offers(
            requirements=[RICE],
            location=LOCATION,
            accepted_offers={
                RICE: (expensive, cheap),
            },
        )
    )

    second_result = (
        calculate_store_basket_from_accepted_offers(
            requirements=[RICE],
            location=LOCATION,
            accepted_offers={
                RICE: (cheap, expensive),
            },
        )
    )

    assert first_result == second_result

    assert first_result.purchases[0].offer == cheap


def test_preserves_requirement_offer_relationship():

    first_requirement = BasketRequirement(
        ingredient_id=10,
        quantity=Decimal("750"),
        unit="gram",
    )

    second_requirement = BasketRequirement(
        ingredient_id=20,
        quantity=Decimal("750"),
        unit="gram",
    )

    first_offer = make_offer(
        product_id="100",
        name="First Ingredient Product",
        regular_price="7.00",
    )

    second_offer = make_offer(
        product_id="200",
        name="Second Ingredient Product",
        regular_price="2.00",
    )

    result = calculate_store_basket_from_accepted_offers(
        requirements=[
            first_requirement,
            second_requirement,
        ],
        location=LOCATION,
        accepted_offers={
            first_requirement: (first_offer,),
            second_requirement: (second_offer,),
        },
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

    assert result.total_cost == Decimal("9.00")


def test_does_not_use_offers_for_unrequested_requirement():

    result = calculate_store_basket_from_accepted_offers(
        requirements=[RICE],
        location=LOCATION,
        accepted_offers={
            MILK: (
                make_offer(
                    regular_price="1.00",
                ),
            ),
        },
    )

    assert result.is_complete is False

    assert result.purchases == ()

    assert len(result.unfulfilled_items) == 1

    assert result.unfulfilled_items[0].requirement == (
        RICE
    )

    assert result.unfulfilled_items[0].reason == (
        "No accepted product offers found"
    )


def test_same_ingredient_different_units():

    weight_requirement = BasketRequirement(
        ingredient_id=10,
        quantity=Decimal("750"),
        unit="gram",
    )

    volume_requirement = BasketRequirement(
        ingredient_id=10,
        quantity=Decimal("1.5"),
        unit="liter",
    )

    weight_offer = make_offer(
        product_id="100",
        package_size="1 kg",
        regular_price="7.00",
    )

    volume_offer = make_offer(
        product_id="101",
        package_size="1 L",
        regular_price="2.50",
    )

    result = calculate_store_basket_from_accepted_offers(
        requirements=[
            weight_requirement,
            volume_requirement,
        ],
        location=LOCATION,
        accepted_offers={
            weight_requirement: (weight_offer,),
            volume_requirement: (volume_offer,),
        },
    )

    assert result.is_complete is True

    assert result.purchases[0].offer == weight_offer

    assert result.purchases[1].offer == volume_offer

    assert result.total_cost == Decimal("12.00")


def test_does_not_reuse_offers_for_different_quantity():

    different_requirement = BasketRequirement(
        ingredient_id=RICE.ingredient_id,
        quantity=Decimal("1500"),
        unit=RICE.unit,
    )

    result = calculate_store_basket_from_accepted_offers(
        requirements=[different_requirement],
        location=LOCATION,
        accepted_offers={
            RICE: (make_offer(),),
        },
    )

    assert result.is_complete is False

    assert result.purchases == ()

    assert result.unfulfilled_items[0].requirement == (
        different_requirement
    )


def test_equivalent_requirement_object_can_find_offers():

    equivalent_requirement = BasketRequirement(
        ingredient_id=RICE.ingredient_id,
        quantity=RICE.quantity,
        unit=RICE.unit,
    )

    offer = make_offer()

    result = calculate_store_basket_from_accepted_offers(
        requirements=[equivalent_requirement],
        location=LOCATION,
        accepted_offers={
            RICE: (offer,),
        },
    )

    assert equivalent_requirement is not RICE

    assert equivalent_requirement == RICE

    assert result.is_complete is True

    assert result.purchases[0].offer == offer


def test_missing_accepted_offers():

    result = calculate_store_basket_from_accepted_offers(
        requirements=[RICE],
        location=LOCATION,
        accepted_offers={},
    )

    assert result.is_complete is False

    assert result.total_cost is None

    assert result.subtotal == Decimal("0")

    assert result.purchases == ()

    assert result.unfulfilled_items == (
        UnfulfilledBasketItem(
            requirement=RICE,
            reason="No accepted product offers found",
        ),
    )


def test_empty_accepted_offers():

    result = calculate_store_basket_from_accepted_offers(
        requirements=[RICE],
        location=LOCATION,
        accepted_offers={
            RICE: (),
        },
    )

    assert result.is_complete is False

    assert result.total_cost is None

    assert result.purchases == ()

    assert result.unfulfilled_items[0].reason == (
        "No accepted product offers found"
    )


def test_partial_basket():

    rice_offer = make_offer(
        regular_price="7.00",
    )

    result = calculate_store_basket_from_accepted_offers(
        requirements=[RICE, MILK],
        location=LOCATION,
        accepted_offers={
            RICE: (rice_offer,),
        },
    )

    assert result.is_complete is False

    assert result.subtotal == Decimal("7.00")

    assert result.total_cost is None

    assert len(result.purchases) == 1

    assert len(result.unfulfilled_items) == 1

    assert result.purchases[0].requirement == RICE

    assert result.unfulfilled_items[0].requirement == MILK


def test_empty_basket():

    result = calculate_store_basket_from_accepted_offers(
        requirements=[],
        location=LOCATION,
        accepted_offers={},
    )

    assert result.is_complete is True

    assert result.purchases == ()

    assert result.unfulfilled_items == ()

    assert result.subtotal == Decimal("0")

    assert result.total_cost == Decimal("0")


@pytest.mark.parametrize(
    "offer",
    [
        make_offer(
            retailer="other-retailer",
        ),
        make_offer(
            location=OTHER_LOCATION,
        ),
        make_offer(
            location=replace(
                LOCATION,
                retailer="other-retailer",
            ),
        ),
        make_offer(
            currency="EUR",
        ),
        make_offer(
            in_stock=False,
        ),
        make_offer(
            regular_price=None,
        ),
        make_offer(
            package_size=None,
        ),
        make_offer(
            package_size="invalid package size",
        ),
        make_offer(
            package_size="1 L",
        ),
    ],
    ids=[
        "wrong-product-retailer",
        "wrong-store-location",
        "wrong-location-retailer",
        "currency-mismatch",
        "out-of-stock",
        "missing-price",
        "missing-package-size",
        "invalid-package-size",
        "incompatible-package-unit",
    ],
)
def test_excludes_invalid_accepted_offers(offer):

    result = calculate_store_basket_from_accepted_offers(
        requirements=[RICE],
        location=LOCATION,
        accepted_offers={
            RICE: (offer,),
        },
    )

    assert result.is_complete is False

    assert result.total_cost is None

    assert result.purchases == ()

    assert len(result.unfulfilled_items) == 1

    assert result.unfulfilled_items[0].reason == (
        "No eligible offers found"
    )


def test_selects_valid_offer_when_invalid_offers_exist():

    invalid_offer = make_offer(
        product_id="100",
        regular_price="1.00",
        location=OTHER_LOCATION,
    )

    valid_offer = make_offer(
        product_id="101",
        regular_price="7.00",
    )

    result = calculate_store_basket_from_accepted_offers(
        requirements=[RICE],
        location=LOCATION,
        accepted_offers={
            RICE: (
                invalid_offer,
                valid_offer,
            ),
        },
    )

    assert result.is_complete is True

    assert result.purchases[0].offer == valid_offer

    assert result.total_cost == Decimal("7.00")


@pytest.mark.parametrize(
    "allow_unknown_stock, expected_complete",
    [
        (True, True),
        (False, False),
    ],
)
def test_unknown_stock_policy(
    allow_unknown_stock,
    expected_complete,
):

    offer = make_offer(
        in_stock=None,
    )

    result = calculate_store_basket_from_accepted_offers(
        requirements=[RICE],
        location=LOCATION,
        accepted_offers={
            RICE: (offer,),
        },
        allow_unknown_stock=allow_unknown_stock,
    )

    assert result.is_complete is expected_complete

    if expected_complete:

        assert result.purchases[0].offer == offer

    else:

        assert result.purchases == ()


@pytest.mark.parametrize(
    "allow_promotional, expected_cost",
    [
        (True, Decimal("5.00")),
        (False, Decimal("7.00")),
    ],
)
def test_promotional_price_policy(
    allow_promotional,
    expected_cost,
):

    offer = make_offer(
        regular_price="7.00",
        promotional_price="5.00",
    )

    result = calculate_store_basket_from_accepted_offers(
        requirements=[RICE],
        location=LOCATION,
        accepted_offers={
            RICE: (offer,),
        },
        allow_promotional=allow_promotional,
    )

    assert result.is_complete is True

    assert result.total_cost == expected_cost


def test_promotional_policy_affects_product_selection():

    promotional_offer = make_offer(
        product_id="100",
        regular_price="10.00",
        promotional_price="4.00",
    )

    regular_offer = make_offer(
        product_id="101",
        regular_price="6.00",
    )

    accepted_offers = {
        RICE: (
            promotional_offer,
            regular_offer,
        ),
    }

    promotional_result = (
        calculate_store_basket_from_accepted_offers(
            requirements=[RICE],
            location=LOCATION,
            accepted_offers=accepted_offers,
            allow_promotional=True,
        )
    )

    regular_result = (
        calculate_store_basket_from_accepted_offers(
            requirements=[RICE],
            location=LOCATION,
            accepted_offers=accepted_offers,
            allow_promotional=False,
        )
    )

    assert promotional_result.purchases[0].offer == (
        promotional_offer
    )

    assert promotional_result.total_cost == Decimal(
        "4.00"
    )

    assert regular_result.purchases[0].offer == (
        regular_offer
    )

    assert regular_result.total_cost == Decimal(
        "6.00"
    )


@pytest.mark.parametrize(
    "currency",
    [
        "USD",
        "usd",
        " UsD ",
    ],
)
def test_currency_normalization(currency):

    result = calculate_store_basket_from_accepted_offers(
        requirements=[RICE],
        location=LOCATION,
        accepted_offers={
            RICE: (make_offer(),),
        },
        currency=currency,
    )

    assert result.currency == "USD"

    assert result.is_complete is True


def test_non_default_currency():

    offer = make_offer(
        currency="EUR",
    )

    result = calculate_store_basket_from_accepted_offers(
        requirements=[RICE],
        location=LOCATION,
        accepted_offers={
            RICE: (offer,),
        },
        currency="EUR",
    )

    assert result.currency == "EUR"

    assert result.is_complete is True


def test_retailer_normalization():

    offer = make_offer(
        retailer=" KROGER ",
        location=replace(
            LOCATION,
            retailer="Kroger",
        ),
    )

    result = calculate_store_basket_from_accepted_offers(
        requirements=[RICE],
        location=LOCATION,
        accepted_offers={
            RICE: (offer,),
        },
    )

    assert result.is_complete is True

    assert result.purchases[0].offer == offer


def test_equal_cost_prefers_lower_surplus():

    larger_package = make_offer(
        product_id="100",
        package_size="2 kg",
        regular_price="7.00",
    )

    smaller_package = make_offer(
        product_id="101",
        package_size="1 kg",
        regular_price="7.00",
    )

    result = calculate_store_basket_from_accepted_offers(
        requirements=[RICE],
        location=LOCATION,
        accepted_offers={
            RICE: (
                larger_package,
                smaller_package,
            ),
        },
    )

    assert result.purchases[0].offer == smaller_package

    assert result.purchases[0].purchase.surplus_quantity == (
        Decimal("250")
    )


def test_product_id_tie_breaker():

    first_offer = make_offer(
        product_id="101",
    )

    second_offer = make_offer(
        product_id="100",
    )

    result = calculate_store_basket_from_accepted_offers(
        requirements=[RICE],
        location=LOCATION,
        accepted_offers={
            RICE: (
                first_offer,
                second_offer,
            ),
        },
    )

    assert result.purchases[0].offer == second_offer


def test_item_id_tie_breaker():

    first_offer = make_offer(
        item_id="B",
    )

    second_offer = make_offer(
        item_id="A",
    )

    result = calculate_store_basket_from_accepted_offers(
        requirements=[RICE],
        location=LOCATION,
        accepted_offers={
            RICE: (
                first_offer,
                second_offer,
            ),
        },
    )

    assert result.purchases[0].offer == second_offer


def test_missing_item_id_tie_breaker():

    first_offer = make_offer(
        item_id="A",
    )

    second_offer = make_offer(
        item_id=None,
    )

    result = calculate_store_basket_from_accepted_offers(
        requirements=[RICE],
        location=LOCATION,
        accepted_offers={
            RICE: (
                first_offer,
                second_offer,
            ),
        },
    )

    assert result.purchases[0].offer == second_offer


@pytest.mark.parametrize(
    "ingredient_id",
    [
        0,
        -1,
        -100,
    ],
)
def test_invalid_ingredient_id(ingredient_id):

    requirement = BasketRequirement(
        ingredient_id=ingredient_id,
        quantity=Decimal("750"),
        unit="gram",
    )

    with pytest.raises(
        ValueError,
        match="Ingredient ID must be greater than zero",
    ):

        calculate_store_basket_from_accepted_offers(
            requirements=[requirement],
            location=LOCATION,
            accepted_offers={},
        )


@pytest.mark.parametrize(
    "quantity",
    [
        Decimal("0"),
        Decimal("-1"),
        Decimal("-0.01"),
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ],
)
def test_invalid_required_quantity(quantity):

    requirement = BasketRequirement(
        ingredient_id=1,
        quantity=quantity,
        unit="gram",
    )

    with pytest.raises(
        ValueError,
        match=(
            "Required quantity must be finite "
            "and greater than zero"
        ),
    ):

        calculate_store_basket_from_accepted_offers(
            requirements=[requirement],
            location=LOCATION,
            accepted_offers={},
        )


@pytest.mark.parametrize(
    "unit",
    [
        "",
        " ",
        "invalid-unit",
    ],
)
def test_invalid_requirement_unit(unit):

    requirement = BasketRequirement(
        ingredient_id=1,
        quantity=Decimal("750"),
        unit=unit,
    )

    with pytest.raises(ValueError):

        calculate_store_basket_from_accepted_offers(
            requirements=[requirement],
            location=LOCATION,
            accepted_offers={},
        )


@pytest.mark.parametrize(
    "currency",
    [
        "",
        " ",
        "\t",
        "\n",
    ],
)
def test_blank_currency(currency):

    with pytest.raises(
        ValueError,
        match="Currency cannot be blank",
    ):

        calculate_store_basket_from_accepted_offers(
            requirements=[RICE],
            location=LOCATION,
            accepted_offers={},
            currency=currency,
        )


def test_duplicate_requirements():

    with pytest.raises(
        ValueError,
        match=(
            "Compatible ingredient requirements "
            "must be aggregated"
        ),
    ):

        calculate_store_basket_from_accepted_offers(
            requirements=[RICE, RICE],
            location=LOCATION,
            accepted_offers={
                RICE: (make_offer(),),
            },
        )


def test_compatible_requirements_must_be_aggregated():

    first_requirement = BasketRequirement(
        ingredient_id=1,
        quantity=Decimal("750"),
        unit="gram",
    )

    second_requirement = BasketRequirement(
        ingredient_id=1,
        quantity=Decimal("1"),
        unit="kg",
    )

    with pytest.raises(
        ValueError,
        match=(
            "Compatible ingredient requirements "
            "must be aggregated"
        ),
    ):

        calculate_store_basket_from_accepted_offers(
            requirements=[
                first_requirement,
                second_requirement,
            ],
            location=LOCATION,
            accepted_offers={},
        )


def test_does_not_modify_inputs():

    offer = make_offer()

    requirements = [RICE, MILK]

    accepted_offers = {
        RICE: (offer,),
        MILK: (),
    }

    original_requirements = requirements.copy()

    original_accepted_offers = accepted_offers.copy()

    calculate_store_basket_from_accepted_offers(
        requirements=requirements,
        location=LOCATION,
        accepted_offers=accepted_offers,
    )

    assert requirements == original_requirements

    assert accepted_offers == original_accepted_offers


def test_preserves_requirement_order():

    rice_offer = make_offer(
        product_id="100",
    )

    milk_offer = make_offer(
        product_id="200",
        package_size="1 L",
        regular_price="2.50",
    )

    result = calculate_store_basket_from_accepted_offers(
        requirements=[MILK, RICE],
        location=LOCATION,
        accepted_offers={
            RICE: (rice_offer,),
            MILK: (milk_offer,),
        },
    )

    assert tuple(
        purchase.requirement
        for purchase in result.purchases
    ) == (
        MILK,
        RICE,
    )


@pytest.mark.parametrize(
    "allow_promotional",
    [
        True,
        False,
    ],
)
def test_agentic_and_traditional_workflows_are_equivalent(
    allow_promotional,
):

    rice_offer = make_offer(
        product_id="100",
        package_size="1 kg",
        regular_price="7.00",
        promotional_price="6.00",
    )

    milk_offer = make_offer(
        product_id="200",
        package_size="1 L",
        regular_price="2.50",
    )

    matcher = InMemoryIngredientProductMatcher(
        mappings=[
            IngredientProductMapping(
                1,
                "kroger",
                "100",
            ),
            IngredientProductMapping(
                2,
                "kroger",
                "200",
            ),
        ],
    )

    traditional_result = calculate_store_basket(
        requirements=[RICE, MILK],
        location=LOCATION,
        offers=[
            rice_offer,
            milk_offer,
        ],
        matcher=matcher,
        allow_promotional=allow_promotional,
    )

    agentic_result = (
        calculate_store_basket_from_accepted_offers(
            requirements=[RICE, MILK],
            location=LOCATION,
            accepted_offers={
                RICE: (rice_offer,),
                MILK: (milk_offer,),
            },
            allow_promotional=allow_promotional,
        )
    )

    assert traditional_result == agentic_result