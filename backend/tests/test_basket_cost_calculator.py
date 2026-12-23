from datetime import datetime, timezone
from decimal import Decimal

import pytest

from backend.domain.basket_cost_calculator import (
    BasketRequirement,
    BasketItemPurchase,
    UnfulfilledBasketItem,
    StoreBasketResult,
    calculate_store_basket,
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

RICE = BasketRequirement(1, Decimal("750"), "gram")
MILK = BasketRequirement(2, Decimal("1.5"), "liter")
EGGS = BasketRequirement(3, Decimal("8"), "piece")


@pytest.fixture
def matcher():
    return InMemoryIngredientProductMatcher(
        mappings=[
            IngredientProductMapping(1, "kroger", "100"),
            IngredientProductMapping(1, "kroger", "101"),
            IngredientProductMapping(1, "kroger", "102"),
            IngredientProductMapping(2, "kroger", "200"),
            IngredientProductMapping(3, "kroger", "300"),
        ]
    )


def make_offer(
    product_id="100",
    name="Rice",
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
        observed_at=datetime.now(timezone.utc),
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


def test_calculate_complete_basket(matcher):

    offers = [
        make_offer("100", "Rice 500g", "500 g", "4.50"),
        make_offer("101", "Rice 1kg", "1 kg", "7.00"),
        make_offer("102", "Rice 2kg", "2 kg", "12.00"),
        make_offer("200", "Milk 1L", "1 L", "2.50"),
        make_offer("300", "Eggs 12ct", "12 ct", "3.60"),
    ]

    result = calculate_store_basket(
        requirements=[RICE, MILK, EGGS],
        location=LOCATION,
        offers=offers,
        matcher=matcher,
    )

    assert isinstance(result, StoreBasketResult)
    assert result.location == LOCATION
    assert result.currency == "USD"
    assert result.is_complete is True
    assert result.subtotal == Decimal("15.60")
    assert result.total_cost == Decimal("15.60")
    assert len(result.purchases) == 3
    assert result.unfulfilled_items == ()

    rice, milk, eggs = result.purchases

    assert isinstance(rice, BasketItemPurchase)

    assert rice.requirement == RICE
    assert rice.offer.product.product_id == "101"
    assert rice.purchase.package_count == 1
    assert rice.purchase.purchased_quantity == Decimal("1000")
    assert rice.purchase.surplus_quantity == Decimal("250")
    assert rice.purchase.total_cost == Decimal("7.00")

    assert milk.requirement == MILK
    assert milk.purchase.package_count == 2
    assert milk.purchase.purchased_quantity == Decimal("2")
    assert milk.purchase.surplus_quantity == Decimal("0.5")
    assert milk.purchase.total_cost == Decimal("5.00")

    assert eggs.requirement == EGGS
    assert eggs.purchase.package_count == 1
    assert eggs.purchase.purchased_quantity == Decimal("12")
    assert eggs.purchase.surplus_quantity == Decimal("4")
    assert eggs.purchase.total_cost == Decimal("3.60")


def test_selects_lowest_purchase_cost_not_unit_price(matcher):

    offers = [
        make_offer("100", "Rice 500g", "500 g", "4.50"),
        make_offer("101", "Rice 1kg", "1 kg", "7.00"),
        make_offer("102", "Rice 2kg", "2 kg", "12.00"),
    ]

    result = calculate_store_basket(
        [RICE],
        LOCATION,
        offers,
        matcher,
    )

    assert result.purchases[0].offer.product.product_id == "101"
    assert result.total_cost == Decimal("7.00")


def test_prefers_lower_surplus_when_costs_equal(matcher):

    offers = [
        make_offer("100", "Rice 2kg", "2 kg", "7.00"),
        make_offer("101", "Rice 1kg", "1 kg", "7.00"),
    ]

    result = calculate_store_basket(
        [RICE],
        LOCATION,
        offers,
        matcher,
    )

    assert result.purchases[0].offer.product.product_id == "101"
    assert result.purchases[0].purchase.surplus_quantity == (
        Decimal("250")
    )


def test_product_id_tie_breaker(matcher):

    offers = [
        make_offer("101"),
        make_offer("100"),
    ]

    result = calculate_store_basket(
        [RICE],
        LOCATION,
        offers,
        matcher,
    )

    assert result.purchases[0].offer.product.product_id == "100"


def test_item_id_tie_breaker(matcher):

    offers = [
        make_offer(item_id="002"),
        make_offer(item_id="001"),
    ]

    result = calculate_store_basket(
        [RICE],
        LOCATION,
        offers,
        matcher,
    )

    assert result.purchases[0].offer.item_id == "001"


def test_empty_basket(matcher):

    result = calculate_store_basket(
        [],
        LOCATION,
        [],
        matcher,
    )

    assert result.is_complete is True
    assert result.subtotal == Decimal("0")
    assert result.total_cost == Decimal("0")
    assert result.purchases == ()
    assert result.unfulfilled_items == ()


def test_missing_product_mapping(matcher):

    requirement = BasketRequirement(
        999,
        Decimal("500"),
        "gram",
    )

    result = calculate_store_basket(
        [requirement],
        LOCATION,
        [make_offer()],
        matcher,
    )

    assert result.is_complete is False
    assert result.total_cost is None
    assert result.subtotal == Decimal("0")
    assert result.purchases == ()
    assert len(result.unfulfilled_items) == 1

    item = result.unfulfilled_items[0]

    assert isinstance(item, UnfulfilledBasketItem)
    assert item.requirement == requirement
    assert item.reason == "No product mappings found"


def test_no_offers(matcher):

    result = calculate_store_basket(
        [RICE],
        LOCATION,
        [],
        matcher,
    )

    assert result.is_complete is False
    assert result.total_cost is None
    assert result.subtotal == Decimal("0")
    assert result.unfulfilled_items[0].reason == (
        "No eligible offers found"
    )


def test_partial_basket(matcher):

    result = calculate_store_basket(
        [RICE, MILK],
        LOCATION,
        [make_offer()],
        matcher,
    )

    assert result.is_complete is False
    assert result.total_cost is None
    assert result.subtotal == Decimal("7.00")
    assert len(result.purchases) == 1
    assert len(result.unfulfilled_items) == 1
    assert result.unfulfilled_items[0].requirement == MILK


def test_ignores_unmapped_products(matcher):

    offers = [
        make_offer("999", regular_price="1.00"),
        make_offer("100", regular_price="7.00"),
    ]

    result = calculate_store_basket(
        [RICE],
        LOCATION,
        offers,
        matcher,
    )

    assert result.total_cost == Decimal("7.00")
    assert result.purchases[0].offer.product.product_id == "100"


@pytest.mark.parametrize(
    "offer_kwargs",
    [
        pytest.param(
            {"retailer": "walmart"},
            id="wrong-product-retailer",
        ),
        pytest.param(
            {"location": OTHER_LOCATION},
            id="wrong-store-location",
        ),
        pytest.param(
            {
                "location": RetailerLocation(
                    retailer="walmart",
                    location_id=LOCATION.location_id,
                    name="Walmart",
                    postal_code="87111",
                )
            },
            id="wrong-location-retailer",
        ),
        pytest.param(
            {"currency": "EUR"},
            id="currency-mismatch",
        ),
        pytest.param(
            {"in_stock": False},
            id="out-of-stock",
        ),
        pytest.param(
            {"regular_price": None},
            id="missing-price",
        ),
        pytest.param(
            {"package_size": None},
            id="missing-package-size",
        ),
        pytest.param(
            {"package_size": "family pack"},
            id="invalid-package-size",
        ),
        pytest.param(
            {"package_size": "1 liter"},
            id="incompatible-unit",
        ),
        pytest.param(
            {"regular_price": "-1.00"},
            id="negative-price",
        ),
    ],
)
def test_excludes_invalid_offers(matcher, offer_kwargs):

    invalid_offer = make_offer(**offer_kwargs)

    result = calculate_store_basket(
        [RICE],
        LOCATION,
        [invalid_offer],
        matcher,
    )

    assert result.is_complete is False
    assert result.total_cost is None
    assert result.purchases == ()
    assert result.unfulfilled_items[0].reason == (
        "No eligible offers found"
    )


def test_invalid_offer_does_not_block_valid_offer(matcher):

    offers = [
        make_offer(
            "100",
            package_size="family pack",
        ),
        make_offer(
            "101",
            regular_price="8.00",
        ),
    ]

    result = calculate_store_basket(
        [RICE],
        LOCATION,
        offers,
        matcher,
    )

    assert result.is_complete is True
    assert result.total_cost == Decimal("8.00")
    assert result.purchases[0].offer.product.product_id == "101"


@pytest.mark.parametrize(
    "allow_unknown_stock,expected_complete",
    [
        (True, True),
        (False, False),
    ],
    ids=[
        "unknown-stock-allowed",
        "unknown-stock-disallowed",
    ],
)
def test_unknown_stock(
    matcher,
    allow_unknown_stock,
    expected_complete,
):

    result = calculate_store_basket(
        [RICE],
        LOCATION,
        [make_offer(in_stock=None)],
        matcher,
        allow_unknown_stock=allow_unknown_stock,
    )

    assert result.is_complete is expected_complete

    if expected_complete:
        assert result.total_cost == Decimal("7.00")
    else:
        assert result.total_cost is None


@pytest.mark.parametrize(
    "allow_promotional,expected_cost",
    [
        (True, Decimal("6.00")),
        (False, Decimal("7.00")),
    ],
    ids=[
        "promotion-enabled",
        "promotion-disabled",
    ],
)
def test_promotional_price(
    matcher,
    allow_promotional,
    expected_cost,
):

    result = calculate_store_basket(
        [RICE],
        LOCATION,
        [
            make_offer(
                regular_price="7.00",
                promotional_price="6.00",
            )
        ],
        matcher,
        allow_promotional=allow_promotional,
    )

    assert result.total_cost == expected_cost


def test_currency_normalization(matcher):

    result = calculate_store_basket(
        [RICE],
        LOCATION,
        [make_offer(currency=" usd ")],
        matcher,
        currency=" usd ",
    )

    assert result.currency == "USD"
    assert result.total_cost == Decimal("7.00")


def test_zero_price(matcher):

    result = calculate_store_basket(
        [RICE],
        LOCATION,
        [make_offer(regular_price="0.00")],
        matcher,
    )

    assert result.is_complete is True
    assert result.total_cost == Decimal("0.00")


@pytest.mark.parametrize(
    "ingredient_id",
    [0, -1],
)
def test_invalid_ingredient_id(matcher, ingredient_id):

    requirement = BasketRequirement(
        ingredient_id,
        Decimal("750"),
        "gram",
    )

    with pytest.raises(
        ValueError,
        match="Ingredient ID must be greater than zero",
    ):
        calculate_store_basket(
            [requirement],
            LOCATION,
            [],
            matcher,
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
def test_invalid_quantity(matcher, quantity):

    requirement = BasketRequirement(
        1,
        quantity,
        "gram",
    )

    with pytest.raises(
        ValueError,
        match="Required quantity must be finite and greater than zero",
    ):
        calculate_store_basket(
            [requirement],
            LOCATION,
            [],
            matcher,
        )


@pytest.mark.parametrize(
    "unit",
    ["", "xyz"],
)
def test_invalid_unit(matcher, unit):

    requirement = BasketRequirement(
        1,
        Decimal("750"),
        unit,
    )

    with pytest.raises(ValueError):
        calculate_store_basket(
            [requirement],
            LOCATION,
            [],
            matcher,
        )


@pytest.mark.parametrize(
    "currency",
    ["", "   "],
)
def test_invalid_currency(matcher, currency):

    with pytest.raises(
        ValueError,
        match="Currency cannot be blank",
    ):
        calculate_store_basket(
            [RICE],
            LOCATION,
            [],
            matcher,
            currency=currency,
        )


@pytest.mark.parametrize(
    "second_requirement",
    [
        BasketRequirement(1, Decimal("250"), "gram"),
        BasketRequirement(1, Decimal("0.25"), "kg"),
    ],
    ids=[
        "same-unit",
        "compatible-unit",
    ],
)
def test_duplicate_compatible_requirements(
    matcher,
    second_requirement,
):

    with pytest.raises(
        ValueError,
        match="Compatible ingredient requirements must be aggregated",
    ):
        calculate_store_basket(
            [RICE, second_requirement],
            LOCATION,
            [make_offer()],
            matcher,
        )


def test_incompatible_dimensions_remain_separate(matcher):

    volume_requirement = BasketRequirement(
        1,
        Decimal("1"),
        "liter",
    )

    offers = [
        make_offer(
            "100",
            package_size="1 kg",
        ),
        make_offer(
            "101",
            package_size="1 L",
            regular_price="3.00",
        ),
    ]

    result = calculate_store_basket(
        [RICE, volume_requirement],
        LOCATION,
        offers,
        matcher,
    )

    assert result.is_complete is True
    assert len(result.purchases) == 2
    assert result.total_cost == Decimal("10.00")


def test_decimal_precision(matcher):

    requirement = BasketRequirement(
        1,
        Decimal("300"),
        "gram",
    )

    result = calculate_store_basket(
        [requirement],
        LOCATION,
        [
            make_offer(
                package_size="100 g",
                regular_price="0.10",
            )
        ],
        matcher,
    )

    purchase = result.purchases[0].purchase

    assert purchase.package_count == 3
    assert purchase.surplus_quantity == Decimal("0")
    assert result.total_cost == Decimal("0.30")


def test_result_collections_are_immutable(matcher):

    result = calculate_store_basket(
        [RICE],
        LOCATION,
        [make_offer()],
        matcher,
    )

    assert isinstance(result.purchases, tuple)
    assert isinstance(result.unfulfilled_items, tuple)