from datetime import datetime, timezone
from decimal import Decimal

import pytest

from backend.integrations.retailers.models import (
    RetailerLocation,
    RetailerProduct,
    RetailerOffer,
)

from backend.services.price_comparison import (
    ComparedOffer,
    ExcludedOffer,
    PriceComparisonResult,
    compare_offers,
)


@pytest.fixture
def make_offer():

    def factory(
        product_id="001",
        location_id="100",
        size="1 gal",
        price="5.49",
        promo=None,
        currency="USD",
        in_stock=True,
    ):

        return RetailerOffer(
            product=RetailerProduct(
                retailer="kroger",
                product_id=product_id,
                name="Milk",
                package_size=size,
            ),
            location=RetailerLocation(
                retailer="kroger",
                location_id=location_id,
                name=f"Store {location_id}",
                postal_code="87111",
            ),
            regular_price=(
                Decimal(price) if price is not None else None
            ),
            promotional_price=(
                Decimal(promo) if promo is not None else None
            ),
            currency=currency,
            in_stock=in_stock,
            observed_at=datetime(
                2026, 12, 19, tzinfo=timezone.utc
            ),
        )

    return factory
    

def test_compare_offers_ranks_by_unit_price(make_offer):

    offers = [
        make_offer(
            product_id="001",
            location_id="100",
            size="1/2 gal",
            price="3.29",
        ),
        make_offer(
            product_id="002",
            location_id="200",
            size="96 fl oz",
            price="4.50",
        ),
        make_offer(
            product_id="003",
            location_id="300",
            size="1 gal",
            price="5.49",
        ),
    ]

    original_offers = offers.copy()

    result = compare_offers(
        offers,
        target_unit="gal",
    )

    assert isinstance(result, PriceComparisonResult)

    assert result.target_unit == "gallon"
    assert result.currency == "USD"
    assert len(result.ranked_offers) == 3
    assert len(result.excluded_offers) == 0

    assert [
        item.offer.product.product_id
        for item in result.ranked_offers
    ] == ["003", "002", "001"]

    assert [
        item.unit_price.amount
        for item in result.ranked_offers
    ] == [
        Decimal("5.49"),
        Decimal("6.00"),
        Decimal("6.58"),
    ]

    assert offers == original_offers


@pytest.mark.parametrize(
    "allow_promotional,expected_order",
    [
        (True, ["001", "002"]),
        (False, ["002", "001"]),
    ],
    ids=[
        "promotion-enabled",
        "promotion-disabled",
    ],
)
def test_compare_offers_promotional_pricing(
    make_offer,
    allow_promotional,
    expected_order,
):
    offers = [
        make_offer(
            product_id="001",
            price="6.00",
            promo="4.00",
        ),
        make_offer(
            product_id="002",
            price="5.00",
        ),
    ]

    result = compare_offers(
        offers,
        target_unit="gal",
        allow_promotional=allow_promotional,
    )

    assert [
        item.offer.product.product_id
        for item in result.ranked_offers
    ] == expected_order


@pytest.mark.parametrize(
    "offer_kwargs,expected_reason",
    [
        (
            {"currency": "EUR"},
            "Currency mismatch",
        ),
        (
            {"in_stock": False},
            "Product is out of stock",
        ),
        (
            {"price": None},
            "Price or package size unavailable",
        ),
        (
            {"size": None},
            "Price or package size unavailable",
        ),
        (
            {"size": "family pack"},
            "Invalid package size",
        ),
        (
            {"size": "500 g"},
            None,
        ),
        (
            {"size": "500 xyz"},
            "Unsupported unit",
        ),
        (
            {"price": "-1"},
            "Price must be finite and non-negative",
        ),
    ],
    ids=[
        "currency-mismatch",
        "out-of-stock",
        "missing-price",
        "missing-package-size",
        "invalid-package-format",
        "incompatible-dimension",
        "unsupported-unit",
        "invalid-price",
    ],
)
def test_compare_offers_excludes_invalid_offer(
    make_offer,
    offer_kwargs,
    expected_reason,
):
    valid_offer = make_offer(product_id="001")

    invalid_offer = make_offer(
        product_id="002",
        **offer_kwargs,
    )

    result = compare_offers(
        [valid_offer, invalid_offer],
        target_unit="gal",
    )

    assert len(result.ranked_offers) == 1
    assert len(result.excluded_offers) == 1

    assert isinstance(
        result.ranked_offers[0],
        ComparedOffer,
    )

    excluded = result.excluded_offers[0]

    assert isinstance(excluded, ExcludedOffer)
    assert excluded.offer == invalid_offer
    assert excluded.reason

    if expected_reason is not None:
        assert expected_reason in excluded.reason

@pytest.mark.parametrize(
    "allow_unknown_stock,expected_ranked,expected_excluded",
    [
        (True, 1, 0),
        (False, 0, 1),
    ],
)
def test_compare_offers_unknown_stock(
    make_offer,
    allow_unknown_stock,
    expected_ranked,
    expected_excluded,
):
    offer = make_offer(in_stock=None)

    result = compare_offers(
        [offer],
        target_unit="gal",
        allow_unknown_stock=allow_unknown_stock,
    )

    assert len(result.ranked_offers) == expected_ranked
    assert len(result.excluded_offers) == expected_excluded

    if not allow_unknown_stock:
        assert result.excluded_offers[0].reason == (
            "Stock status is unknown"
        )


def test_compare_offers_equal_unit_prices(make_offer):

    offers = [
        make_offer(
            product_id="001",
            size="1 gal",
            price="6.00",
        ),
        make_offer(
            product_id="002",
            size="1/2 gal",
            price="3.00",
        ),
    ]

    result = compare_offers(
        offers,
        target_unit="gal",
    )

    assert result.ranked_offers[0].offer.product.product_id == "002"
    assert result.ranked_offers[1].offer.product.product_id == "001"

    assert all(
        item.unit_price.amount == Decimal("6")
        for item in result.ranked_offers
    )


def test_compare_offers_deterministic_order(make_offer):

    offers = [
        make_offer(
            product_id="001",
            location_id="300",
        ),
        make_offer(
            product_id="001",
            location_id="100",
        ),
        make_offer(
            product_id="001",
            location_id="200",
        ),
    ]

    result = compare_offers(
        offers,
        target_unit="gal",
    )

    assert [
        item.offer.location.location_id
        for item in result.ranked_offers
    ] == ["100", "200", "300"]


def test_compare_offers_empty():

    result = compare_offers(
        [],
        target_unit="gal",
    )

    assert result == PriceComparisonResult(
        target_unit="gallon",
        currency="USD",
        ranked_offers=(),
        excluded_offers=(),
    )


def test_compare_offers_invalid_target_unit():

    with pytest.raises(
        ValueError,
        match="Unsupported unit",
    ):
        compare_offers(
            [],
            target_unit="xyz",
        )


def test_compare_offers_blank_currency():

    with pytest.raises(
        ValueError,
        match="Currency cannot be blank",
    ):
        compare_offers(
            [],
            target_unit="gal",
            currency="   ",
        )


def test_compare_offers_decimal_precision(make_offer):

    offers = [
        make_offer(
            product_id="001",
            size="100 ct",
            price="33.34",
        ),
        make_offer(
            product_id="002",
            size="100 ct",
            price="33.33",
        ),
    ]

    result = compare_offers(
        offers,
        target_unit="piece",
    )

    assert result.ranked_offers[0].offer.product.product_id == "002"

    assert result.ranked_offers[0].unit_price.amount == (
        Decimal("0.3333")
    )

    assert result.ranked_offers[1].unit_price.amount == (
        Decimal("0.3334")
    )
