from decimal import Decimal

import pytest

from backend.domain.effective_price_calculator import (
    EffectivePrice,
    PriceSource,
)
from backend.domain.package_size_parser import (
    PackageSizeParseError,
)
from backend.domain.unit_price_calculator import (
    UnitPrice,
    calculate_unit_price,
)


@pytest.mark.parametrize(
    "size,price,target,expected_quantity,expected_amount,expected_unit",
    [
        ("1/2 gal", "3.29", "gal", "0.5", "6.58", "gallon"),
        ("500 g", "2.50", "kg", "0.5", "5", "kilogram"),
        ("2 lb", "6.00", "lb", "2", "3", "pound"),
        ("12 ct", "3.60", "piece", "12", "0.30", "piece"),
        ("1 L", "2.50", "ml", "1000", "0.0025", "milliliter"),
        ("96 fl oz", "4.50", "gal", "0.75", "6", "gallon"),
        ("1 dozen", "3.60", "piece", "12", "0.30", "piece"),
        ("6 x 12 fl oz", "7.20", "fl oz", "72", "0.10", "fluid_ounce"),
        ("2 x 500 g", "4.50", "kg", "1", "4.50", "kilogram"),
        ("4 x 1/2 gal", "10.00", "gal", "2", "5", "gallon"),
        ("500 g", "0", "kg", "0.5", "0", "kilogram"),
    ],
)
def test_calculate_unit_price(
    size,
    price,
    target,
    expected_quantity,
    expected_amount,
    expected_unit,
):
    result = calculate_unit_price(
        package_size=size,
        regular_price=Decimal(price),
        promotional_price=None,
        target_unit=target,
    )

    assert result == UnitPrice(
        amount=Decimal(expected_amount),
        unit=expected_unit,
        normalized_quantity=Decimal(expected_quantity),
        effective_price=EffectivePrice(
            amount=Decimal(price),
            source=PriceSource.REGULAR,
        ),
    )


@pytest.mark.parametrize(
    "allow_promotional,expected_amount,expected_price,expected_source",
    [
        (
            True,
            "6.58",
            "3.29",
            PriceSource.PROMOTIONAL,
        ),
        (
            False,
            "7.38",
            "3.69",
            PriceSource.REGULAR,
        ),
    ],
    ids=[
        "promotion-enabled",
        "promotion-disabled",
    ],
)
def test_calculate_unit_price_promotional(
    allow_promotional,
    expected_amount,
    expected_price,
    expected_source,
):
    result = calculate_unit_price(
        package_size="1/2 gal",
        regular_price=Decimal("3.69"),
        promotional_price=Decimal("3.29"),
        target_unit="gal",
        allow_promotional=allow_promotional,
    )

    assert result == UnitPrice(
        amount=Decimal(expected_amount),
        unit="gallon",
        normalized_quantity=Decimal("0.5"),
        effective_price=EffectivePrice(
            amount=Decimal(expected_price),
            source=expected_source,
        ),
    )


@pytest.mark.parametrize(
    "size,regular,promo,allow_promotional",
    [
        ("500 g", None, None, True),
        (None, "3.69", None, True),
        (None, None, None, True),
        ("500 g", None, "3.29", False),
    ],
    ids=[
        "missing-prices",
        "missing-package-size",
        "missing-all-information",
        "promotion-only-disabled",
    ],
)
def test_calculate_unit_price_missing_information(
    size,
    regular,
    promo,
    allow_promotional,
):
    result = calculate_unit_price(
        package_size=size,
        regular_price=(
            Decimal(regular) if regular is not None else None
        ),
        promotional_price=(
            Decimal(promo) if promo is not None else None
        ),
        target_unit="kg",
        allow_promotional=allow_promotional,
    )

    assert result is None


@pytest.mark.parametrize(
    "size,target_unit",
    [
        ("500 g", "liter"),
        ("1 L", "kilogram"),
        ("12 ct", "gram"),
        ("2 lb", "piece"),
        ("1 gal", "piece"),
        ("12 ct", "ml"),
    ],
)
def test_calculate_unit_price_incompatible_units(
    size,
    target_unit,
):
    with pytest.raises(ValueError):

        calculate_unit_price(
            package_size=size,
            regular_price=Decimal("5.00"),
            promotional_price=None,
            target_unit=target_unit,
        )


@pytest.mark.parametrize(
    "size",
    [
        "",
        "family pack",
        "0 g",
        "-500 g",
        "1/0 gal",
        "6 x 0 ml",
        "500 xyz",
    ],
)
def test_calculate_unit_price_invalid_package_size(size):

    with pytest.raises(PackageSizeParseError):

        calculate_unit_price(
            package_size=size,
            regular_price=Decimal("5.00"),
            promotional_price=None,
            target_unit="kg",
        )


@pytest.mark.parametrize(
    "price",
    [
        Decimal("-1"),
        Decimal("NaN"),
        Decimal("Infinity"),
    ],
)
def test_calculate_unit_price_invalid_price(price):

    with pytest.raises(
        ValueError,
        match="Price must be finite and non-negative",
    ):

        calculate_unit_price(
            package_size="500 g",
            regular_price=price,
            promotional_price=None,
            target_unit="kg",
        )


def test_calculate_unit_price_decimal_precision():

    result = calculate_unit_price(
        package_size="3 ct",
        regular_price=Decimal("1.00"),
        promotional_price=None,
        target_unit="piece",
    )

    assert result is not None
    assert result.amount == Decimal("1.00") / Decimal("3")
    assert result.amount != Decimal("0.33")


def test_calculate_unit_price_unsupported_target_unit():

    with pytest.raises(
        ValueError,
        match="Unsupported unit",
    ):

        calculate_unit_price(
            package_size="500 g",
            regular_price=Decimal("2.50"),
            promotional_price=None,
            target_unit="xyz",
        )
