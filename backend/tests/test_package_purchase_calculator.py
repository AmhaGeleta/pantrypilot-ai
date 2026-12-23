from decimal import Decimal

import pytest

from backend.domain.effective_price_calculator import (
    PriceSource,
)
from backend.domain.package_purchase_calculator import (
    PackagePurchase,
    calculate_package_purchase,
)
from backend.domain.package_size_parser import (
    PackageSizeParseError,
)


@pytest.mark.parametrize(
    "required,unit,size,price,count,purchased,surplus,cost",
    [
        ("250", "g", "500 g", "4.50", 1, "500", "250", "4.50"),
        ("500", "g", "500 g", "4.50", 1, "500", "0", "4.50"),
        ("750", "g", "500 g", "4.50", 2, "1000", "250", "9.00"),
        ("1100", "g", "500 g", "4.50", 3, "1500", "400", "13.50"),
        ("0.75", "kg", "500 g", "4.50", 2, "1", "0.25", "9.00"),
        ("96", "fl oz", "1/2 gal", "3.29", 2, "128", "32", "6.58"),
        ("13", "piece", "12 ct", "3.60", 2, "24", "11", "7.20"),
        (
            "80", "fl oz", "6 x 12 fl oz",
            "7.20", 2, "144", "64", "14.40",
        ),
        ("0.3", "kg", "100 g", "1.00", 3, "0.3", "0", "3.00"),
        ("750", "g", "500 g", "0", 2, "1000", "250", "0"),
    ],
    ids=[
        "less-than-one-package",
        "exactly-one-package",
        "two-packages",
        "three-packages",
        "mass-unit-conversion",
        "volume-unit-conversion",
        "count-unit",
        "multipack",
        "decimal-precision",
        "zero-price",
    ],
)
def test_calculate_package_purchase(
    required,
    unit,
    size,
    price,
    count,
    purchased,
    surplus,
    cost,
):

    result = calculate_package_purchase(
        required_quantity=Decimal(required),
        required_unit=unit,
        package_size=size,
        regular_price=Decimal(price),
        promotional_price=None,
    )

    assert isinstance(result, PackagePurchase)

    assert result.required_quantity == Decimal(required)
    assert result.package_count == count
    assert result.purchased_quantity == Decimal(purchased)
    assert result.surplus_quantity == Decimal(surplus)
    assert result.total_cost == Decimal(cost)

    assert result.purchased_quantity >= result.required_quantity

    assert result.unit_price.effective_price.source == (
        PriceSource.REGULAR
    )


@pytest.mark.parametrize(
    "allow_promotional,expected_cost,expected_source",
    [
        (
            True,
            "6.58",
            PriceSource.PROMOTIONAL,
        ),
        (
            False,
            "7.38",
            PriceSource.REGULAR,
        ),
    ],
    ids=[
        "promotion-enabled",
        "promotion-disabled",
    ],
)
def test_calculate_package_purchase_promotional(
    allow_promotional,
    expected_cost,
    expected_source,
):

    result = calculate_package_purchase(
        required_quantity=Decimal("1"),
        required_unit="gal",
        package_size="1/2 gal",
        regular_price=Decimal("3.69"),
        promotional_price=Decimal("3.29"),
        allow_promotional=allow_promotional,
    )

    assert result is not None

    assert result.package_count == 2
    assert result.purchased_quantity == Decimal("1")
    assert result.surplus_quantity == Decimal("0")

    assert result.total_cost == Decimal(expected_cost)

    assert result.unit_price.effective_price.source == (
        expected_source
    )


@pytest.mark.parametrize(
    "size,regular,promo,allow_promotional",
    [
        (None, "4.50", None, True),
        ("500 g", None, None, True),
        (None, None, None, True),
        ("500 g", None, "3.50", False),
    ],
    ids=[
        "missing-package-size",
        "missing-price",
        "missing-all-information",
        "promotion-only-disabled",
    ],
)
def test_calculate_package_purchase_missing_information(
    size,
    regular,
    promo,
    allow_promotional,
):

    result = calculate_package_purchase(
        required_quantity=Decimal("750"),
        required_unit="g",
        package_size=size,
        regular_price=(
            Decimal(regular) if regular is not None else None
        ),
        promotional_price=(
            Decimal(promo) if promo is not None else None
        ),
        allow_promotional=allow_promotional,
    )

    assert result is None


@pytest.mark.parametrize(
    "required_quantity",
    [
        Decimal("0"),
        Decimal("-1"),
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ],
    ids=[
        "zero-quantity",
        "negative-quantity",
        "nan-quantity",
        "signaling-nan-quantity",
        "positive-infinity",
        "negative-infinity",
    ],
)
def test_calculate_package_purchase_invalid_quantity(
    required_quantity,
):

    with pytest.raises(
        ValueError,
        match="Required quantity must be finite and greater than zero",
    ):
        calculate_package_purchase(
            required_quantity=required_quantity,
            required_unit="g",
            package_size="500 g",
            regular_price=Decimal("4.50"),
            promotional_price=None,
        )


@pytest.mark.parametrize(
    "package_size",
    [
        "family pack",
        "0 g",
        "1/0 gal",
    ],
    ids=[
        "unsupported-format",
        "zero-package-quantity",
        "zero-fraction-denominator",
    ],
)
def test_calculate_package_purchase_invalid_size(
    package_size,
):

    with pytest.raises(PackageSizeParseError):

        calculate_package_purchase(
            required_quantity=Decimal("750"),
            required_unit="g",
            package_size=package_size,
            regular_price=Decimal("4.50"),
            promotional_price=None,
        )


@pytest.mark.parametrize(
    "required_unit,package_size",
    [
        ("g", "1 gal"),
        ("liter", "500 g"),
        ("piece", "2 kg"),
    ],
    ids=[
        "volume-to-mass",
        "mass-to-volume",
        "mass-to-count",
    ],
)
def test_calculate_package_purchase_incompatible_units(
    required_unit,
    package_size,
):

    with pytest.raises(ValueError):

        calculate_package_purchase(
            required_quantity=Decimal("1"),
            required_unit=required_unit,
            package_size=package_size,
            regular_price=Decimal("4.50"),
            promotional_price=None,
        )


@pytest.mark.parametrize(
    "price",
    [
        Decimal("-1"),
        Decimal("NaN"),
        Decimal("Infinity"),
    ],
    ids=[
        "negative-price",
        "nan-price",
        "infinite-price",
    ],
)
def test_calculate_package_purchase_invalid_price(price):

    with pytest.raises(
        ValueError,
        match="Price must be finite and non-negative",
    ):

        calculate_package_purchase(
            required_quantity=Decimal("750"),
            required_unit="g",
            package_size="500 g",
            regular_price=price,
            promotional_price=None,
        )