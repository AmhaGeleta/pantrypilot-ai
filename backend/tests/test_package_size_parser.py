from decimal import Decimal

import pytest

from backend.domain.package_size_parser import (
    PackageSize,
    PackageSizeParseError,
    parse_package_size,
)

@pytest.mark.parametrize(
    "value,expected_quantity,expected_unit",
    [
        ("500 g", "500", "gram"),
        ("2 kg", "2", "kilogram"),
        ("1.5 lb", "1.5", "pound"),
        ("16 oz", "16", "ounce"),
        ("96 fl oz", "96", "fluid_ounce"),
        ("1/2 gal", "0.5", "gallon"),
        ("3/4 gal", "0.75", "gallon"),
        ("1 1/2 qt", "1.5", "quart"),
        ("2 3/4 lb", "2.75", "pound"),
        ("12 ct", "12", "piece"),
        ("1 dozen", "1", "dozen"),
        ("500ml", "500", "milliliter"),
        ("  2 KG  ", "2", "kilogram"),
        ("96 FL   OZ", "96", "fluid_ounce"),
        ("1.25 L", "1.25", "liter"),
        ("0.01 g", "0.01", "gram"),
    ],
)
def test_parse_single_package(
    value,
    expected_quantity,
    expected_unit,
):
    result = parse_package_size(value)

    assert result == PackageSize(
        quantity=Decimal(expected_quantity),
        unit=expected_unit,
    )

@pytest.mark.parametrize(
    "value,expected_quantity,expected_unit",
    [
        ("6 x 12 fl oz", "72", "fluid_ounce"),
        ("12 x 355 ml", "4260", "milliliter"),
        ("2 x 500 g", "1000", "gram"),
        ("4 x 1/2 gal", "2", "gallon"),
        ("3 x 1.5 lb", "4.5", "pound"),
        ("6x330ml", "1980", "milliliter"),
        ("2 X 1 1/2 qt", "3", "quart"),
        ("6x12floz", "72", "fluid_ounce"),
        ("2 x 12 ct", "24", "piece"),
        ("1 x 500 g", "500", "gram"),
        ("3 x 0.1 kg", "0.3", "kilogram"),
        ("  4 X 250 ML  ", "1000", "milliliter"),
    ],
)
def test_parse_multipack(
    value,
    expected_quantity,
    expected_unit,
):
    result = parse_package_size(value)

    assert result == PackageSize(
        quantity=Decimal(expected_quantity),
        unit=expected_unit,
    )


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        "milk",
        "family pack",
        "large",
        "500",
        "kg",
        "-500 g",
        "1.2.3 kg",
        "1//2 gal",
        "1/ gal",
        "/2 gal",
        "6 x",
        "x 12 oz",
        "6 x 12",
        "2.5 x 500 g",
        "6 x 12 oz extra",
        "1e3 g",
        "NaN g",
        "Infinity ml",
        "500 g approximately",
        "½ gal",
    ],
)
def test_parse_invalid_package_size(value):

    with pytest.raises(PackageSizeParseError):
        parse_package_size(value)

@pytest.mark.parametrize(
    "value",
    [
        "0 g",
        "0.0 kg",
        "0/2 gal",
        "0 x 500 g",
        "6 x 0 ml",
        "2 x 0/4 lb",
    ],
)
def test_parse_zero_quantity(value):

    with pytest.raises(
        PackageSizeParseError,
        match="must be greater than zero",
    ):
        parse_package_size(value)


@pytest.mark.parametrize(
    "value",
    [
        "1/0 gal",
        "0/0 g",
        "1 1/0 lb",
        "6 x 1/0 gal",
    ],
)
def test_parse_zero_denominator(value):

    with pytest.raises(
        PackageSizeParseError,
        match="Fraction denominator cannot be zero",
    ):
        parse_package_size(value)


@pytest.mark.parametrize(
    "value",
    [
        "500 xyz",
        "1 pinch",
        "2 buckets",
        "6 x 12 xyz",
    ],
)
def test_parse_unsupported_unit(value):

    with pytest.raises(
        PackageSizeParseError,
        match="Unsupported unit",
    ):
        parse_package_size(value)


