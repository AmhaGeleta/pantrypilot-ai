from decimal import Decimal

import pytest

from backend.domain.unit_converter import (
    UnitDimension,
    UNIT_REGISTRY,
    UNIT_ALIASES,
    normalize_unit,
    get_unit_definition,
    convert_to_base_unit,
    convert_unit,
)

@pytest.mark.parametrize(
    "unit, expected",
    [
        ("gram", "gram"),
        ("g", "gram"),
        ("grams", "gram"),
        ("KG", "kilogram"),
        ("  kg  ", "kilogram"),
        ("lbs", "pound"),
        ("ML", "milliliter"),
        ("litres", "liter"),
        ("tsp", "teaspoon"),
        ("tbsp", "tablespoon"),
        ("cups", "cup"),
        (" FL   OZ ", "fluid_ounce"),
        ("fluid_ounce", "fluid_ounce"),
        ("pcs", "piece"),
        ("doz", "dozen"),
    ],
)
def test_normalize_unit(unit, expected):
    assert normalize_unit(unit) == expected


@pytest.mark.parametrize(
    "unit, canonical, dimension, base_unit, factor",
    [
        (
            "kg",
            "kilogram",
            UnitDimension.MASS,
            "gram",
            Decimal("1000"),
        ),
        (
            "cup",
            "cup",
            UnitDimension.VOLUME,
            "milliliter",
            Decimal("236.5882365"),
        ),
        (
            "doz",
            "dozen",
            UnitDimension.COUNT,
            "piece",
            Decimal("12"),
        ),
    ],
)
def test_get_unit_definition(
    unit,
    canonical,
    dimension,
    base_unit,
    factor,
):
    definition = get_unit_definition(unit)

    assert definition.canonical_unit == canonical
    assert definition.dimension == dimension
    assert definition.base_unit == base_unit
    assert definition.conversion_factor == factor


@pytest.mark.parametrize(
    "quantity, unit, expected_quantity, expected_unit",
    [
        (Decimal("500"), "mg", Decimal("0.5"), "gram"),
        (Decimal("100"), "g", Decimal("100"), "gram"),
        (Decimal("2.5"), "kg", Decimal("2500"), "gram"),
        (Decimal("1"), "oz", Decimal("28.349523125"), "gram"),
        (Decimal("2"), "lb", Decimal("907.18474"), "gram"),

        (Decimal("250"), "ml", Decimal("250"), "milliliter"),
        (Decimal("1.5"), "l", Decimal("1500"), "milliliter"),
        (
            Decimal("1"),
            "tsp",
            Decimal("4.92892159375"),
            "milliliter",
        ),
        (
            Decimal("1"),
            "tbsp",
            Decimal("14.78676478125"),
            "milliliter",
        ),
        (
            Decimal("1"),
            "cup",
            Decimal("236.5882365"),
            "milliliter",
        ),
        (
            Decimal("1"),
            "fl oz",
            Decimal("29.5735295625"),
            "milliliter",
        ),

        (Decimal("5"), "piece", Decimal("5"), "piece"),
        (Decimal("2"), "dozen", Decimal("24"), "piece"),
    ],
)
def test_convert_to_base_unit(
    quantity,
    unit,
    expected_quantity,
    expected_unit,
):
    result_quantity, result_unit = convert_to_base_unit(
        quantity,
        unit,
    )

    assert result_quantity == expected_quantity
    assert result_unit == expected_unit


@pytest.mark.parametrize(
    "quantity, from_unit, to_unit, expected",
    [
        (Decimal("1000"), "g", "kg", Decimal("1")),
        (Decimal("2"), "kg", "g", Decimal("2000")),
        (Decimal("2"), "lb", "kg", Decimal("0.90718474")),
        (Decimal("16"), "oz", "lb", Decimal("1")),
        (Decimal("1000"), "ml", "l", Decimal("1")),
        (Decimal("1"), "cup", "tbsp", Decimal("16")),
        (Decimal("1"), "tbsp", "tsp", Decimal("3")),
        (Decimal("1"), "cup", "fl oz", Decimal("8")),
        (Decimal("2"), "dozen", "piece", Decimal("24")),
        (Decimal("24"), "piece", "dozen", Decimal("2")),
        (Decimal("5"), "kg", "kg", Decimal("5")),
    ],
)
def test_convert_unit(
    quantity,
    from_unit,
    to_unit,
    expected,
):
    result = convert_unit(
        quantity,
        from_unit,
        to_unit,
    )

    assert result == expected


@pytest.mark.parametrize(
    "from_unit, to_unit",
    [
        ("gram", "cup"),
        ("cup", "gram"),
        ("liter", "piece"),
        ("piece", "liter"),
        ("piece", "kg"),
        ("kg", "piece"),
    ],
)
def test_convert_unit_incompatible_dimensions(
    from_unit,
    to_unit,
):
    with pytest.raises(
        ValueError,
        match="Cannot convert between incompatible units",
    ):
        convert_unit(
            Decimal("1"),
            from_unit,
            to_unit,
        )


@pytest.mark.parametrize(
    "quantity",
    [
        Decimal("0"),
        Decimal("-1"),
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ],
)
def test_convert_to_base_unit_invalid_quantity(quantity):
    with pytest.raises(
        ValueError,
        match="Quantity must be finite and greater than zero",
    ):
        convert_to_base_unit(quantity, "kg")


@pytest.mark.parametrize(
    "quantity",
    [
        Decimal("0"),
        Decimal("-1"),
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ],
)
def test_convert_unit_invalid_quantity(quantity):
    with pytest.raises(
        ValueError,
        match="Quantity must be finite and greater than zero",
    ):
        convert_unit(quantity, "kg", "gram")


def test_convert_to_base_unit_unsupported_unit():
    with pytest.raises(ValueError, match="Unsupported unit"):
        convert_to_base_unit(Decimal("1"), "xyz")


@pytest.mark.parametrize(
    "from_unit, to_unit",
    [
        ("xyz", "gram"),
        ("gram", "xyz"),
    ],
)
def test_convert_unit_unsupported_unit(from_unit, to_unit):
    with pytest.raises(ValueError, match="Unsupported unit"):
        convert_unit(
            Decimal("1"),
            from_unit,
            to_unit,
        )


@pytest.mark.parametrize(
    "unit, error_message",
    [
        ("", "Unit cannot be blank"),
        ("   ", "Unit cannot be blank"),
        ("xyz", "Unsupported unit"),
        ("pinch", "Unsupported unit"),
    ],
)
def test_normalize_unit_invalid(unit, error_message):
    with pytest.raises(ValueError, match=error_message):
        normalize_unit(unit)


def test_all_aliases_reference_supported_units():
    for canonical_unit in UNIT_ALIASES.values():
        assert canonical_unit in UNIT_REGISTRY


def test_all_registry_definitions_are_valid():
    for canonical_unit, definition in UNIT_REGISTRY.items():
        assert definition.canonical_unit == canonical_unit
        assert definition.conversion_factor.is_finite()
        assert definition.conversion_factor > 0

        base_definition = UNIT_REGISTRY[definition.base_unit]

        assert base_definition.dimension == definition.dimension
        assert base_definition.conversion_factor == Decimal("1")
        assert base_definition.base_unit == definition.base_unit


@pytest.mark.parametrize(
    "unit,expected",
    [
        ("gal", "gallon"),
        ("gallon", "gallon"),
        ("gallons", "gallon"),
        ("qt", "quart"),
        ("qts", "quart"),
        ("quarts", "quart"),
        ("pt", "pint"),
        ("pts", "pint"),
        ("pints", "pint"),
        ("ct", "piece"),
        ("count", "piece"),
        ("counts", "piece"),
    ],
)
def test_normalize_retail_package_units(unit, expected):
    assert normalize_unit(unit) == expected


@pytest.mark.parametrize(
    "quantity,from_unit,to_unit,expected",
    [
        ("1", "gal", "qt", "4"),
        ("1", "gal", "pt", "8"),
        ("1", "gal", "fl oz", "128"),
        ("0.5", "gal", "fl oz", "64"),
        ("96", "fl oz", "gal", "0.75"),
        ("1", "qt", "pt", "2"),
        ("1", "qt", "fl oz", "32"),
        ("1", "pt", "fl oz", "16"),
        ("1", "gal", "ml", "3785.411784"),
        ("1", "qt", "ml", "946.352946"),
        ("1", "pt", "ml", "473.176473"),
        ("12", "ct", "piece", "12"),
    ],
)
def test_convert_retail_package_units(
    quantity,
    from_unit,
    to_unit,
    expected,
):
    result = convert_unit(
        Decimal(quantity),
        from_unit,
        to_unit,
    )

    assert result == Decimal(expected)