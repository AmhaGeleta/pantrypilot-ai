from datetime import date
from decimal import Decimal

import pytest

from backend.domain.ingredient_aggregator import (
    AggregatedIngredient,
)

from backend.domain.pantry_deduction import (
    PantryInventory,
    deduct_pantry_inventory,
)


REFERENCE_DATE = date(2026, 12, 17)


def test_deduct_empty_requirements():

    result = deduct_pantry_inventory(
        requirements=[],
        inventory=[],
        reference_date=REFERENCE_DATE,
    )

    assert result == []


def test_deduct_empty_inventory():

    requirements = [
        AggregatedIngredient(
            1, Decimal("500"), "gram"
        ),
    ]

    result = deduct_pantry_inventory(
        requirements,
        [],
        REFERENCE_DATE,
    )

    assert result == requirements


def test_deduct_partial_inventory():

    requirements = [
        AggregatedIngredient(
            1, Decimal("500"), "gram"
        ),
    ]

    inventory = [
        PantryInventory(
            1, Decimal("200"), "gram"
        ),
    ]

    result = deduct_pantry_inventory(
        requirements,
        inventory,
        REFERENCE_DATE,
    )

    assert result == [
        AggregatedIngredient(
            1, Decimal("300"), "gram"
        ),
    ]


def test_deduct_exact_inventory():

    requirements = [
        AggregatedIngredient(
            1, Decimal("500"), "gram"
        ),
    ]

    inventory = [
        PantryInventory(
            1, Decimal("500"), "gram"
        ),
    ]

    result = deduct_pantry_inventory(
        requirements,
        inventory,
        REFERENCE_DATE,
    )

    assert result == []


def test_deduct_excess_inventory():

    requirements = [
        AggregatedIngredient(
            1, Decimal("500"), "gram"
        ),
    ]

    inventory = [
        PantryInventory(
            1, Decimal("800"), "gram"
        ),
    ]

    result = deduct_pantry_inventory(
        requirements,
        inventory,
        REFERENCE_DATE,
    )

    assert result == []


def test_deduct_compatible_units():

    requirements = [
        AggregatedIngredient(
            1, Decimal("1000"), "gram"
        ),
    ]

    inventory = [
        PantryInventory(
            1, Decimal("0.3"), "kg"
        ),
    ]

    result = deduct_pantry_inventory(
        requirements,
        inventory,
        REFERENCE_DATE,
    )

    assert result == [
        AggregatedIngredient(
            1, Decimal("700"), "gram"
        ),
    ]


def test_deduct_multiple_inventory_entries():

    requirements = [
        AggregatedIngredient(
            1, Decimal("1000"), "gram"
        ),
    ]

    inventory = [
        PantryInventory(
            1, Decimal("200"), "gram"
        ),
        PantryInventory(
            1, Decimal("0.3"), "kg"
        ),
    ]

    result = deduct_pantry_inventory(
        requirements,
        inventory,
        REFERENCE_DATE,
    )

    assert result == [
        AggregatedIngredient(
            1, Decimal("500"), "gram"
        ),
    ]


def test_deduct_unrelated_ingredient():

    requirements = [
        AggregatedIngredient(
            1, Decimal("500"), "gram"
        ),
    ]

    inventory = [
        PantryInventory(
            2, Decimal("300"), "gram"
        ),
    ]

    result = deduct_pantry_inventory(
        requirements,
        inventory,
        REFERENCE_DATE,
    )

    assert result == requirements


def test_deduct_incompatible_dimensions():

    requirements = [
        AggregatedIngredient(
            1, Decimal("500"), "gram"
        ),
    ]

    inventory = [
        PantryInventory(
            1, Decimal("3"), "piece"
        ),
    ]

    result = deduct_pantry_inventory(
        requirements,
        inventory,
        REFERENCE_DATE,
    )

    assert result == requirements


@pytest.mark.parametrize(
    "expiration_date, expected_quantity",
    [
        (date(2026, 12, 16), Decimal("500")),
        (date(2026, 12, 17), Decimal("300")),
        (date(2026, 12, 18), Decimal("300")),
        (None, Decimal("300")),
    ],
)
def test_deduct_expiration_date(
    expiration_date,
    expected_quantity,
):

    requirements = [
        AggregatedIngredient(
            1, Decimal("500"), "gram"
        ),
    ]

    inventory = [
        PantryInventory(
            1,
            Decimal("200"),
            "gram",
            expiration_date,
        ),
    ]

    result = deduct_pantry_inventory(
        requirements,
        inventory,
        REFERENCE_DATE,
    )

    assert result == [
        AggregatedIngredient(
            1, expected_quantity, "gram"
        ),
    ]


def test_deduct_mixed_expiration_dates():

    requirements = [
        AggregatedIngredient(
            1, Decimal("1000"), "gram"
        ),
    ]

    inventory = [
        PantryInventory(
            1, Decimal("300"), "gram",
            date(2026, 12, 16),
        ),
        PantryInventory(
            1, Decimal("200"), "gram",
            date(2026, 12, 18),
        ),
        PantryInventory(
            1, Decimal("100"), "gram",
        ),
    ]

    result = deduct_pantry_inventory(
        requirements,
        inventory,
        REFERENCE_DATE,
    )

    assert result == [
        AggregatedIngredient(
            1, Decimal("700"), "gram"
        ),
    ]


@pytest.mark.parametrize("ingredient_id", [0, -1])
def test_deduct_invalid_ingredient_id(ingredient_id):

    inventory = [
        PantryInventory(
            ingredient_id, Decimal("200"), "gram"
        ),
    ]

    with pytest.raises(
        ValueError,
        match="Ingredient ID must be greater than zero",
    ):
        deduct_pantry_inventory(
            [],
            inventory,
            REFERENCE_DATE,
        )


@pytest.mark.parametrize(
    "quantity",
    [
        Decimal("0"),
        Decimal("-100"),
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ],
)
def test_deduct_invalid_inventory_quantity(quantity):

    inventory = [
        PantryInventory(
            1, quantity, "gram"
        ),
    ]

    with pytest.raises(
        ValueError,
        match="Quantity must be finite and greater than zero",
    ):
        deduct_pantry_inventory(
            [],
            inventory,
            REFERENCE_DATE,
        )


@pytest.mark.parametrize(
    "unit, error_message",
    [
        ("pinch", "Unsupported unit"),
        ("xyz", "Unsupported unit"),
        ("", "Unit cannot be blank"),
        ("   ", "Unit cannot be blank"),
    ],
)
def test_deduct_invalid_inventory_unit(
    unit,
    error_message,
):

    inventory = [
        PantryInventory(
            1, Decimal("200"), unit
        ),
    ]

    with pytest.raises(
        ValueError,
        match=error_message,
    ):
        deduct_pantry_inventory(
            [],
            inventory,
            REFERENCE_DATE,
        )


def test_deduct_decimal_precision():

    requirements = [
        AggregatedIngredient(
            1, Decimal("0.3"), "gram"
        ),
    ]

    inventory = [
        PantryInventory(
            1, Decimal("0.1"), "gram"
        ),
    ]

    result = deduct_pantry_inventory(
        requirements,
        inventory,
        REFERENCE_DATE,
    )

    assert result == [
        AggregatedIngredient(
            1, Decimal("0.2"), "gram"
        ),
    ]


def test_deduct_does_not_modify_inputs():

    requirements = [
        AggregatedIngredient(
            1, Decimal("500"), "gram"
        ),
    ]

    inventory = [
        PantryInventory(
            1, Decimal("200"), "gram"
        ),
    ]

    original_requirements = requirements.copy()
    original_inventory = inventory.copy()

    result = deduct_pantry_inventory(
        requirements,
        inventory,
        REFERENCE_DATE,
    )

    assert requirements == original_requirements
    assert inventory == original_inventory

    assert result == [
        AggregatedIngredient(
            1, Decimal("300"), "gram"
        ),
    ]
