from decimal import Decimal

import pytest

from backend.domain.serving_calculator import (
    calculate_required_quantity,
)


@pytest.mark.parametrize(
    "quantity, recipe_servings, planned_servings, expected",
    [
        (Decimal("300"), 2, 4, Decimal("600")),
        (Decimal("300"), 4, 2, Decimal("150")),
        (Decimal("300"), 2, 2, Decimal("300")),
        (Decimal("2.5"), 2, 3, Decimal("3.75")),
    ],
)
def test_calculate_required_quantity(
    quantity,
    recipe_servings,
    planned_servings,
    expected,
):
    result = calculate_required_quantity(
        quantity,
        recipe_servings,
        planned_servings,
    )

    assert result == expected


@pytest.mark.parametrize(
    "quantity, recipe_servings, planned_servings, error_message",
    [
        (
            Decimal("0"),
            2,
            4,
            "Quantity must be greater than zero",
        ),
        (
            Decimal("-100"),
            2,
            4,
            "Quantity must be greater than zero",
        ),
        (
            Decimal("300"),
            0,
            4,
            "Recipe servings must be greater than zero",
        ),
        (
            Decimal("300"),
            2,
            0,
            "Planned servings must be greater than zero",
        ),
    ],
)
def test_calculate_required_quantity_invalid_input(
    quantity,
    recipe_servings,
    planned_servings,
    error_message,
):
    with pytest.raises(ValueError, match=error_message):
        calculate_required_quantity(
            quantity,
            recipe_servings,
            planned_servings,
        )