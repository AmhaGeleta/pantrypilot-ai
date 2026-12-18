from decimal import Decimal

import pytest

from backend.domain.ingredient_aggregator import (
    IngredientRequirement,
    AggregatedIngredient,
    aggregate_ingredients,
)


def test_aggregate_empty_requirements():

    result = aggregate_ingredients([])

    assert result == []


def test_aggregate_single_ingredient():

    requirements = [
        IngredientRequirement(
            1, Decimal("300"), "gram", 2, 2
        ),
    ]

    result = aggregate_ingredients(requirements)

    assert result == [
        AggregatedIngredient(
            1, Decimal("300"), "gram"
        ),
    ]


def test_aggregate_with_serving_adjustment():

    requirements = [
        IngredientRequirement(
            1, Decimal("300"), "gram", 2, 4
        ),
    ]

    result = aggregate_ingredients(requirements)

    assert result == [
        AggregatedIngredient(
            1, Decimal("600"), "gram"
        ),
    ]


def test_aggregate_same_ingredient_same_unit():

    requirements = [
        IngredientRequirement(
            1, Decimal("300"), "gram", 2, 2
        ),
        IngredientRequirement(
            1, Decimal("200"), "gram", 2, 2
        ),
    ]

    result = aggregate_ingredients(requirements)

    assert result == [
        AggregatedIngredient(
            1, Decimal("500"), "gram"
        ),
    ]


def test_aggregate_compatible_units():

    requirements = [
        IngredientRequirement(
            1, Decimal("300"), "gram", 2, 2
        ),
        IngredientRequirement(
            1, Decimal("0.5"), "kg", 2, 2
        ),
    ]

    result = aggregate_ingredients(requirements)

    assert result == [
        AggregatedIngredient(
            1, Decimal("800"), "gram"
        ),
    ]


def test_aggregate_different_ingredients():

    requirements = [
        IngredientRequirement(
            1, Decimal("300"), "gram", 2, 2
        ),
        IngredientRequirement(
            2, Decimal("500"), "gram", 2, 2
        ),
    ]

    result = aggregate_ingredients(requirements)

    assert result == [
        AggregatedIngredient(
            1, Decimal("300"), "gram"
        ),
        AggregatedIngredient(
            2, Decimal("500"), "gram"
        ),
    ]


def test_aggregate_incompatible_dimensions():

    requirements = [
        IngredientRequirement(
            1, Decimal("500"), "gram", 2, 2
        ),
        IngredientRequirement(
            1, Decimal("3"), "piece", 2, 2
        ),
    ]

    result = aggregate_ingredients(requirements)

    assert result == [
        AggregatedIngredient(
            1, Decimal("500"), "gram"
        ),
        AggregatedIngredient(
            1, Decimal("3"), "piece"
        ),
    ]


@pytest.mark.parametrize("ingredient_id", [0, -1])
def test_aggregate_invalid_ingredient_id(ingredient_id):

    requirements = [
        IngredientRequirement(
            ingredient_id, Decimal("300"), "gram", 2, 2
        ),
    ]

    with pytest.raises(
        ValueError,
        match="Ingredient ID must be greater than zero",
    ):
        aggregate_ingredients(requirements)


@pytest.mark.parametrize(
    "quantity",
    [
        Decimal("0"),
        Decimal("-100"),
    ],
)
def test_aggregate_invalid_quantity(quantity):

    requirements = [
        IngredientRequirement(
            1, quantity, "gram", 2, 2
        ),
    ]

    with pytest.raises(
        ValueError,
        match="Quantity must be greater than zero",
    ):
        aggregate_ingredients(requirements)


@pytest.mark.parametrize(
    "recipe_servings, planned_servings, error_message",
    [
        (0, 2, "Recipe servings must be greater than zero"),
        (-1, 2, "Recipe servings must be greater than zero"),
        (2, 0, "Planned servings must be greater than zero"),
        (2, -1, "Planned servings must be greater than zero"),
    ],
)
def test_aggregate_invalid_servings(
    recipe_servings,
    planned_servings,
    error_message,
):

    requirements = [
        IngredientRequirement(
            1,
            Decimal("300"),
            "gram",
            recipe_servings,
            planned_servings,
        ),
    ]

    with pytest.raises(ValueError, match=error_message):
        aggregate_ingredients(requirements)


@pytest.mark.parametrize(
    "unit, error_message",
    [
        ("pinch", "Unsupported unit"),
        ("xyz", "Unsupported unit"),
        ("", "Unit cannot be blank"),
        ("   ", "Unit cannot be blank"),
    ],
)
def test_aggregate_invalid_unit(unit, error_message):

    requirements = [
        IngredientRequirement(
            1, Decimal("300"), unit, 2, 2
        ),
    ]

    with pytest.raises(ValueError, match=error_message):
        aggregate_ingredients(requirements)


def test_aggregate_volume_units():

    requirements = [
        IngredientRequirement(
            1, Decimal("0.5"), "liter", 2, 2
        ),
        IngredientRequirement(
            1, Decimal("250"), "ml", 2, 2
        ),
    ]

    result = aggregate_ingredients(requirements)

    assert result == [
        AggregatedIngredient(
            1, Decimal("750"), "milliliter"
        ),
    ]


def test_aggregate_count_units():

    requirements = [
        IngredientRequirement(
            1, Decimal("1"), "dozen", 2, 2
        ),
        IngredientRequirement(
            1, Decimal("6"), "piece", 2, 2
        ),
    ]

    result = aggregate_ingredients(requirements)

    assert result == [
        AggregatedIngredient(
            1, Decimal("18"), "piece"
        ),
    ]


def test_aggregate_decimal_precision():

    requirements = [
        IngredientRequirement(
            1, Decimal("0.1"), "gram", 1, 1
        ),
        IngredientRequirement(
            1, Decimal("0.2"), "gram", 1, 1
        ),
    ]

    result = aggregate_ingredients(requirements)

    assert result == [
        AggregatedIngredient(
            1, Decimal("0.3"), "gram"
        ),
    ]