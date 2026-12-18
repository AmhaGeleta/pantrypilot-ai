from dataclasses import dataclass
from decimal import Decimal

from backend.domain.serving_calculator import (
    calculate_required_quantity,
)
from backend.domain.unit_converter import (
    convert_to_base_unit,
)

@dataclass(frozen=True, slots=True)
class IngredientRequirement:
    ingredient_id: int
    quantity: Decimal
    unit: str
    recipe_servings: int
    planned_servings: int


@dataclass(frozen=True, slots=True)
class AggregatedIngredient:
    ingredient_id: int
    quantity: Decimal
    unit: str

def aggregate_ingredients(
    requirements: list[IngredientRequirement],
) -> list[AggregatedIngredient]:

    aggregated: dict[tuple[int, str], Decimal] = {}

    for requirement in requirements:

        if requirement.ingredient_id <= 0:
            raise ValueError(
                "Ingredient ID must be greater than zero"
            )

        required_quantity = calculate_required_quantity(
            quantity=requirement.quantity,
            recipe_servings=requirement.recipe_servings,
            planned_servings=requirement.planned_servings,
        )

        base_quantity, base_unit = convert_to_base_unit(
            quantity=required_quantity,
            unit=requirement.unit,
        )

        key = (requirement.ingredient_id, base_unit)

        aggregated[key] = (
            aggregated.get(key, Decimal("0"))
            + base_quantity
        )

    return [
        AggregatedIngredient(
            ingredient_id=ingredient_id,
            quantity=quantity,
            unit=unit,
        )
        for (ingredient_id, unit), quantity
        in aggregated.items()
    ]