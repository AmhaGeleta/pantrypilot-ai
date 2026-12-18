from dataclasses import dataclass
from datetime import date
from decimal import Decimal

from backend.domain.ingredient_aggregator import (
    AggregatedIngredient,
)

from backend.domain.unit_converter import (
    convert_to_base_unit,
)


@dataclass(frozen=True, slots=True)
class PantryInventory:
    ingredient_id: int
    quantity: Decimal
    unit: str
    expiration_date: date | None = None


def deduct_pantry_inventory(
    requirements: list[AggregatedIngredient],
    inventory: list[PantryInventory],
    reference_date: date,
) -> list[AggregatedIngredient]:

    available_inventory: dict[tuple[int, str], Decimal] = {}

    for item in inventory:

        if item.ingredient_id <= 0:
            raise ValueError(
                "Ingredient ID must be greater than zero"
            )

        if (
            item.expiration_date is not None
            and item.expiration_date < reference_date
        ):
            continue

        base_quantity, base_unit = convert_to_base_unit(
            quantity=item.quantity,
            unit=item.unit,
        )

        key = (item.ingredient_id, base_unit)

        available_inventory[key] = (
            available_inventory.get(key, Decimal("0"))
            + base_quantity
        )

    remaining_requirements: list[AggregatedIngredient] = []

    for requirement in requirements:

        key = (
            requirement.ingredient_id,
            requirement.unit,
        )

        available_quantity = available_inventory.get(
            key, Decimal("0")
        )

        remaining_quantity = (
            requirement.quantity - available_quantity
        )

        if remaining_quantity > 0:
            remaining_requirements.append(
                AggregatedIngredient(
                    ingredient_id=requirement.ingredient_id,
                    quantity=remaining_quantity,
                    unit=requirement.unit,
                )
            )

    return remaining_requirements