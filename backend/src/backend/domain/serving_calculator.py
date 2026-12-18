from decimal import Decimal


def calculate_required_quantity(
    quantity: Decimal,
    recipe_servings: int,
    planned_servings: int,
) -> Decimal:

    if quantity <= 0:
        raise ValueError("Quantity must be greater than zero")

    if recipe_servings <= 0:
        raise ValueError("Recipe servings must be greater than zero")

    if planned_servings <= 0:
        raise ValueError("Planned servings must be greater than zero")

    return (
        quantity
        * Decimal(planned_servings)
        / Decimal(recipe_servings)
    )