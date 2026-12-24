from decimal import Decimal

from backend.domain.travel_distance_calculator import (
    GeoPoint,
)

from backend.services.grocery_list import (
    GroceryListService,
)

from backend.services.basket_optimization import (
    BasketOptimizationService,
    BasketOptimizationResult,
)

from backend.models.grocery_list import GroceryList

from backend.domain.ingredient_aggregator import (
    IngredientRequirement,
    aggregate_ingredients,
)

from backend.domain.basket_cost_calculator import (
    BasketRequirement,
)


class GroceryListOptimizationService:

    def __init__(
        self,
        grocery_list_service: GroceryListService,
        basket_optimization_service: BasketOptimizationService,
    ):

        self.grocery_list_service = grocery_list_service

        self.basket_optimization_service = (
            basket_optimization_service
        )

    def _extract_ingredient_requirements(
        self,
        grocery_list: GroceryList,
    ) -> list[IngredientRequirement]:

        requirements: list[IngredientRequirement] = []

        for item in grocery_list.items:

            requirements.append(
                IngredientRequirement(
                    ingredient_id=item.ingredient_id,
                    quantity=item.quantity,
                    unit=item.unit,
                    recipe_servings=1,
                    planned_servings=1,
                )
            )

        return requirements


    def _build_basket_requirements(
        self,
        grocery_list: GroceryList,
    ) -> list[BasketRequirement]:

        requirements = (
            self._extract_ingredient_requirements(
                grocery_list
            )
        )

        aggregated_ingredients = aggregate_ingredients(
            requirements
        )

        return [
            BasketRequirement(
                ingredient_id=ingredient.ingredient_id,
                quantity=ingredient.quantity,
                unit=ingredient.unit,
            )
            for ingredient in aggregated_ingredients
        ]

    def optimize_grocery_list(
        self,
        grocery_list_id: int,
        user_id: int,
        postal_code: str,
        origin: GeoPoint,
        cost_per_mile: Decimal,
        *,
        radius_miles: int = 10,
        limit_per_retailer: int = 5,
        max_locations: int = 10,
        max_stores: int = 2,
        currency: str = "USD",
        allow_promotional: bool = True,
        allow_unknown_stock: bool = True,
    ) -> BasketOptimizationResult:
        grocery_list = (
            self.grocery_list_service.get_grocery_list_by_id(
                grocery_list_id=grocery_list_id,
                user_id=user_id,
            )
        )
        requirements = self._build_basket_requirements(
            grocery_list
        )

        return self.basket_optimization_service.optimize(
            requirements=requirements,
            postal_code=postal_code,
            origin=origin,
            cost_per_mile=cost_per_mile,
            radius_miles=radius_miles,
            limit_per_retailer=limit_per_retailer,
            max_locations=max_locations,
            max_stores=max_stores,
            currency=currency,
            allow_promotional=allow_promotional,
            allow_unknown_stock=allow_unknown_stock,
        )