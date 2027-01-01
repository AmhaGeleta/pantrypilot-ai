from decimal import Decimal
from typing import Mapping

from langgraph.graph.state import (
    CompiledStateGraph,
)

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

from backend.models.grocery_list import (
    GroceryList,
)

from backend.domain.ingredient_aggregator import (
    IngredientRequirement,
    aggregate_ingredients,
)

from backend.domain.basket_cost_calculator import (
    BasketRequirement,
)

from backend.domain.ingredient_constraint import (
    IngredientConstraintSet,
)

from backend.domain.combined_cost_optimizer import (
    CombinedOptimizationResult,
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


    def optimize_agentic_grocery_list(
        self,
        grocery_list_id: int,
        user_id: int,
        postal_code: str,
        origin: GeoPoint,
        cost_per_mile: Decimal,
        constraint_sets: Mapping[
            BasketRequirement,
            IngredientConstraintSet,
        ],
        search_graphs: Mapping[
            str,
            CompiledStateGraph,
        ],
        *,
        radius_miles: int = 10,
        limit_per_retailer: int = 5,
        max_locations: int = 10,
        max_stores: int = 2,
        limit: int = 10,
    ) -> CombinedOptimizationResult:

        if (
            not cost_per_mile.is_finite()
            or cost_per_mile < 0
        ):
            raise ValueError(
                "Cost per mile must be finite and non-negative"
            )

        if not 1 <= max_stores <= 3:
            raise ValueError(
                "Maximum stores must be between 1 and 3"
            )

        if not 1 <= limit <= 20:
            raise ValueError(
                "Search limit must be between 1 and 20"
            )

        grocery_list = (
            self.grocery_list_service.get_grocery_list_by_id(
                grocery_list_id=grocery_list_id,
                user_id=user_id,
            )
        )

        requirements = self._build_basket_requirements(
            grocery_list
        )

        if not requirements:
            raise ValueError(
                "Grocery list cannot be empty"
            )

        ingredient_names = {
            item.ingredient_id: item.ingredient.name
            for item in grocery_list.items
        }

        if set(constraint_sets) != set(requirements):
            raise ValueError(
                "Constraint sets must match grocery list requirements"
            )

        for requirement in requirements:

            if (
                constraint_sets[requirement].requirement
                != requirement
            ):
                raise ValueError(
                    "Constraint set must match basket requirement"
                )

        discovery_results = (
            self.basket_optimization_service.discover_stores(
                postal_code=postal_code,
                radius_miles=radius_miles,
                limit_per_retailer=limit_per_retailer,
            )
        )

        locations = (
            self.basket_optimization_service.select_candidate_locations(
                discovery_results=discovery_results,
                origin=origin,
                max_locations=max_locations,
            )
        )

        return (
            self.basket_optimization_service.optimize_agentic_baskets(
                requirements=requirements,
                ingredient_names=ingredient_names,
                constraint_sets=constraint_sets,
                locations=locations,
                search_graphs=search_graphs,
                origin=origin,
                cost_per_mile=cost_per_mile,
                max_stores=max_stores,
                limit=limit,
            )
        )