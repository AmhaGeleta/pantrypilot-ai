from backend.domain.ingredient_product_matcher import (
    IngredientProductMapping,
    InMemoryIngredientProductMatcher,
)

from backend.schemas.basket_optimization import (
    IngredientProductMappingRequest,
)

from sqlalchemy.orm import Session

from backend.integrations.retailers.base import (
    RetailerProvider,
)

from backend.services.grocery_list import (
    GroceryListService,
)

from backend.services.basket_optimization import (
    BasketOptimizationService,
)

from backend.services.grocery_list_optimization import (
    GroceryListOptimizationService,
)

def build_ingredient_product_matcher(
    product_mappings: list[
        IngredientProductMappingRequest
    ],
) -> InMemoryIngredientProductMatcher:

    mappings = [
        IngredientProductMapping(
            ingredient_id=mapping.ingredient_id,
            retailer=mapping.retailer,
            product_id=mapping.product_id,
        )
        for mapping in product_mappings
    ]

    return InMemoryIngredientProductMatcher(
        mappings=mappings
    )


def build_grocery_list_optimization_service(
    db: Session,
    provider: RetailerProvider,
    product_mappings: list[IngredientProductMappingRequest],
) -> GroceryListOptimizationService:

    matcher = build_ingredient_product_matcher(
        product_mappings=product_mappings,
    )

    basket_service = BasketOptimizationService(
        providers=[provider],
        matcher=matcher,
    )

    grocery_list_service = GroceryListService(db=db)

    return GroceryListOptimizationService(
        grocery_list_service=grocery_list_service,
        basket_optimization_service=basket_service,
    )