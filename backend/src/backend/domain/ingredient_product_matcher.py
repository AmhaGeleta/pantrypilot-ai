from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class IngredientProductMapping:
    ingredient_id: int
    retailer: str
    product_id: str


class IngredientProductMatcher(ABC):

    @abstractmethod
    def find_product_ids(
        self,
        ingredient_id: int,
        retailer: str,
    ) -> tuple[str, ...]:

        raise NotImplementedError


class InMemoryIngredientProductMatcher(
    IngredientProductMatcher
):

    def __init__(
        self,
        mappings: list[IngredientProductMapping],
    ):

        product_ids: dict[
            tuple[int, str],
            list[str],
        ] = {}

        for mapping in mappings:

            if mapping.ingredient_id <= 0:
                raise ValueError(
                    "Ingredient ID must be greater than zero"
                )

            retailer = mapping.retailer.strip().lower()

            if not retailer:
                raise ValueError(
                    "Retailer cannot be blank"
                )

            product_id = mapping.product_id.strip()

            if not product_id:
                raise ValueError(
                    "Product ID cannot be blank"
                )

            key = (
                mapping.ingredient_id,
                retailer,
            )

            if key not in product_ids:
                product_ids[key] = []

            if product_id not in product_ids[key]:
                product_ids[key].append(product_id)

        self._product_ids = {
            key: tuple(ids)
            for key, ids in product_ids.items()
        }

    def find_product_ids(
        self,
        ingredient_id: int,
        retailer: str,
    ) -> tuple[str, ...]:

        if ingredient_id <= 0:
            raise ValueError(
                "Ingredient ID must be greater than zero"
            )

        retailer = retailer.strip().lower()

        if not retailer:
            raise ValueError(
                "Retailer cannot be blank"
            )

        return self._product_ids.get(
            (ingredient_id, retailer),
            (),
        )