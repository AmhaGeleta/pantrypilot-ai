from dataclasses import dataclass

from backend.integrations.retailers.models import (
    RetailerLocation,
    RetailerOffer,
)

@dataclass(frozen=True, slots=True)
class IngredientSearchQuery:
    ingredient_id: int
    ingredient_name: str

    def __post_init__(self):

        if self.ingredient_id <= 0:
            raise ValueError(
                "Ingredient ID must be greater than zero"
            )

        name = self.ingredient_name.strip()

        if not name:
            raise ValueError(
                "Ingredient name cannot be blank"
            )

        object.__setattr__(
            self,
            "ingredient_name",
            name,
        )

@dataclass(frozen=True, slots=True)
class IngredientProductSearchResult:
    query: IngredientSearchQuery
    location: RetailerLocation
    offers: tuple[RetailerOffer, ...]
    failure_reason: str | None = None
