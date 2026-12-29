from dataclasses import dataclass

from backend.integrations.retailers.models import (
    RetailerLocation,
    RetailerOffer,
)


@dataclass(frozen=True, slots=True)
class IngredientSearchQuery:

    ingredient_id: int
    ingredient_name: str
    search_term: str | None = None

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

        if self.search_term is not None:

            if not isinstance(self.search_term, str):
                raise ValueError(
                    "Search term must be a string"
                )

            search_term = self.search_term.strip()

            if not search_term:
                raise ValueError(
                    "Search term cannot be blank"
                )

            object.__setattr__(
                self,
                "search_term",
                search_term,
            )


@dataclass(frozen=True, slots=True)
class IngredientProductSearchResult:

    query: IngredientSearchQuery
    location: RetailerLocation
    offers: tuple[RetailerOffer, ...]
    failure_reason: str | None = None