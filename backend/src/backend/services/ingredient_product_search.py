from backend.integrations.retailers.base import (
    RetailerProvider,
    RetailerProviderError,
)

from backend.domain.ingredient_product_search import (
    IngredientSearchQuery,
    IngredientProductSearchResult,
)

from backend.integrations.retailers.models import (
    RetailerLocation,
)

class IngredientProductSearchService:

    def __init__(
        self,
        provider: RetailerProvider,
    ):
        self.provider = provider


    def search(
        self,
        query: IngredientSearchQuery,
        location: RetailerLocation,
        *,
        limit: int = 10,
    ) -> IngredientProductSearchResult:

        provider_retailer = (
            self.provider.retailer_name.strip().lower()
        )

        location_retailer = (
            location.retailer.strip().lower()
        )

        if provider_retailer != location_retailer:
            raise ValueError(
                "Location retailer must match provider retailer"
            )

        if not 1 <= limit <= 20:
            raise ValueError(
                "Search limit must be between 1 and 20"
            )

        if not location.location_id.strip():
            raise ValueError(
                "Location ID cannot be blank"
            )
            
        try:

            offers = self.provider.search_products(
                query=query.search_term or query.ingredient_name,
                location_id=location.location_id,
                limit=limit,
            )

        except RetailerProviderError as exc:

            return IngredientProductSearchResult(
                query=query,
                location=location,
                offers=(),
                failure_reason=str(exc),
            )

        return IngredientProductSearchResult(
            query=query,
            location=location,
            offers=tuple(offers),
        )