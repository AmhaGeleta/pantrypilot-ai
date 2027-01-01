from dataclasses import dataclass

from decimal import Decimal

from backend.domain.travel_distance_calculator import (
    GeoPoint,
    calculate_distance_miles,
)

from backend.integrations.retailers.models import (
    RetailerLocation,
)

from backend.integrations.retailers.base import (
    RetailerProvider,
    RetailerProviderError,
)

from backend.domain.ingredient_product_matcher import (
    IngredientProductMatcher,
)

from backend.domain.basket_cost_calculator import (
    BasketRequirement,
    StoreBasketResult,
    calculate_store_basket,
)

from backend.integrations.retailers.models import (
    RetailerOffer,
)

from backend.domain.multi_store_basket_optimizer import (
    MultiStoreOptimizationResult,
    optimize_basket,
)

from backend.domain.combined_cost_optimizer import (
    CombinedOptimizationResult,
    optimize_combined_cost,
)

from collections.abc import Mapping

from langgraph.graph.state import CompiledStateGraph

from backend.agents.ingredient_product_search import (
    IngredientProductSearchState,
)

from backend.domain.ingredient_constraint import (
    IngredientConstraintSet,
)

from backend.domain.ingredient_product_search import (
    IngredientSearchQuery,
)

from backend.domain.basket_cost_calculator import (
    calculate_store_basket_from_accepted_offers,
)


@dataclass(frozen=True, slots=True)
class RetailerDiscoveryResult:
    retailer: str
    locations: tuple[RetailerLocation, ...]
    failure_reason: str | None = None


@dataclass(frozen=True, slots=True)
class ProductOfferRetrievalFailure:
    product_id: str
    reason: str


@dataclass(frozen=True, slots=True)
class StoreOfferRetrievalResult:
    location: RetailerLocation
    offers: tuple[RetailerOffer, ...]
    retrieval_failures: tuple[ProductOfferRetrievalFailure, ...]
    products_without_offers: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class BasketOptimizationResult:
    discovery_results: tuple[RetailerDiscoveryResult, ...]
    candidate_locations: tuple[RetailerLocation, ...]
    offer_results: tuple[StoreOfferRetrievalResult, ...]
    optimization: CombinedOptimizationResult


class BasketOptimizationService:

    def __init__(
        self,
        providers: list[RetailerProvider],
        matcher: IngredientProductMatcher,
    ):

        self.providers = tuple(providers)
        self.matcher = matcher

    def discover_stores(
        self,
        postal_code: str,
        radius_miles: int = 10,
        limit_per_retailer: int = 5,
    ) -> tuple[RetailerDiscoveryResult, ...]:

        postal_code = postal_code.strip()

        if (
            len(postal_code) != 5
            or not postal_code.isascii()
            or not postal_code.isdigit()
        ):
            raise ValueError("A valid US ZIP code is required")

        if radius_miles <= 0:
            raise ValueError(
                "Radius must be greater than zero"
            )

        if not 1 <= limit_per_retailer <= 10:
            raise ValueError(
                "Store limit must be between 1 and 10"
            )

        results: list[RetailerDiscoveryResult] = []

        for provider in self.providers:

            retailer = provider.retailer_name

            try:
                locations = provider.find_locations(
                    postal_code=postal_code,
                    radius_miles=radius_miles,
                    limit=limit_per_retailer,
                )

                results.append(
                    RetailerDiscoveryResult(
                        retailer=retailer,
                        locations=tuple(locations),
                    )
                )

            except RetailerProviderError as exc:

                results.append(
                    RetailerDiscoveryResult(
                        retailer=retailer,
                        locations=(),
                        failure_reason=str(exc),
                    )
                )

        return tuple(results)

    def _get_location_distance(
        self,
        origin: GeoPoint,
        location: RetailerLocation,
    ) -> Decimal:

        if (
            location.latitude is None
            or location.longitude is None
        ):
            return Decimal("Infinity")

        try:
            destination = GeoPoint(
                latitude=location.latitude,
                longitude=location.longitude,
            )

        except ValueError:
            return Decimal("Infinity")

        return calculate_distance_miles(
            origin,
            destination,
        )

    def _collect_unique_locations(
        self,
        discovery_results: tuple[RetailerDiscoveryResult, ...],
    ) -> tuple[RetailerLocation, ...]:

        unique_locations: dict[
            tuple[str, str],
            RetailerLocation,
        ] = {}

        for result in discovery_results:

            for location in result.locations:

                key = (
                    location.retailer.strip().lower(),
                    location.location_id,
                )

                if key not in unique_locations:
                    unique_locations[key] = location

        return tuple(unique_locations.values())


    def select_candidate_locations(
        self,
        discovery_results: tuple[RetailerDiscoveryResult, ...],
        origin: GeoPoint,
        max_locations: int = 10,
    ) -> tuple[RetailerLocation, ...]:

        if not 1 <= max_locations <= 10:
            raise ValueError(
                "Maximum locations must be between 1 and 10"
            )

        locations = self._collect_unique_locations(
            discovery_results
        )

        ranked_locations = sorted(
            locations,
            key=lambda location: (
                self._get_location_distance(
                    origin,
                    location,
                ),
                location.retailer.strip().lower(),
                location.location_id,
            ),
        )

        return tuple(
            ranked_locations[:max_locations]
        )


    def _collect_product_ids(
        self,
        requirements: list[BasketRequirement],
        retailer: str,
    ) -> tuple[str, ...]:

        product_ids: dict[str, None] = {}

        for requirement in requirements:

            matched_ids = self.matcher.find_product_ids(
                ingredient_id=requirement.ingredient_id,
                retailer=retailer,
            )

            for product_id in matched_ids:
                product_ids[product_id] = None

        return tuple(product_ids)


    def retrieve_store_offers(
        self,
        provider: RetailerProvider,
        location: RetailerLocation,
        requirements: list[BasketRequirement],
    ) -> StoreOfferRetrievalResult:

        if (
            provider.retailer_name.strip().lower()
            != location.retailer.strip().lower()
        ):
            raise ValueError(
                "Provider and store retailer must match"
            )

        product_ids = self._collect_product_ids(
            requirements=requirements,
            retailer=location.retailer,
        )

        offers: list[RetailerOffer] = []

        failures: list[ProductOfferRetrievalFailure] = []

        products_without_offers: list[str] = []

        for product_id in product_ids:

            try:
                offer = provider.get_product_offer(
                    product_id=product_id,
                    location_id=location.location_id,
                )

            except RetailerProviderError as exc:

                failures.append(
                    ProductOfferRetrievalFailure(
                        product_id=product_id,
                        reason=str(exc),
                    )
                )

                continue

            if offer is None:
                products_without_offers.append(
                    product_id
                )
                continue

            offers.append(offer)

        return StoreOfferRetrievalResult(
            location=location,
            offers=tuple(offers),
            retrieval_failures=tuple(failures),
            products_without_offers=tuple(
                products_without_offers
            ),
        )


    def retrieve_candidate_offers(
        self,
        locations: tuple[RetailerLocation, ...],
        requirements: list[BasketRequirement],
    ) -> tuple[StoreOfferRetrievalResult, ...]:

        providers_by_retailer: dict[
            str, RetailerProvider
        ] = {}

        for provider in self.providers:

            retailer = provider.retailer_name.strip().lower()

            if retailer in providers_by_retailer:
                raise ValueError(
                    f"Duplicate retailer provider: {retailer}"
                )

            providers_by_retailer[retailer] = provider

        results: list[StoreOfferRetrievalResult] = []

        for location in locations:

            retailer = location.retailer.strip().lower()

            provider = providers_by_retailer.get(
                retailer
            )

            if provider is None:
                raise ValueError(
                    f"No provider configured for retailer: {retailer}"
                )

            result = self.retrieve_store_offers(
                provider=provider,
                location=location,
                requirements=requirements,
            )

            results.append(result)

        return tuple(results)

    def calculate_candidate_baskets(
        self,
        requirements: list[BasketRequirement],
        offer_results: tuple[StoreOfferRetrievalResult, ...],
        *,
        currency: str = "USD",
        allow_promotional: bool = True,
        allow_unknown_stock: bool = True,
    ) -> tuple[StoreBasketResult, ...]:

        results: list[StoreBasketResult] = []

        for offer_result in offer_results:

            basket_result = calculate_store_basket(
                requirements=requirements,
                location=offer_result.location,
                offers=list(offer_result.offers),
                matcher=self.matcher,
                currency=currency,
                allow_promotional=allow_promotional,
                allow_unknown_stock=allow_unknown_stock,
            )

            results.append(basket_result)

        return tuple(results)

    def optimize_candidate_baskets(
        self,
        requirements: list[BasketRequirement],
        basket_results: tuple[StoreBasketResult, ...],
        *,
        max_stores: int = 2,
        currency: str = "USD",
    ) -> MultiStoreOptimizationResult:

        return optimize_basket(
        requirements=requirements,
        store_results=list(basket_results),
        max_stores=max_stores,
        currency=currency,
    )

    def optimize_candidate_costs(
    self,
    basket_result: MultiStoreOptimizationResult,
    origin: GeoPoint,
    cost_per_mile: Decimal,
) -> CombinedOptimizationResult:

        return optimize_combined_cost(
            basket_result=basket_result,
            origin=origin,
            cost_per_mile=cost_per_mile,
        )

    def optimize(
        self,
        requirements: list[BasketRequirement],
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
        if not 1 <= max_locations <= 10:
            raise ValueError(
                "Maximum locations must be between 1 and 10"
            )

        if not 1 <= max_stores <= 3:
            raise ValueError(
                "Maximum stores must be between 1 and 3"
            )

        if (
            not cost_per_mile.is_finite()
            or cost_per_mile < 0
        ):
            raise ValueError(
                "Cost per mile must be finite and non-negative"
            )

        currency = currency.strip().upper()

        if not currency:
            raise ValueError(
                "Currency cannot be blank"
            )

        discovery_results = self.discover_stores(
            postal_code=postal_code,
            radius_miles=radius_miles,
            limit_per_retailer=limit_per_retailer,
        )

        candidate_locations = self.select_candidate_locations(
            discovery_results=discovery_results,
            origin=origin,
            max_locations=max_locations,
        )

        offer_results = self.retrieve_candidate_offers(
            locations=candidate_locations,
            requirements=requirements,
        )
        basket_results = self.calculate_candidate_baskets(
            requirements=requirements,
            offer_results=offer_results,
            currency=currency,
            allow_promotional=allow_promotional,
            allow_unknown_stock=allow_unknown_stock,
        )

        basket_result = self.optimize_candidate_baskets(
            requirements=requirements,
            basket_results=basket_results,
            max_stores=max_stores,
            currency=currency,
        )

        combined_result = self.optimize_candidate_costs(
            basket_result=basket_result,
            origin=origin,
            cost_per_mile=cost_per_mile,
        )

        return BasketOptimizationResult(
            discovery_results=discovery_results,
            candidate_locations=candidate_locations,
            offer_results=offer_results,
            optimization=combined_result,
        )


    def calculate_agentic_store_basket(
        self,
        requirements: list[BasketRequirement],
        ingredient_names: Mapping[int, str],
        constraint_sets: Mapping[
            BasketRequirement,
            IngredientConstraintSet,
        ],
        location: RetailerLocation,
        search_graph: CompiledStateGraph,
        *,
        limit: int = 10,
    ) -> StoreBasketResult:

        if not 1 <= limit <= 20:

            raise ValueError(
                "Search limit must be between 1 and 20"
            )

        # Validate basket requirements before external API calls.

        calculate_store_basket_from_accepted_offers(
            requirements=requirements,
            location=location,
            accepted_offers={},
        )

        initial_states: list[
            IngredientProductSearchState
        ] = []

        # Prepare and validate each ingredient search.

        for requirement in requirements:

            ingredient_name = ingredient_names.get(
                requirement.ingredient_id
            )

            if ingredient_name is None:

                raise ValueError(
                    "Ingredient name is missing for "
                    f"ingredient ID {requirement.ingredient_id}"
                )

            constraint_set = constraint_sets.get(
                requirement
            )

            if constraint_set is None:

                raise ValueError(
                    "Constraint set is missing for "
                    f"ingredient ID {requirement.ingredient_id}"
                )

            if constraint_set.requirement != requirement:

                raise ValueError(
                    "Constraint set must match "
                    "the basket requirement"
                )

            query = IngredientSearchQuery(
                ingredient_id=requirement.ingredient_id,
                ingredient_name=ingredient_name,
            )

            initial_states.append(
                {
                    "query": query,
                    "requirement": requirement,
                    "constraint_set": constraint_set,
                    "location": location,
                    "limit": limit,
                }
            )

        accepted_offers: dict[
            BasketRequirement,
            tuple[RetailerOffer, ...],
        ] = {}

        # Invoke the agent independently for each ingredient.

        for state in initial_states:

            requirement = state["requirement"]

            result = search_graph.invoke(
                state,
                config={
                    "recursion_limit": 40,
                },
            )

            acceptance_result = result.get(
                "acceptance_result"
            )

            if (
                result.get("status") == "accepted"
                and acceptance_result is not None
            ):

                accepted_offers[requirement] = (
                    acceptance_result.accepted_offers
                )

            else:

                accepted_offers[requirement] = ()

        # Calculate the complete basket for this store.

        return calculate_store_basket_from_accepted_offers(
            requirements=requirements,
            location=location,
            accepted_offers=accepted_offers,
            currency="USD",
            allow_promotional=True,
            allow_unknown_stock=True,
        )


    def calculate_agentic_candidate_baskets(
        self,
        requirements: list[BasketRequirement],
        ingredient_names: Mapping[int, str],
        constraint_sets: Mapping[
            BasketRequirement,
            IngredientConstraintSet,
        ],
        locations: tuple[RetailerLocation, ...],
        search_graphs: Mapping[str, CompiledStateGraph],
        *,
        limit: int = 10,
    ) -> tuple[StoreBasketResult, ...]:

        if not 1 <= limit <= 20:
            raise ValueError(
                "Search limit must be between 1 and 20"
            )

        if not locations:
            raise ValueError(
                "At least one location is required"
            )

        # Validate retailer keys.
        for retailer in search_graphs:
            if not retailer or retailer != retailer.strip().lower():
                raise ValueError(
                    f"Invalid retailer name: {retailer}"
                )

        # Validate graph availability.
        for location in locations:
            if location.retailer not in search_graphs:
                raise ValueError(
                    f"No search graph configured for "
                    f"retailer: {location.retailer}"
                )

        # Prevent duplicate store calculations.
        location_keys = {
            (location.retailer, location.location_id)
            for location in locations
        }

        if len(location_keys) != len(locations):
            raise ValueError("Duplicate store locations")

        results: list[StoreBasketResult] = []

        for location in locations:

            result = self.calculate_agentic_store_basket(
                requirements=requirements,
                ingredient_names=ingredient_names,
                constraint_sets=constraint_sets,
                location=location,
                search_graph=search_graphs[location.retailer],
                limit=limit,
            )

            results.append(result)

        return tuple(results)


    def optimize_agentic_baskets(
        self,
        requirements: list[BasketRequirement],
        ingredient_names: Mapping[int, str],
        constraint_sets: Mapping[
            BasketRequirement,
            IngredientConstraintSet,
        ],
        locations: tuple[RetailerLocation, ...],
        search_graphs: Mapping[str, CompiledStateGraph],
        origin: GeoPoint,
        cost_per_mile: Decimal,
        *,
        max_stores: int = 2,
        limit: int = 10,
    ) -> CombinedOptimizationResult:

        if not 1 <= max_stores <= 3:

            raise ValueError(
                "Maximum stores must be between 1 and 3"
            )

        if (
            not cost_per_mile.is_finite()
            or cost_per_mile < 0
        ):

            raise ValueError(
                "Cost per mile must be finite and non-negative"
            )

        basket_results = self.calculate_agentic_candidate_baskets(
            requirements=requirements,
            ingredient_names=ingredient_names,
            constraint_sets=constraint_sets,
            locations=locations,
            search_graphs=search_graphs,
            limit=limit,
        )

        basket_result = self.optimize_candidate_baskets(
            requirements=requirements,
            basket_results=basket_results,
            max_stores=max_stores,
            currency="USD",
        )

        return self.optimize_candidate_costs(
            basket_result=basket_result,
            origin=origin,
            cost_per_mile=cost_per_mile,
        )