from dataclasses import dataclass

from decimal import Decimal

from backend.domain.multi_store_basket_optimizer import (
    MultiStoreBasketPlan,
    MultiStoreOptimizationResult,
)

from backend.domain.shopping_route_optimizer import (
    ShoppingRoute,
    optimize_shopping_route,
)

from backend.domain.travel_cost_calculator import (
    TravelCostEstimate,
)

from backend.domain.travel_distance_calculator import (
    GeoPoint,
)


@dataclass(frozen=True, slots=True)
class CombinedShoppingPlan:
    basket_plan: MultiStoreBasketPlan
    route: ShoppingRoute
    travel_estimate: TravelCostEstimate

    @property
    def grocery_cost(self) -> Decimal:

        return self.basket_plan.total_cost

    @property
    def travel_cost(self) -> Decimal:

        return self.travel_estimate.total_cost

    @property
    def total_cost(self) -> Decimal:

        return self.grocery_cost + self.travel_cost


    def __post_init__(self):

        if (
            self.basket_plan.currency.strip().upper()
            != self.travel_estimate.currency
        ):
            raise ValueError(
                "Basket and travel currencies must match"
            )

        basket_locations = {
            (
                location.retailer.strip().lower(),
                location.location_id,
            )
            for location in self.basket_plan.locations
        }

        route_locations = {
            (
                location.retailer.strip().lower(),
                location.location_id,
            )
            for location in self.route.locations
        }

        if (
            basket_locations != route_locations
            or len(basket_locations)
            != len(self.basket_plan.locations)
            or len(route_locations)
            != len(self.route.locations)
        ):
            raise ValueError(
                "Basket and route locations must match without duplicates"
            )

        if (
            self.route.total_distance_miles
            != self.travel_estimate.distance_miles
        ):
            raise ValueError(
                "Route and travel estimate distances must match"
            )


@dataclass(frozen=True, slots=True)
class ExcludedShoppingPlan:
    basket_plan: MultiStoreBasketPlan
    reason: str


@dataclass(frozen=True, slots=True)
class CombinedOptimizationResult:
    basket_result: MultiStoreOptimizationResult
    ranked_plans: tuple[CombinedShoppingPlan, ...]
    excluded_plans: tuple[ExcludedShoppingPlan, ...]

    @property
    def best_plan(self) -> CombinedShoppingPlan | None:

        if not self.ranked_plans:
            return None

        return self.ranked_plans[0]

    @property
    def is_complete(self) -> bool:

        return self.best_plan is not None


def optimize_combined_cost(
    basket_result: MultiStoreOptimizationResult,
    origin: GeoPoint,
    cost_per_mile: Decimal,
) -> CombinedOptimizationResult:

    if (
        not cost_per_mile.is_finite()
        or cost_per_mile < 0
    ):
        raise ValueError(
            "Cost per mile must be finite and non-negative"
        )

    currency = basket_result.currency.strip().upper()

    if not currency:
        raise ValueError("Currency cannot be blank")

    candidates: list[CombinedShoppingPlan] = []

    excluded_plans: list[ExcludedShoppingPlan] = []

    for basket_plan in basket_result.plans:

        if basket_plan.currency.strip().upper() != currency:
            raise ValueError("Basket plan currency mismatch")

        try:
            route = optimize_shopping_route(
                origin=origin,
                locations=basket_plan.locations,
            )

        except ValueError as exc:

            excluded_plans.append(
                ExcludedShoppingPlan(
                    basket_plan=basket_plan,
                    reason=str(exc),
                )
            )

            continue

        travel_estimate = TravelCostEstimate(
            distance_miles=route.total_distance_miles,
            cost_per_mile=cost_per_mile,
            currency=currency,
        )

        candidates.append(
            CombinedShoppingPlan(
                basket_plan=basket_plan,
                route=route,
                travel_estimate=travel_estimate,
            )
        )

    ranked_plans = sorted(
        candidates,
        key=lambda candidate: (
            candidate.total_cost,
            candidate.basket_plan.store_count,
            candidate.route.total_distance_miles,
            tuple(
                (
                    location.retailer.strip().lower(),
                    location.location_id,
                )
                for location in candidate.route.locations
            ),
        ),
    )

    return CombinedOptimizationResult(
        basket_result=basket_result,
        ranked_plans=tuple(ranked_plans),
        excluded_plans=tuple(excluded_plans),
    )