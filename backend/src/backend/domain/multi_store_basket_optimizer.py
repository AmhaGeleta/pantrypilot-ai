from dataclasses import dataclass
from decimal import Decimal
from itertools import combinations

from backend.domain.basket_cost_calculator import (
    BasketRequirement,
    BasketItemPurchase,
    StoreBasketResult,
)

from backend.domain.unit_converter import (
    get_unit_definition,
)

from backend.integrations.retailers.models import (
    RetailerLocation,
)


@dataclass(frozen=True, slots=True)
class MultiStoreBasketPlan:
    locations: tuple[RetailerLocation, ...]
    purchases: tuple[BasketItemPurchase, ...]
    currency: str

    @property
    def total_cost(self) -> Decimal:
        return sum(
            (
                item.purchase.total_cost
                for item in self.purchases
            ),
            Decimal("0"),
        )

    @property
    def store_count(self) -> int:
        return len(self.locations)


@dataclass(frozen=True, slots=True)
class MultiStoreOptimizationResult:
    requirements: tuple[BasketRequirement, ...]
    store_results: tuple[StoreBasketResult, ...]
    plans: tuple[MultiStoreBasketPlan, ...]
    unavailable_requirements: tuple[BasketRequirement, ...]
    currency: str

    @property
    def best_plan(self) -> MultiStoreBasketPlan | None:
        if not self.plans:
            return None

        return self.plans[0]

    @property
    def is_complete(self) -> bool:
        return self.best_plan is not None


def _get_location_key(
    location: RetailerLocation,
) -> tuple[str, str]:

    return (
        location.retailer.strip().lower(),
        location.location_id,
    )


def optimize_basket(
    requirements: list[BasketRequirement],
    store_results: list[StoreBasketResult],
    *,
    max_stores: int = 2,
    currency: str = "USD",
) -> MultiStoreOptimizationResult:

    currency = currency.strip().upper()

    if not currency:
        raise ValueError("Currency cannot be blank")

    if not 1 <= max_stores <= 3:
        raise ValueError(
            "Maximum stores must be between 1 and 3"
        )

    if len(store_results) > 10:
        raise ValueError(
            "Cannot evaluate more than 10 store locations"
        )

    # Validate grocery requirements.
    seen_requirements: set[tuple[int, str]] = set()

    for requirement in requirements:

        if requirement.ingredient_id <= 0:
            raise ValueError(
                "Ingredient ID must be greater than zero"
            )

        if (
            not requirement.quantity.is_finite()
            or requirement.quantity <= 0
        ):
            raise ValueError(
                "Required quantity must be finite and greater than zero"
            )

        unit_definition = get_unit_definition(
            requirement.unit
        )

        key = (
            requirement.ingredient_id,
            unit_definition.base_unit,
        )

        if key in seen_requirements:
            raise ValueError(
                "Compatible ingredient requirements must be aggregated"
            )

        seen_requirements.add(key)

    expected_requirements = set(requirements)

    locations: dict[
        tuple[str, str],
        RetailerLocation,
    ] = {}

    store_purchases: dict[
        tuple[str, str],
        dict[BasketRequirement, BasketItemPurchase],
    ] = {}

    # Organize the purchases available at each store.
    for result in store_results:

        if result.currency.strip().upper() != currency:
            raise ValueError(
                "Store result currency mismatch"
            )

        location_key = _get_location_key(
            result.location
        )

        if location_key in locations:
            raise ValueError(
                "Duplicate store location"
            )

        result_requirements = [
            item.requirement
            for item in result.purchases
        ] + [
            item.requirement
            for item in result.unfulfilled_items
        ]

        if (
            len(result_requirements) != len(requirements)
            or set(result_requirements) != expected_requirements
        ):
            raise ValueError(
                "Store result requirements do not match basket requirements"
            )

        locations[location_key] = result.location

        store_purchases[location_key] = {}

        for item in result.purchases:

            if (
                _get_location_key(item.offer.location)
                != location_key
            ):
                raise ValueError(
                    "Purchase location does not match store result"
                )

            total_cost = item.purchase.total_cost

            if (
                not total_cost.is_finite()
                or total_cost < 0
            ):
                raise ValueError(
                    "Purchase cost must be finite and non-negative"
                )

            store_purchases[location_key][
                item.requirement
            ] = item

    # Identify ingredients unavailable at every store.
    unavailable_requirements = tuple(
        requirement
        for requirement in requirements
        if not any(
            requirement in purchases
            for purchases in store_purchases.values()
        )
    )

    # An empty grocery list requires no shopping.
    if not requirements:
        return MultiStoreOptimizationResult(
            requirements=(),
            store_results=tuple(store_results),
            plans=(
                MultiStoreBasketPlan(
                    locations=(),
                    purchases=(),
                    currency=currency,
                ),
            ),
            unavailable_requirements=(),
            currency=currency,
        )

    plans_by_locations: dict[
        tuple[tuple[str, str], ...],
        MultiStoreBasketPlan,
    ] = {}

    location_keys = sorted(locations)

    maximum_combination_size = min(
        max_stores,
        len(location_keys),
    )

    # Evaluate every permitted store combination.
    for count in range(
        1,
        maximum_combination_size + 1,
    ):

        for combination in combinations(
            location_keys,
            count,
        ):

            selected_purchases: list[
                BasketItemPurchase
            ] = []

            used_locations: set[
                tuple[str, str]
            ] = set()

            # Select the cheapest purchase for each requirement.
            for requirement in requirements:

                candidates = [
                    (
                        location_key,
                        store_purchases[location_key][requirement],
                    )
                    for location_key in combination
                    if requirement in store_purchases[location_key]
                ]

                if not candidates:
                    break

                best_location, best_purchase = min(
                    candidates,
                    key=lambda candidate: (
                        candidate[1].purchase.total_cost,
                        candidate[1].purchase.surplus_quantity,
                        candidate[0],
                        candidate[1].offer.product.product_id,
                        candidate[1].offer.item_id or "",
                    ),
                )

                selected_purchases.append(
                    best_purchase
                )

                used_locations.add(
                    best_location
                )

            # Discard incomplete shopping plans.
            if len(selected_purchases) != len(requirements):
                continue

            actual_location_keys = tuple(
                sorted(used_locations)
            )

            # Avoid duplicate plans.
            if actual_location_keys in plans_by_locations:
                continue

            plan = MultiStoreBasketPlan(
                locations=tuple(
                    locations[key]
                    for key in actual_location_keys
                ),
                purchases=tuple(selected_purchases),
                currency=currency,
            )

            plans_by_locations[
                actual_location_keys
            ] = plan

    # Rank the complete shopping plans.
    ranked_plans = sorted(
        plans_by_locations.values(),
        key=lambda plan: (
            plan.total_cost,
            plan.store_count,
            tuple(
                _get_location_key(location)
                for location in plan.locations
            ),
        ),
    )

    return MultiStoreOptimizationResult(
        requirements=tuple(requirements),
        store_results=tuple(store_results),
        plans=tuple(ranked_plans),
        unavailable_requirements=unavailable_requirements,
        currency=currency,
    )