from dataclasses import dataclass
from decimal import Decimal

from backend.domain.ingredient_product_matcher import (
    IngredientProductMatcher,
)

from backend.domain.package_purchase_calculator import (
    PackagePurchase,
    calculate_package_purchase,
)

from backend.domain.unit_converter import (
    get_unit_definition,
)

from backend.integrations.retailers.models import (
    RetailerLocation,
    RetailerOffer,
)


@dataclass(frozen=True, slots=True)
class BasketRequirement:
    ingredient_id: int
    quantity: Decimal
    unit: str


@dataclass(frozen=True, slots=True)
class BasketItemPurchase:
    requirement: BasketRequirement
    offer: RetailerOffer
    purchase: PackagePurchase


@dataclass(frozen=True, slots=True)
class UnfulfilledBasketItem:
    requirement: BasketRequirement
    reason: str


@dataclass(frozen=True, slots=True)
class StoreBasketResult:
    location: RetailerLocation
    currency: str
    purchases: tuple[BasketItemPurchase, ...]
    unfulfilled_items: tuple[UnfulfilledBasketItem, ...]
    subtotal: Decimal

    @property
    def is_complete(self) -> bool:
        return not self.unfulfilled_items

    @property
    def total_cost(self) -> Decimal | None:
        if not self.is_complete:
            return None

        return self.subtotal


def calculate_store_basket(
    requirements: list[BasketRequirement],
    location: RetailerLocation,
    offers: list[RetailerOffer],
    matcher: IngredientProductMatcher,
    *,
    currency: str = "USD",
    allow_promotional: bool = True,
    allow_unknown_stock: bool = True,
) -> StoreBasketResult:

    currency = currency.strip().upper()

    if not currency:
        raise ValueError("Currency cannot be blank")

    retailer = location.retailer.strip().lower()

    purchases: list[BasketItemPurchase] = []
    unfulfilled_items: list[UnfulfilledBasketItem] = []

    seen_requirements: set[tuple[int, str]] = set()

    subtotal = Decimal("0")

    # Validate each grocery requirement.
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

        # Retrieve eligible product IDs.
        product_ids = set(
            matcher.find_product_ids(
                ingredient_id=requirement.ingredient_id,
                retailer=retailer,
            )
        )

        if not product_ids:
            unfulfilled_items.append(
                UnfulfilledBasketItem(
                    requirement=requirement,
                    reason="No product mappings found",
                )
            )
            continue

        candidates: list[BasketItemPurchase] = []

        # Evaluate available offers.
        for offer in offers:

            if (
                offer.product.retailer.strip().lower()
                != retailer
            ):
                continue

            if (
                offer.location.retailer.strip().lower()
                != retailer
            ):
                continue

            if (
                offer.location.location_id
                != location.location_id
            ):
                continue

            if offer.product.product_id not in product_ids:
                continue

            if offer.currency.strip().upper() != currency:
                continue

            if offer.in_stock is False:
                continue

            if (
                offer.in_stock is None
                and not allow_unknown_stock
            ):
                continue

            try:
                purchase = calculate_package_purchase(
                    required_quantity=requirement.quantity,
                    required_unit=requirement.unit,
                    package_size=offer.product.package_size,
                    regular_price=offer.regular_price,
                    promotional_price=offer.promotional_price,
                    allow_promotional=allow_promotional,
                )

            except ValueError:
                continue

            if purchase is None:
                continue

            candidates.append(
                BasketItemPurchase(
                    requirement=requirement,
                    offer=offer,
                    purchase=purchase,
                )
            )

        if not candidates:
            unfulfilled_items.append(
                UnfulfilledBasketItem(
                    requirement=requirement,
                    reason="No eligible offers found",
                )
            )
            continue

        # Select the cheapest actual purchase.
        best_candidate = min(
            candidates,
            key=lambda candidate: (
                candidate.purchase.total_cost,
                candidate.purchase.surplus_quantity,
                candidate.offer.product.product_id,
                candidate.offer.item_id or "",
            ),
        )

        purchases.append(best_candidate)

        subtotal += best_candidate.purchase.total_cost

    return StoreBasketResult(
        location=location,
        currency=currency,
        purchases=tuple(purchases),
        unfulfilled_items=tuple(unfulfilled_items),
        subtotal=subtotal,
    )