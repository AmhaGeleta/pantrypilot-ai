from dataclasses import dataclass

from backend.integrations.retailers.models import (
    RetailerOffer,
)

from backend.domain.ingredient_product_search import (
    IngredientProductSearchResult,
)

from backend.domain.basket_cost_calculator import (
    BasketRequirement,
)

from backend.domain.unit_converter import (
    normalize_unit,
)

from backend.domain.unit_price_calculator import (
    calculate_unit_price,
)

@dataclass(frozen=True, slots=True)
class ExcludedProductCandidate:
    offer: RetailerOffer
    reason: str


@dataclass(frozen=True, slots=True)
class ProductCandidateFilterResult:
    requirement: BasketRequirement
    search_result: IngredientProductSearchResult
    eligible_offers: tuple[RetailerOffer, ...]
    excluded_candidates: tuple[ExcludedProductCandidate, ...]


def filter_product_candidates(
    search_result: IngredientProductSearchResult,
    requirement: BasketRequirement,
    *,
    currency: str = "USD",
    allow_promotional: bool = True,
    allow_unknown_stock: bool = True,
) -> ProductCandidateFilterResult:

    if (
        search_result.query.ingredient_id
        != requirement.ingredient_id
    ):
        raise ValueError(
            "Search result and requirement ingredient IDs must match"
        )

    if (
        not requirement.quantity.is_finite()
        or requirement.quantity <= 0
    ):
        raise ValueError(
            "Required quantity must be finite and positive"
        )

    canonical_unit = normalize_unit(
        requirement.unit,
    )

    expected_retailer = (
        search_result.location.retailer.strip().lower()
    )

    expected_location_id = (
        search_result.location.location_id
    )

    currency = currency.strip().upper()

    if not currency:
        raise ValueError(
            "Currency cannot be blank"
        )
    
    eligible_offers: list[RetailerOffer] = []

    excluded_candidates: list[ExcludedProductCandidate] = []

    for offer in search_result.offers:

        if (
            offer.product.retailer.strip().lower()
            != expected_retailer
            or offer.location.retailer.strip().lower()
            != expected_retailer
        ):
            excluded_candidates.append(
                ExcludedProductCandidate(
                    offer=offer,
                    reason="Retailer mismatch",
                )
            )

            continue

        if (
            offer.location.location_id
            != expected_location_id
        ):
            excluded_candidates.append(
                ExcludedProductCandidate(
                    offer=offer,
                    reason="Store location mismatch",
                )
            )

            continue

        if offer.currency.strip().upper() != currency:

            excluded_candidates.append(
                ExcludedProductCandidate(
                    offer=offer,
                    reason="Currency mismatch",
                )
            )

            continue

        if offer.in_stock is False:

            excluded_candidates.append(
                ExcludedProductCandidate(
                    offer=offer,
                    reason="Product is out of stock",
                )
            )

            continue

        if (
            offer.in_stock is None
            and not allow_unknown_stock
        ):
            excluded_candidates.append(
                ExcludedProductCandidate(
                    offer=offer,
                    reason="Stock status is unknown",
                )
            )

            continue

        try:

            unit_price = calculate_unit_price(
                package_size=offer.product.package_size,
                regular_price=offer.regular_price,
                promotional_price=offer.promotional_price,
                target_unit=canonical_unit,
                allow_promotional=allow_promotional,
            )

        except ValueError as exc:

            excluded_candidates.append(
                ExcludedProductCandidate(
                    offer=offer,
                    reason=str(exc),
                )
            )

            continue

        if unit_price is None:

            excluded_candidates.append(
                ExcludedProductCandidate(
                    offer=offer,
                    reason="Price or package size unavailable",
                )
            )

            continue

        eligible_offers.append(offer)

    return ProductCandidateFilterResult(
        requirement=requirement,
        search_result=search_result,
        eligible_offers=tuple(eligible_offers),
        excluded_candidates=tuple(excluded_candidates),
    )