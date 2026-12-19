from dataclasses import dataclass

from backend.domain.unit_converter import normalize_unit

from backend.domain.unit_price_calculator import (
    UnitPrice,
    calculate_unit_price,
)

from backend.integrations.retailers.base import (
    RetailerProvider,
    RetailerProviderError,
)

from backend.integrations.retailers.models import (
    RetailerLocation,
    RetailerOffer,
)


@dataclass(frozen=True, slots=True)
class ComparedOffer:
    offer: RetailerOffer
    unit_price: UnitPrice


@dataclass(frozen=True, slots=True)
class ExcludedOffer:
    offer: RetailerOffer
    reason: str


@dataclass(frozen=True, slots=True)
class PriceComparisonResult:
    target_unit: str
    currency: str
    ranked_offers: tuple[ComparedOffer, ...]
    excluded_offers: tuple[ExcludedOffer, ...]


@dataclass(frozen=True, slots=True)
class OfferRetrievalFailure:
    location: RetailerLocation
    reason: str


@dataclass(frozen=True, slots=True)
class ProductComparisonResult:
    product_id: str
    locations: tuple[RetailerLocation, ...]
    comparison: PriceComparisonResult
    retrieval_failures: tuple[OfferRetrievalFailure, ...]
    locations_without_offers: tuple[RetailerLocation, ...]


def compare_offers(
    offers: list[RetailerOffer],
    *,
    target_unit: str,
    currency: str = "USD",
    allow_promotional: bool = True,
    allow_unknown_stock: bool = True,
) -> PriceComparisonResult:

    canonical_unit = normalize_unit(target_unit)
    currency = currency.strip().upper()

    if not currency:
        raise ValueError("Currency cannot be blank")

    ranked_offers: list[ComparedOffer] = []
    excluded_offers: list[ExcludedOffer] = []

    for offer in offers:

        # Exclude offers with a different currency.
        if offer.currency.strip().upper() != currency:
            excluded_offers.append(
                ExcludedOffer(
                    offer=offer,
                    reason="Currency mismatch",
                )
            )
            continue

        # Exclude products explicitly marked as out of stock.
        if offer.in_stock is False:
            excluded_offers.append(
                ExcludedOffer(
                    offer=offer,
                    reason="Product is out of stock",
                )
            )
            continue

        # Respect the caller's unknown-stock preference.
        if offer.in_stock is None and not allow_unknown_stock:
            excluded_offers.append(
                ExcludedOffer(
                    offer=offer,
                    reason="Stock status is unknown",
                )
            )
            continue

        # Calculate the normalized unit price.
        try:
            unit_price = calculate_unit_price(
                package_size=offer.product.package_size,
                regular_price=offer.regular_price,
                promotional_price=offer.promotional_price,
                target_unit=canonical_unit,
                allow_promotional=allow_promotional,
            )

        except ValueError as exc:
            excluded_offers.append(
                ExcludedOffer(
                    offer=offer,
                    reason=str(exc),
                )
            )
            continue

        # Exclude offers without sufficient pricing information.
        if unit_price is None:
            excluded_offers.append(
                ExcludedOffer(
                    offer=offer,
                    reason="Price or package size unavailable",
                )
            )
            continue

        ranked_offers.append(
            ComparedOffer(
                offer=offer,
                unit_price=unit_price,
            )
        )

    # Sort by unit price with deterministic tie-breaking.
    ranked_offers.sort(
        key=lambda item: (
            item.unit_price.amount,
            item.unit_price.effective_price.amount,
            item.offer.product.retailer,
            item.offer.location.location_id,
            item.offer.product.product_id,
            item.offer.item_id or "",
        )
    )

    return PriceComparisonResult(
        target_unit=canonical_unit,
        currency=currency,
        ranked_offers=tuple(ranked_offers),
        excluded_offers=tuple(excluded_offers),
    )


class PriceComparisonService:

    def __init__(
        self,
        provider: RetailerProvider,
    ):
        self.provider = provider

    def compare_product(
        self,
        product_id: str,
        postal_code: str,
        *,
        target_unit: str,
        radius_miles: int = 10,
        limit: int = 5,
        currency: str = "USD",
        allow_promotional: bool = True,
        allow_unknown_stock: bool = True,
    ) -> ProductComparisonResult:

        # Validate comparison parameters.
        product_id = product_id.strip()

        if not product_id:
            raise ValueError("Product ID cannot be blank")

        canonical_unit = normalize_unit(target_unit)

        currency = currency.strip().upper()

        if not currency:
            raise ValueError("Currency cannot be blank")

        # Discover nearby retailer locations.
        locations = self.provider.find_locations(
            postal_code=postal_code,
            radius_miles=radius_miles,
            limit=limit,
        )

        offers: list[RetailerOffer] = []
        failures: list[OfferRetrievalFailure] = []
        locations_without_offers: list[RetailerLocation] = []

        # Retrieve the product offer from each location.
        for location in locations:

            try:
                offer = self.provider.get_product_offer(
                    product_id=product_id,
                    location_id=location.location_id,
                )

            except RetailerProviderError as exc:

                failures.append(
                    OfferRetrievalFailure(
                        location=location,
                        reason=str(exc),
                    )
                )

                continue

            # Track locations that do not return an offer.
            if offer is None:
                locations_without_offers.append(location)
                continue

            offers.append(offer)

        # Compare successfully retrieved offers.
        comparison = compare_offers(
            offers,
            target_unit=canonical_unit,
            currency=currency,
            allow_promotional=allow_promotional,
            allow_unknown_stock=allow_unknown_stock,
        )

        # Return the complete comparison outcome.
        return ProductComparisonResult(
            product_id=product_id,
            locations=tuple(locations),
            comparison=comparison,
            retrieval_failures=tuple(failures),
            locations_without_offers=tuple(
                locations_without_offers
            ),
        )