from datetime import datetime, timezone
from decimal import Decimal

import pytest

from backend.integrations.retailers.base import (
    RetailerProvider,
    RetailerProviderError,
)

from backend.integrations.retailers.models import (
    RetailerLocation,
    RetailerProduct,
    RetailerOffer,
)

from backend.services.price_comparison import (
    PriceComparisonService,
    ProductComparisonResult,
)

class FakeRetailerProvider(RetailerProvider):

    def __init__(
        self,
        locations,
        offers,
        discovery_error=None,
    ):
        self.locations = locations
        self.offers = offers
        self.discovery_error = discovery_error

        self.discovery_calls = []
        self.offer_calls = []

    @property
    def retailer_name(self) -> str:
        return "fake"

    def find_locations(
        self,
        postal_code: str,
        radius_miles: int = 10,
        limit: int = 10,
    ) -> list[RetailerLocation]:

        self.discovery_calls.append(
            (postal_code, radius_miles, limit)
        )

        if self.discovery_error is not None:
            raise self.discovery_error

        return self.locations[:limit]

    def search_products(
        self,
        query: str,
        location_id: str,
        limit: int = 20,
    ) -> list[RetailerOffer]:

        raise NotImplementedError

    def get_product_offer(
        self,
        product_id: str,
        location_id: str,
    ) -> RetailerOffer | None:

        self.offer_calls.append(
            (product_id, location_id)
        )

        result = self.offers.get(location_id)

        if isinstance(result, Exception):
            raise result

        return result

def make_location(location_id: str) -> RetailerLocation:

    return RetailerLocation(
        retailer="fake",
        location_id=location_id,
        name=f"Store {location_id}",
        postal_code="87111",
    )


def make_offer(
    location: RetailerLocation,
    price: str | None = "5.49",
    promo: str | None = None,
    size: str = "1 gal",
    in_stock: bool | None = True,
) -> RetailerOffer:

    return RetailerOffer(
        product=RetailerProduct(
            retailer="fake",
            product_id="0001111082556",
            name="Milk",
            package_size=size,
        ),
        location=location,
        regular_price=(
            Decimal(price) if price is not None else None
        ),
        promotional_price=(
            Decimal(promo) if promo is not None else None
        ),
        currency="USD",
        in_stock=in_stock,
        observed_at=datetime(
            2026, 12, 19, tzinfo=timezone.utc
        ),
    )


def test_compare_product_success():

    location_a = make_location("100")
    location_b = make_location("200")

    provider = FakeRetailerProvider(
        locations=[location_a, location_b],
        offers={
            "100": make_offer(
                location_a,
                price="3.29",
                size="1/2 gal",
            ),
            "200": make_offer(
                location_b,
                price="5.49",
                size="1 gal",
            ),
        },
    )

    service = PriceComparisonService(provider)

    result = service.compare_product(
        product_id="0001111082556",
        postal_code="87111",
        target_unit="gal",
        radius_miles=15,
        limit=2,
    )

    assert isinstance(result, ProductComparisonResult)

    assert result.product_id == "0001111082556"
    assert len(result.locations) == 2

    assert len(result.comparison.ranked_offers) == 2
    assert result.comparison.excluded_offers == ()
    assert result.retrieval_failures == ()
    assert result.locations_without_offers == ()

    assert result.comparison.target_unit == "gallon"

    assert [
        item.offer.location.location_id
        for item in result.comparison.ranked_offers
    ] == ["200", "100"]

    assert [
        item.unit_price.amount
        for item in result.comparison.ranked_offers
    ] == [
        Decimal("5.49"),
        Decimal("6.58"),
    ]

    assert provider.discovery_calls == [
        ("87111", 15, 2)
    ]

    assert provider.offer_calls == [
        ("0001111082556", "100"),
        ("0001111082556", "200"),
    ]

def test_compare_product_partial_failure():

    location_a = make_location("100")
    location_b = make_location("200")
    location_c = make_location("300")
    location_d = make_location("400")

    provider = FakeRetailerProvider(
        locations=[
            location_a,
            location_b,
            location_c,
            location_d,
        ],
        offers={
            "100": RetailerProviderError(
                "API request failed: HTTP 503"
            ),
            "200": make_offer(location_b),
            "300": None,
            "400": make_offer(
                location_d,
                price=None,
            ),
        },
    )

    service = PriceComparisonService(provider)

    result = service.compare_product(
        product_id="0001111082556",
        postal_code="87111",
        target_unit="gal",
    )

    assert len(result.locations) == 4

    assert len(result.comparison.ranked_offers) == 1
    assert len(result.comparison.excluded_offers) == 1
    assert len(result.retrieval_failures) == 1
    assert len(result.locations_without_offers) == 1

    assert (
        result.comparison.ranked_offers[0]
        .offer.location.location_id
        == "200"
    )

    assert result.retrieval_failures[0].location == location_a

    assert result.retrieval_failures[0].reason == (
        "API request failed: HTTP 503"
    )

    assert result.locations_without_offers == (
        location_c,
    )

    assert (
        result.comparison.excluded_offers[0].offer.location
        == location_d
    )

    assert len(provider.offer_calls) == 4


def test_compare_product_all_stores_fail():

    location_a = make_location("100")
    location_b = make_location("200")

    provider = FakeRetailerProvider(
        locations=[location_a, location_b],
        offers={
            "100": RetailerProviderError("HTTP 503"),
            "200": RetailerProviderError("HTTP 429"),
        },
    )

    service = PriceComparisonService(provider)

    result = service.compare_product(
        product_id="0001111082556",
        postal_code="87111",
        target_unit="gal",
    )

    assert result.comparison.ranked_offers == ()
    assert result.comparison.excluded_offers == ()
    assert len(result.retrieval_failures) == 2
    assert result.locations_without_offers == ()


def test_compare_product_no_locations():

    provider = FakeRetailerProvider(
        locations=[],
        offers={},
    )

    service = PriceComparisonService(provider)

    result = service.compare_product(
        product_id="0001111082556",
        postal_code="87111",
        target_unit="gal",
    )

    assert result.locations == ()
    assert result.comparison.ranked_offers == ()
    assert result.comparison.excluded_offers == ()
    assert result.retrieval_failures == ()
    assert result.locations_without_offers == ()

    assert provider.offer_calls == []


def test_compare_product_discovery_failure():

    provider = FakeRetailerProvider(
        locations=[],
        offers={},
        discovery_error=RetailerProviderError(
            "Store discovery failed"
        ),
    )

    service = PriceComparisonService(provider)

    with pytest.raises(
        RetailerProviderError,
        match="Store discovery failed",
    ):

        service.compare_product(
            product_id="0001111082556",
            postal_code="87111",
            target_unit="gal",
        )

    assert provider.offer_calls == []


def test_compare_product_unexpected_error():

    location = make_location("100")

    provider = FakeRetailerProvider(
        locations=[location],
        offers={
            "100": RuntimeError("Unexpected application error")
        },
    )

    service = PriceComparisonService(provider)

    with pytest.raises(
        RuntimeError,
        match="Unexpected application error",
    ):

        service.compare_product(
            product_id="0001111082556",
            postal_code="87111",
            target_unit="gal",
        )


@pytest.mark.parametrize(
    "product_id,target_unit,currency",
    [
        ("   ", "gal", "USD"),
        ("0001111082556", "xyz", "USD"),
        ("0001111082556", "gal", "   "),
    ],
    ids=[
        "blank-product-id",
        "unsupported-target-unit",
        "blank-currency",
    ],
)
def test_compare_product_invalid_parameters(
    product_id,
    target_unit,
    currency,
):
    provider = FakeRetailerProvider(
        locations=[],
        offers={},
    )

    service = PriceComparisonService(provider)

    with pytest.raises(ValueError):

        service.compare_product(
            product_id=product_id,
            postal_code="87111",
            target_unit=target_unit,
            currency=currency,
        )

    assert provider.discovery_calls == []
    assert provider.offer_calls == []


def test_compare_product_respects_preferences():

    location_a = make_location("100")
    location_b = make_location("200")

    provider = FakeRetailerProvider(
        locations=[location_a, location_b],
        offers={
            "100": make_offer(
                location_a,
                price="6.00",
                promo="4.00",
                in_stock=True,
            ),
            "200": make_offer(
                location_b,
                price="3.00",
                in_stock=None,
            ),
        },
    )

    service = PriceComparisonService(provider)

    result = service.compare_product(
        product_id="0001111082556",
        postal_code="87111",
        target_unit="gal",
        allow_promotional=False,
        allow_unknown_stock=False,
    )

    assert len(result.comparison.ranked_offers) == 1
    assert len(result.comparison.excluded_offers) == 1

    ranked_offer = result.comparison.ranked_offers[0]

    assert ranked_offer.unit_price.amount == Decimal("6.00")

    assert result.comparison.excluded_offers[0].reason == (
        "Stock status is unknown"
    )
