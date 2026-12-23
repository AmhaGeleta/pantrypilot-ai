from dataclasses import FrozenInstanceError
from decimal import Decimal

import pytest

from backend.domain.travel_cost_calculator import (
    TravelCostEstimate,
)


def test_create_travel_cost_estimate():

    estimate = TravelCostEstimate(
        distance_miles=Decimal("10"),
        cost_per_mile=Decimal("0.12"),
    )

    assert estimate.distance_miles == Decimal("10")
    assert estimate.cost_per_mile == Decimal("0.12")
    assert estimate.currency == "USD"


@pytest.mark.parametrize(
    "distance,cost_per_mile,expected_cost",
    [
        ("10", "0.12", "1.20"),
        ("20", "0.25", "5.00"),
        ("100", "0.50", "50.00"),
        ("3.456", "0.12", "0.41472"),
        ("0", "0.12", "0"),
        ("10", "0", "0"),
        ("0", "0", "0"),
        ("0.1", "0.1", "0.01"),
    ],
    ids=[
        "standard-calculation",
        "twenty-mile-trip",
        "hundred-mile-trip",
        "fractional-distance",
        "zero-distance",
        "zero-cost-per-mile",
        "both-zero",
        "decimal-precision",
    ],
)
def test_total_cost(
    distance,
    cost_per_mile,
    expected_cost,
):

    estimate = TravelCostEstimate(
        distance_miles=Decimal(distance),
        cost_per_mile=Decimal(cost_per_mile),
    )

    assert estimate.total_cost == Decimal(expected_cost)


@pytest.mark.parametrize(
    "distance",
    [
        Decimal("-1"),
        Decimal("-0.01"),
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ],
)
def test_invalid_distance(distance):

    with pytest.raises(
        ValueError,
        match="Distance must be finite and non-negative",
    ):
        TravelCostEstimate(
            distance_miles=distance,
            cost_per_mile=Decimal("0.12"),
        )


@pytest.mark.parametrize(
    "cost_per_mile",
    [
        Decimal("-1"),
        Decimal("-0.01"),
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ],
)
def test_invalid_cost_per_mile(cost_per_mile):

    with pytest.raises(
        ValueError,
        match="Cost per mile must be finite and non-negative",
    ):
        TravelCostEstimate(
            distance_miles=Decimal("10"),
            cost_per_mile=cost_per_mile,
        )


@pytest.mark.parametrize(
    "currency,expected_currency",
    [
        ("USD", "USD"),
        ("usd", "USD"),
        ("  usd  ", "USD"),
        (" eur ", "EUR"),
    ],
)
def test_currency_normalization(
    currency,
    expected_currency,
):

    estimate = TravelCostEstimate(
        distance_miles=Decimal("10"),
        cost_per_mile=Decimal("0.12"),
        currency=currency,
    )

    assert estimate.currency == expected_currency


@pytest.mark.parametrize(
    "currency",
    ["", "   "],
)
def test_invalid_currency(currency):

    with pytest.raises(
        ValueError,
        match="Currency cannot be blank",
    ):
        TravelCostEstimate(
            distance_miles=Decimal("10"),
            cost_per_mile=Decimal("0.12"),
            currency=currency,
        )


def test_travel_cost_estimate_is_immutable():

    estimate = TravelCostEstimate(
        distance_miles=Decimal("10"),
        cost_per_mile=Decimal("0.12"),
    )

    with pytest.raises(FrozenInstanceError):
        estimate.distance_miles = Decimal("20")


def test_total_cost_returns_decimal():

    estimate = TravelCostEstimate(
        distance_miles=Decimal("10"),
        cost_per_mile=Decimal("0.12"),
    )

    assert isinstance(
        estimate.total_cost,
        Decimal,
    )


def test_total_cost_is_not_rounded_prematurely():

    estimate = TravelCostEstimate(
        distance_miles=Decimal("1.2345"),
        cost_per_mile=Decimal("0.1234"),
    )

    assert estimate.total_cost == Decimal("0.15233730")