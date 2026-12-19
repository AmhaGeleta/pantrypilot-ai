from decimal import Decimal

import pytest

from backend.domain.effective_price_calculator import (
    EffectivePrice,
    PriceSource,
    calculate_effective_price,
)


@pytest.mark.parametrize(
    "regular,promo,expected_amount,expected_source",
    [
        ("3.69", "3.29", "3.29", PriceSource.PROMOTIONAL),
        ("3.69", None, "3.69", PriceSource.REGULAR),
        (None, "3.29", "3.29", PriceSource.PROMOTIONAL),
        ("3.69", "4.29", "3.69", PriceSource.REGULAR),
        ("3.69", "3.69", "3.69", PriceSource.REGULAR),
        ("0", None, "0", PriceSource.REGULAR),
        ("3.69", "0", "0", PriceSource.PROMOTIONAL),
        ("0", "3.29", "0", PriceSource.REGULAR),
    ],
    ids=[
        "cheaper-promotion",
        "regular-only",
        "promotion-only",
        "higher-promotion",
        "equal-prices",
        "zero-regular-price",
        "zero-promotional-price",
        "zero-regular-with-promotion",
    ],
)
def test_calculate_effective_price(
    regular,
    promo,
    expected_amount,
    expected_source,
):
    result = calculate_effective_price(
        Decimal(regular) if regular is not None else None,
        Decimal(promo) if promo is not None else None,
    )

    assert result == EffectivePrice(
        amount=Decimal(expected_amount),
        source=expected_source,
    )


def test_calculate_effective_price_missing_prices():

    result = calculate_effective_price(
        regular_price=None,
        promotional_price=None,
    )

    assert result is None


@pytest.mark.parametrize(
    "regular,promo,expected",
    [
        ("3.69", "3.29", "3.69"),
        ("3.69", None, "3.69"),
        (None, "3.29", None),
        (None, None, None),
        ("3.69", "0", "3.69"),
    ],
    ids=[
        "ignore-cheaper-promotion",
        "regular-only",
        "promotion-only",
        "missing-prices",
        "ignore-zero-promotion",
    ],
)
def test_calculate_effective_price_promotion_disabled(
    regular,
    promo,
    expected,
):
    result = calculate_effective_price(
        Decimal(regular) if regular is not None else None,
        Decimal(promo) if promo is not None else None,
        allow_promotional=False,
    )

    if expected is None:
        assert result is None

    else:
        assert result == EffectivePrice(
            amount=Decimal(expected),
            source=PriceSource.REGULAR,
        )


@pytest.mark.parametrize(
    "invalid_price",
    [
        Decimal("-1"),
        Decimal("-0.01"),
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
        Decimal("sNaN"),
    ],
)
@pytest.mark.parametrize(
    "price_field",
    [
        "regular",
        "promotional",
    ],
)
def test_calculate_effective_price_invalid_price(
    invalid_price,
    price_field,
):
    regular = Decimal("3.69")
    promo = Decimal("3.29")

    if price_field == "regular":
        regular = invalid_price
    else:
        promo = invalid_price

    with pytest.raises(
        ValueError,
        match="Price must be finite and non-negative",
    ):
        calculate_effective_price(
            regular,
            promo,
        )