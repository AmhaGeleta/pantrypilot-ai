from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum


class PriceSource(StrEnum):
    REGULAR = "regular"
    PROMOTIONAL = "promotional"


@dataclass(frozen=True, slots=True)
class EffectivePrice:
    amount: Decimal
    source: PriceSource


def _validate_price(price: Decimal | None) -> None:

    if price is None:
        return

    if not price.is_finite() or price < 0:
        raise ValueError(
            "Price must be finite and non-negative"
        )

def calculate_effective_price(
    regular_price: Decimal | None,
    promotional_price: Decimal | None,
    *,
    allow_promotional: bool = True,
) -> EffectivePrice | None:

    _validate_price(regular_price)
    _validate_price(promotional_price)

    if allow_promotional and promotional_price is not None:

        if (
            regular_price is None
            or promotional_price < regular_price
        ):
            return EffectivePrice(
                amount=promotional_price,
                source=PriceSource.PROMOTIONAL,
            )

    if regular_price is not None:
        return EffectivePrice(
            amount=regular_price,
            source=PriceSource.REGULAR,
        )

    return None