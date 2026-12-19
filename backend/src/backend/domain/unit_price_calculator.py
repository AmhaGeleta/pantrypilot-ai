from dataclasses import dataclass
from decimal import Decimal

from backend.domain.effective_price_calculator import (
    EffectivePrice,
    calculate_effective_price,
)
from backend.domain.package_size_parser import (
    parse_package_size,
)
from backend.domain.unit_converter import (
    convert_unit,
    normalize_unit,
)


@dataclass(frozen=True, slots=True)
class UnitPrice:
    amount: Decimal
    unit: str
    normalized_quantity: Decimal
    effective_price: EffectivePrice


def calculate_unit_price(
    package_size: str | None,
    regular_price: Decimal | None,
    promotional_price: Decimal | None,
    *,
    target_unit: str,
    allow_promotional: bool = True,
) -> UnitPrice | None:

    canonical_unit = normalize_unit(target_unit)

    effective_price = calculate_effective_price(
        regular_price=regular_price,
        promotional_price=promotional_price,
        allow_promotional=allow_promotional,
    )

    if effective_price is None:
        return None

    if package_size is None:
        return None

    parsed_size = parse_package_size(package_size)

    normalized_quantity = convert_unit(
        parsed_size.quantity,
        parsed_size.unit,
        canonical_unit,
    )

    unit_price = (
        effective_price.amount / normalized_quantity
    )

    return UnitPrice(
        amount=unit_price,
        unit=canonical_unit,
        normalized_quantity=normalized_quantity,
        effective_price=effective_price,
    )


def calculate_unit_price(
    package_size: str | None,
    regular_price: Decimal | None,
    promotional_price: Decimal | None,
    *,
    target_unit: str,
    allow_promotional: bool = True,
) -> UnitPrice | None:

    canonical_unit = normalize_unit(target_unit)

    effective_price = calculate_effective_price(
        regular_price=regular_price,
        promotional_price=promotional_price,
        allow_promotional=allow_promotional,
    )

    if effective_price is None:
        return None

    if package_size is None:
        return None

    parsed_size = parse_package_size(package_size)

    normalized_quantity = convert_unit(
        parsed_size.quantity,
        parsed_size.unit,
        canonical_unit,
    )

    unit_price = (
        effective_price.amount / normalized_quantity
    )

    return UnitPrice(
        amount=unit_price,
        unit=canonical_unit,
        normalized_quantity=normalized_quantity,
        effective_price=effective_price,
    )