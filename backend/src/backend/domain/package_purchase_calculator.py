from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING

from backend.domain.unit_price_calculator import (
    UnitPrice,
    calculate_unit_price,
)


@dataclass(frozen=True, slots=True)
class PackagePurchase:
    required_quantity: Decimal
    package_count: int
    purchased_quantity: Decimal
    surplus_quantity: Decimal
    total_cost: Decimal
    unit_price: UnitPrice


def calculate_package_purchase(
    required_quantity: Decimal,
    required_unit: str,
    package_size: str | None,
    regular_price: Decimal | None,
    promotional_price: Decimal | None,
    *,
    allow_promotional: bool = True,
) -> PackagePurchase | None:

    if (
        not required_quantity.is_finite()
        or required_quantity <= 0
    ):
        raise ValueError(
            "Required quantity must be finite and greater than zero"
        )

    unit_price = calculate_unit_price(
        package_size=package_size,
        regular_price=regular_price,
        promotional_price=promotional_price,
        target_unit=required_unit,
        allow_promotional=allow_promotional,
    )

    if unit_price is None:
        return None

    package_quantity = unit_price.normalized_quantity

    package_count = int(
        (required_quantity / package_quantity)
        .to_integral_value(rounding=ROUND_CEILING)
    )

    purchased_quantity = (
        package_count * package_quantity
    )

    surplus_quantity = (
        purchased_quantity - required_quantity
    )

    total_cost = (
        package_count * unit_price.effective_price.amount
    )

    return PackagePurchase(
        required_quantity=required_quantity,
        package_count=package_count,
        purchased_quantity=purchased_quantity,
        surplus_quantity=surplus_quantity,
        total_cost=total_cost,
        unit_price=unit_price,
    )