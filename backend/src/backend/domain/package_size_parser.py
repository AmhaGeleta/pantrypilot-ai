from dataclasses import dataclass
from decimal import Decimal
import re

from backend.domain.unit_converter import normalize_unit


@dataclass(frozen=True, slots=True)
class PackageSize:
    quantity: Decimal
    unit: str


class PackageSizeParseError(ValueError):
    pass

QUANTITY_PATTERN = (
    r"(?:"
    r"[0-9]+\s+[0-9]+/[0-9]+"
    r"|[0-9]+/[0-9]+"
    r"|[0-9]+(?:\.[0-9]+)?"
    r")"
)

PACKAGE_SIZE_PATTERN = re.compile(
    rf"(?P<quantity>{QUANTITY_PATTERN})"
    r"\s*"
    r"(?P<unit>[a-zA-Z][a-zA-Z_\s]*)"
)

MULTIPACK_PATTERN = re.compile(
    rf"(?P<count>[0-9]+)"
    r"\s*[x×]\s*"
    rf"(?P<quantity>{QUANTITY_PATTERN})"
    r"\s*"
    r"(?P<unit>[a-zA-Z][a-zA-Z_\s]*)"
)

def _parse_quantity(value: str) -> Decimal:
    parts = value.split()

    if len(parts) == 2:
        whole = Decimal(parts[0])
        fraction = _parse_quantity(parts[1])

        return whole + fraction

    if "/" in value:
        numerator, denominator = value.split("/")

        denominator_value = Decimal(denominator)

        if denominator_value == 0:
            raise PackageSizeParseError(
                "Fraction denominator cannot be zero"
            )

        return Decimal(numerator) / denominator_value

    return Decimal(value)


def parse_package_size(value: str) -> PackageSize:

    value = value.strip().lower()

    if not value:
        raise PackageSizeParseError(
            "Package size cannot be blank"
        )

    multipack_match = MULTIPACK_PATTERN.fullmatch(value)

    if multipack_match is not None:

        count = Decimal(
            multipack_match.group("count")
        )

        if count <= 0:
            raise PackageSizeParseError(
                "Package count must be greater than zero"
            )

        quantity = count * _parse_quantity(
            multipack_match.group("quantity")
        )

        raw_unit = multipack_match.group("unit")

    else:

        match = PACKAGE_SIZE_PATTERN.fullmatch(value)

        if match is None:
            raise PackageSizeParseError(
                f"Invalid package size: {value}"
            )

        quantity = _parse_quantity(
            match.group("quantity")
        )

        raw_unit = match.group("unit")

    if quantity <= 0:
        raise PackageSizeParseError(
            "Package quantity must be greater than zero"
        )

    try:
        unit = normalize_unit(raw_unit)

    except ValueError as exc:
        raise PackageSizeParseError(str(exc)) from exc

    return PackageSize(
        quantity=quantity,
        unit=unit,
    )
