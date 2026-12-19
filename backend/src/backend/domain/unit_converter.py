from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum


class UnitDimension(StrEnum):
    MASS = "mass"
    VOLUME = "volume"
    COUNT = "count"


@dataclass(frozen=True, slots=True)
class UnitDefinition:
    canonical_unit: str
    dimension: UnitDimension
    base_unit: str
    conversion_factor: Decimal

UNIT_REGISTRY: dict[str, UnitDefinition] = {
    # Mass
    "milligram": UnitDefinition(
        "milligram",
        UnitDimension.MASS,
        "gram",
        Decimal("0.001"),
    ),
    "gram": UnitDefinition(
        "gram",
        UnitDimension.MASS,
        "gram",
        Decimal("1"),
    ),
    "kilogram": UnitDefinition(
        "kilogram",
        UnitDimension.MASS,
        "gram",
        Decimal("1000"),
    ),
    "ounce": UnitDefinition(
        "ounce",
        UnitDimension.MASS,
        "gram",
        Decimal("28.349523125"),
    ),
    "pound": UnitDefinition(
        "pound",
        UnitDimension.MASS,
        "gram",
        Decimal("453.59237"),
    ),

    # Volume
    "milliliter": UnitDefinition(
        "milliliter",
        UnitDimension.VOLUME,
        "milliliter",
        Decimal("1"),
    ),
    "liter": UnitDefinition(
        "liter",
        UnitDimension.VOLUME,
        "milliliter",
        Decimal("1000"),
    ),
    "teaspoon": UnitDefinition(
        "teaspoon",
        UnitDimension.VOLUME,
        "milliliter",
        Decimal("4.92892159375"),
    ),
    "tablespoon": UnitDefinition(
        "tablespoon",
        UnitDimension.VOLUME,
        "milliliter",
        Decimal("14.78676478125"),
    ),
    "cup": UnitDefinition(
        "cup",
        UnitDimension.VOLUME,
        "milliliter",
        Decimal("236.5882365"),
    ),
    "fluid_ounce": UnitDefinition(
        "fluid_ounce",
        UnitDimension.VOLUME,
        "milliliter",
        Decimal("29.5735295625"),
    ),
    "gallon": UnitDefinition(
        "gallon",
        UnitDimension.VOLUME,
        "milliliter",
        Decimal("3785.411784"),
    ),
    "quart": UnitDefinition(
        "quart",
        UnitDimension.VOLUME,
        "milliliter",
        Decimal("946.352946"),
    ),
    "pint": UnitDefinition(
        "pint",
        UnitDimension.VOLUME,
        "milliliter",
        Decimal("473.176473"),
    ),

    # Count
    "piece": UnitDefinition(
        "piece",
        UnitDimension.COUNT,
        "piece",
        Decimal("1"),
    ),
    "dozen": UnitDefinition(
        "dozen",
        UnitDimension.COUNT,
        "piece",
        Decimal("12"),
    ),
}


UNIT_ALIASES: dict[str, str] = {
    # Mass
    "mg": "milligram",
    "milligrams": "milligram",

    "g": "gram",
    "grams": "gram",

    "kg": "kilogram",
    "kilograms": "kilogram",

    "oz": "ounce",
    "ounces": "ounce",

    "lb": "pound",
    "lbs": "pound",
    "pounds": "pound",

    # Volume
    "ml": "milliliter",
    "milliliters": "milliliter",
    "millilitre": "milliliter",
    "millilitres": "milliliter",

    "l": "liter",
    "liters": "liter",
    "litre": "liter",
    "litres": "liter",

    "tsp": "teaspoon",
    "teaspoons": "teaspoon",

    "tbsp": "tablespoon",
    "tablespoons": "tablespoon",

    "cups": "cup",

    "fl oz": "fluid_ounce",
    "fl_oz": "fluid_ounce",
    "fluid ounce": "fluid_ounce",
    "fluid ounces": "fluid_ounce",
    "fluid_ounces": "fluid_ounce",
    "floz": "fluid_ounce",
    # Gallon
    "gal": "gallon",
    "gallon": "gallon",
    "gallons": "gallon",

    # Quart
    "qt": "quart",
    "qts": "quart",
    "quart": "quart",
    "quarts": "quart",

    # Pint
    "pt": "pint",
    "pts": "pint",
    "pint": "pint",
    "pints": "pint",

    # Retail packaging count
    "ct": "piece",
    "count": "piece",
    "counts": "piece",
    "pk": "piece",
    "pack": "piece",

    # Count
    "pc": "piece",
    "pcs": "piece",
    "pieces": "piece",
    "each": "piece",
    "count": "piece",

    "doz": "dozen",
    "dozens": "dozen",
}


def normalize_unit(unit: str) -> str:
    normalized_unit = " ".join(unit.strip().lower().split())

    if not normalized_unit:
        raise ValueError("Unit cannot be blank")

    canonical_unit = UNIT_ALIASES.get(
        normalized_unit,
        normalized_unit,
    )

    if canonical_unit not in UNIT_REGISTRY:
        raise ValueError(f"Unsupported unit: {unit}")

    return canonical_unit

def get_unit_definition(unit: str) -> UnitDefinition:
    canonical_unit = normalize_unit(unit)

    return UNIT_REGISTRY[canonical_unit]


def convert_to_base_unit(
    quantity: Decimal,
    unit: str,
) -> tuple[Decimal, str]:

    if not quantity.is_finite() or quantity <= 0:
        raise ValueError("Quantity must be finite and greater than zero")

    definition = get_unit_definition(unit)

    converted_quantity = (
        quantity * definition.conversion_factor
    )

    return converted_quantity, definition.base_unit


def convert_unit(
    quantity: Decimal,
    from_unit: str,
    to_unit: str,
) -> Decimal:

    if not quantity.is_finite() or quantity <= 0:
        raise ValueError("Quantity must be finite and greater than zero")

    source_definition = get_unit_definition(from_unit)
    target_definition = get_unit_definition(to_unit)

    if source_definition.dimension != target_definition.dimension:
        raise ValueError(
            f"Cannot convert between incompatible units: "
            f"{from_unit} and {to_unit}"
        )

    base_quantity = (
        quantity * source_definition.conversion_factor
    )

    return (
        base_quantity / target_definition.conversion_factor
    )