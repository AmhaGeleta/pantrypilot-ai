from dataclasses import dataclass
from decimal import Decimal

from itertools import permutations

from backend.domain.travel_distance_calculator import (
    GeoPoint,
    calculate_distance_miles,
)

from backend.integrations.retailers.models import (
    RetailerLocation,
)


@dataclass(frozen=True, slots=True)
class ShoppingRoute:
    origin: GeoPoint
    locations: tuple[RetailerLocation, ...]
    total_distance_miles: Decimal


def calculate_route_distance(
    origin: GeoPoint,
    locations: tuple[RetailerLocation, ...],
) -> Decimal:

    total_distance = Decimal("0")

    current_point = origin

    for location in locations:

        if (
            location.latitude is None
            or location.longitude is None
        ):
            raise ValueError(
                f"Missing coordinates for store: {location.location_id}"
            )

        next_point = GeoPoint(
            latitude=location.latitude,
            longitude=location.longitude,
        )

        total_distance += calculate_distance_miles(
            current_point,
            next_point,
        )

        current_point = next_point

    total_distance += calculate_distance_miles(
        current_point,
        origin,
    )

    return total_distance


def optimize_shopping_route(
    origin: GeoPoint,
    locations: tuple[RetailerLocation, ...],
) -> ShoppingRoute:

    if len(locations) > 3:
        raise ValueError(
            "Cannot optimize more than 3 store visits"
        )

    location_keys = {
        (
            location.retailer.strip().lower(),
            location.location_id,
        )
        for location in locations
    }

    if len(location_keys) != len(locations):
        raise ValueError("Duplicate store location")

    ordered_locations = sorted(
        locations,
        key=lambda location: (
            location.retailer.strip().lower(),
            location.location_id,
        ),
    )

    candidates: list[ShoppingRoute] = []

    for route in permutations(ordered_locations):

        distance = calculate_route_distance(
            origin=origin,
            locations=route,
        )

        candidates.append(
            ShoppingRoute(
                origin=origin,
                locations=route,
                total_distance_miles=distance,
            )
        )

    return min(
        candidates,
        key=lambda candidate: candidate.total_distance_miles,
    )