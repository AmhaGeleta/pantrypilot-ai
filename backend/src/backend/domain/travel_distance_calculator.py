from dataclasses import dataclass

from decimal import Decimal

from math import (
    atan2,
    cos,
    isfinite,
    radians,
    sin,
    sqrt,
)


EARTH_RADIUS_MILES = 3958.7613


@dataclass(frozen=True, slots=True)
class GeoPoint:
    latitude: float
    longitude: float

    def __post_init__(self):

        if (
            not isfinite(self.latitude)
            or not -90 <= self.latitude <= 90
        ):
            raise ValueError(
                "Latitude must be between -90 and 90"
            )

        if (
            not isfinite(self.longitude)
            or not -180 <= self.longitude <= 180
        ):
            raise ValueError(
                "Longitude must be between -180 and 180"
            )


def calculate_distance_miles(
    origin: GeoPoint,
    destination: GeoPoint,
) -> Decimal:

        origin_latitude = radians(origin.latitude)

        destination_latitude = radians(destination.latitude)

        latitude_difference = radians(
            destination.latitude - origin.latitude
        )

        longitude_difference = radians(
            destination.longitude - origin.longitude
        )

        a = (
        sin(latitude_difference / 2) ** 2
        + cos(origin_latitude)
        * cos(destination_latitude)
        * sin(longitude_difference / 2) ** 2
    )
        a = min(1.0, max(0.0, a))

        central_angle = 2 * atan2(
        sqrt(a),
        sqrt(1 - a),
        )
        distance = EARTH_RADIUS_MILES * central_angle

        return Decimal(str(distance))