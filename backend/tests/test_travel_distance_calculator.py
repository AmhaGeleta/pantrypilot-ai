from dataclasses import FrozenInstanceError
from decimal import Decimal
from math import pi

import pytest

from backend.domain.travel_distance_calculator import (
    GeoPoint,
    EARTH_RADIUS_MILES,
    calculate_distance_miles,
)


def test_create_geo_point():

    point = GeoPoint(35.10, -106.55)

    assert point.latitude == 35.10
    assert point.longitude == -106.55


@pytest.mark.parametrize(
    "latitude,longitude",
    [
        (0, 0),
        (90, 0),
        (-90, 0),
        (0, 180),
        (0, -180),
        (90, 180),
        (-90, -180),
        (35.10, -106.55),
    ],
)
def test_valid_coordinates(latitude, longitude):

    point = GeoPoint(latitude, longitude)

    assert point.latitude == latitude
    assert point.longitude == longitude


@pytest.mark.parametrize(
    "latitude",
    [
        91,
        -91,
        100,
        -100,
        float("inf"),
        float("-inf"),
        float("nan"),
    ],
)
def test_invalid_latitude(latitude):

    with pytest.raises(
        ValueError,
        match="Latitude must be between -90 and 90",
    ):
        GeoPoint(latitude, 0)


@pytest.mark.parametrize(
    "longitude",
    [
        181,
        -181,
        200,
        -200,
        float("inf"),
        float("-inf"),
        float("nan"),
    ],
)
def test_invalid_longitude(longitude):

    with pytest.raises(
        ValueError,
        match="Longitude must be between -180 and 180",
    ):
        GeoPoint(0, longitude)


def test_geo_point_is_immutable():

    point = GeoPoint(35.10, -106.55)

    with pytest.raises(FrozenInstanceError):
        point.latitude = 40.0


def test_distance_returns_decimal():

    distance = calculate_distance_miles(
        GeoPoint(0, 0),
        GeoPoint(0, 1),
    )

    assert isinstance(distance, Decimal)


@pytest.mark.parametrize(
    "point",
    [
        GeoPoint(0, 0),
        GeoPoint(35.10, -106.55),
        GeoPoint(90, 0),
        GeoPoint(-90, 180),
    ],
)
def test_same_location_returns_zero(point):

    distance = calculate_distance_miles(
        point,
        point,
    )

    assert distance == Decimal("0")


def test_one_degree_longitude_at_equator():

    distance = calculate_distance_miles(
        GeoPoint(0, 0),
        GeoPoint(0, 1),
    )

    assert float(distance) == pytest.approx(
        69.09,
        abs=0.01,
    )


def test_one_degree_latitude():

    distance = calculate_distance_miles(
        GeoPoint(0, 0),
        GeoPoint(1, 0),
    )

    assert float(distance) == pytest.approx(
        69.09,
        abs=0.01,
    )


def test_quarter_earth_circumference():

    distance = calculate_distance_miles(
        GeoPoint(0, 0),
        GeoPoint(0, 90),
    )

    expected = EARTH_RADIUS_MILES * pi / 2

    assert float(distance) == pytest.approx(
        expected,
        abs=0.001,
    )


def test_half_earth_circumference():

    distance = calculate_distance_miles(
        GeoPoint(0, 0),
        GeoPoint(0, 180),
    )

    expected = EARTH_RADIUS_MILES * pi

    assert float(distance) == pytest.approx(
        expected,
        abs=0.001,
    )


def test_north_pole_to_south_pole():

    distance = calculate_distance_miles(
        GeoPoint(90, 0),
        GeoPoint(-90, 0),
    )

    expected = EARTH_RADIUS_MILES * pi

    assert float(distance) == pytest.approx(
        expected,
        abs=0.001,
    )


def test_crossing_international_date_line():

    distance = calculate_distance_miles(
        GeoPoint(0, 179),
        GeoPoint(0, -179),
    )

    assert float(distance) == pytest.approx(
        138.19,
        abs=0.02,
    )


def test_same_north_pole_different_longitudes():

    distance = calculate_distance_miles(
        GeoPoint(90, 0),
        GeoPoint(90, 180),
    )

    assert float(distance) == pytest.approx(
        0,
        abs=1e-8,
    )


def test_same_south_pole_different_longitudes():

    distance = calculate_distance_miles(
        GeoPoint(-90, 0),
        GeoPoint(-90, 180),
    )

    assert float(distance) == pytest.approx(
        0,
        abs=1e-8,
    )


def test_distance_is_symmetric():

    origin = GeoPoint(35.10, -106.55)
    destination = GeoPoint(35.15, -106.50)

    forward = calculate_distance_miles(
        origin,
        destination,
    )

    backward = calculate_distance_miles(
        destination,
        origin,
    )

    assert float(forward) == pytest.approx(
        float(backward),
        abs=1e-10,
    )


def test_distance_between_nearby_locations():

    origin = GeoPoint(35.10, -106.55)
    destination = GeoPoint(35.15, -106.50)

    distance = calculate_distance_miles(
        origin,
        destination,
    )

    assert float(distance) == pytest.approx(
        4.46,
        abs=0.02,
    )


def test_longitude_distance_decreases_near_poles():

    equator_distance = calculate_distance_miles(
        GeoPoint(0, 0),
        GeoPoint(0, 1),
    )

    high_latitude_distance = calculate_distance_miles(
        GeoPoint(60, 0),
        GeoPoint(60, 1),
    )

    assert high_latitude_distance < equator_distance

    assert float(high_latitude_distance) == pytest.approx(
        34.55,
        abs=0.02,
    )


def test_negative_coordinates():

    distance = calculate_distance_miles(
        GeoPoint(-35, -106),
        GeoPoint(-36, -106),
    )

    assert float(distance) == pytest.approx(
        69.09,
        abs=0.01,
    )


def test_distance_is_non_negative():

    distance = calculate_distance_miles(
        GeoPoint(35.10, -106.55),
        GeoPoint(35.15, -106.50),
    )

    assert distance >= Decimal("0")


def test_distance_is_finite():

    distance = calculate_distance_miles(
        GeoPoint(35.10, -106.55),
        GeoPoint(35.15, -106.50),
    )

    assert distance.is_finite()


def test_triangle_inequality():

    point_a = GeoPoint(35.10, -106.55)
    point_b = GeoPoint(35.15, -106.50)
    point_c = GeoPoint(35.20, -106.60)

    direct_distance = calculate_distance_miles(
        point_a,
        point_c,
    )

    intermediate_distance = (
        calculate_distance_miles(point_a, point_b)
        + calculate_distance_miles(point_b, point_c)
    )

    assert direct_distance <= intermediate_distance