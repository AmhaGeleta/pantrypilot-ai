from dataclasses import FrozenInstanceError
from decimal import Decimal
from itertools import permutations

import pytest

from backend.domain.shopping_route_optimizer import (
    ShoppingRoute,
    calculate_route_distance,
    optimize_shopping_route,
)

from backend.domain.travel_distance_calculator import (
    GeoPoint,
    calculate_distance_miles,
)

from backend.integrations.retailers.models import (
    RetailerLocation,
)


ORIGIN = GeoPoint(0, 0)


def make_location(
    location_id,
    latitude,
    longitude,
    retailer="kroger",
):

    return RetailerLocation(
        retailer=retailer,
        location_id=location_id,
        name=f"Store {location_id}",
        postal_code="87111",
        latitude=latitude,
        longitude=longitude,
    )


STORE_A = make_location("100", 1, 0)
STORE_B = make_location("200", 1, 1)
STORE_C = make_location("300", 0, 1)

LOCATIONS = (STORE_A, STORE_B, STORE_C)


def test_create_shopping_route():

    route = ShoppingRoute(
        origin=ORIGIN,
        locations=LOCATIONS,
        total_distance_miles=Decimal("276.36"),
    )

    assert route.origin == ORIGIN
    assert route.locations == LOCATIONS
    assert route.total_distance_miles == (
        Decimal("276.36")
    )


def test_shopping_route_is_immutable():

    route = ShoppingRoute(
        origin=ORIGIN,
        locations=LOCATIONS,
        total_distance_miles=Decimal("276.36"),
    )

    with pytest.raises(FrozenInstanceError):
        route.total_distance_miles = Decimal("100")


def test_empty_route_distance():

    distance = calculate_route_distance(
        ORIGIN,
        (),
    )

    assert distance == Decimal("0")


def test_single_store_round_trip():

    distance = calculate_route_distance(
        ORIGIN,
        (STORE_A,),
    )

    assert float(distance) == pytest.approx(
        138.19,
        abs=0.02,
    )


def test_single_store_at_origin():

    store = make_location(
        "100",
        0,
        0,
    )

    distance = calculate_route_distance(
        ORIGIN,
        (store,),
    )

    assert distance == Decimal("0")


def test_two_store_round_trip():

    store_a = make_location("100", 0, 1)
    store_b = make_location("200", 0, 2)

    distance = calculate_route_distance(
        ORIGIN,
        (store_a, store_b),
    )

    assert float(distance) == pytest.approx(
        276.37,
        abs=0.02,
    )


def test_three_store_round_trip():

    distance = calculate_route_distance(
        ORIGIN,
        (STORE_A, STORE_B, STORE_C),
    )

    assert float(distance) == pytest.approx(
        276.36,
        abs=0.02,
    )


def test_inefficient_route_distance():

    distance = calculate_route_distance(
        ORIGIN,
        (STORE_A, STORE_C, STORE_B),
    )

    assert float(distance) == pytest.approx(
        333.61,
        abs=0.02,
    )


def test_route_distance_includes_return_journey():

    store_point = GeoPoint(
        STORE_A.latitude,
        STORE_A.longitude,
    )

    one_way_distance = calculate_distance_miles(
        ORIGIN,
        store_point,
    )

    route_distance = calculate_route_distance(
        ORIGIN,
        (STORE_A,),
    )

    assert route_distance == one_way_distance * 2


def test_calculate_route_distance_returns_decimal():

    distance = calculate_route_distance(
        ORIGIN,
        LOCATIONS,
    )

    assert isinstance(distance, Decimal)


def test_route_distance_depends_on_visiting_order():

    efficient_distance = calculate_route_distance(
        ORIGIN,
        (STORE_A, STORE_B, STORE_C),
    )

    inefficient_distance = calculate_route_distance(
        ORIGIN,
        (STORE_A, STORE_C, STORE_B),
    )

    assert efficient_distance < inefficient_distance


def test_reverse_route_has_equal_distance():

    forward_distance = calculate_route_distance(
        ORIGIN,
        LOCATIONS,
    )

    reverse_distance = calculate_route_distance(
        ORIGIN,
        tuple(reversed(LOCATIONS)),
    )

    assert float(forward_distance) == pytest.approx(
        float(reverse_distance),
        abs=1e-8,
    )


def test_optimize_empty_route():

    route = optimize_shopping_route(
        ORIGIN,
        (),
    )

    assert isinstance(route, ShoppingRoute)
    assert route.origin == ORIGIN
    assert route.locations == ()
    assert route.total_distance_miles == Decimal("0")


def test_optimize_single_store():

    route = optimize_shopping_route(
        ORIGIN,
        (STORE_A,),
    )

    assert route.locations == (STORE_A,)

    assert float(
        route.total_distance_miles
    ) == pytest.approx(
        138.19,
        abs=0.02,
    )


def test_optimize_two_stores():

    route = optimize_shopping_route(
        ORIGIN,
        (STORE_A, STORE_B),
    )

    assert len(route.locations) == 2

    assert {
        location.location_id
        for location in route.locations
    } == {"100", "200"}

    expected_distance = calculate_route_distance(
        ORIGIN,
        (STORE_A, STORE_B),
    )

    assert float(
        route.total_distance_miles
    ) == pytest.approx(
        float(expected_distance),
        abs=1e-8,
    )


def test_optimize_three_stores():

    route = optimize_shopping_route(
        ORIGIN,
        (STORE_A, STORE_C, STORE_B),
    )

    selected_ids = tuple(
        location.location_id
        for location in route.locations
    )

    assert selected_ids in (
        ("100", "200", "300"),
        ("300", "200", "100"),
    )

    assert float(
        route.total_distance_miles
    ) == pytest.approx(
        276.36,
        abs=0.02,
    )


def test_optimization_reduces_distance():

    original_locations = (
        STORE_A,
        STORE_C,
        STORE_B,
    )

    original_distance = calculate_route_distance(
        ORIGIN,
        original_locations,
    )

    optimized_route = optimize_shopping_route(
        ORIGIN,
        original_locations,
    )

    assert (
        optimized_route.total_distance_miles
        < original_distance
    )


def test_optimizer_selects_global_minimum():

    possible_distances = [
        calculate_route_distance(
            ORIGIN,
            route,
        )
        for route in permutations(LOCATIONS)
    ]

    optimized_route = optimize_shopping_route(
        ORIGIN,
        LOCATIONS,
    )

    assert (
        optimized_route.total_distance_miles
        == min(possible_distances)
    )


def test_optimized_distance_matches_selected_route():

    optimized_route = optimize_shopping_route(
        ORIGIN,
        LOCATIONS,
    )

    recalculated_distance = calculate_route_distance(
        ORIGIN,
        optimized_route.locations,
    )

    assert (
        optimized_route.total_distance_miles
        == recalculated_distance
    )


def test_optimizer_preserves_origin():

    origin = GeoPoint(
        35.10,
        -106.55,
    )

    optimized_route = optimize_shopping_route(
        origin,
        LOCATIONS,
    )

    assert optimized_route.origin == origin


def test_optimizer_preserves_all_stores():

    optimized_route = optimize_shopping_route(
        ORIGIN,
        LOCATIONS,
    )

    original_ids = {
        location.location_id
        for location in LOCATIONS
    }

    optimized_ids = {
        location.location_id
        for location in optimized_route.locations
    }

    assert original_ids == optimized_ids
    assert len(optimized_route.locations) == 3


def test_optimizer_is_deterministic():

    first_result = optimize_shopping_route(
        ORIGIN,
        LOCATIONS,
    )

    second_result = optimize_shopping_route(
        ORIGIN,
        tuple(reversed(LOCATIONS)),
    )

    assert first_result == second_result


def test_equal_distance_tie_breaker():

    store_a = make_location("100", 1, 1)
    store_b = make_location("200", 1, 1)
    store_c = make_location("300", 1, 1)

    optimized_route = optimize_shopping_route(
        ORIGIN,
        (store_c, store_b, store_a),
    )

    assert optimized_route.locations == (
        store_a,
        store_b,
        store_c,
    )


def test_duplicate_store_rejected():

    with pytest.raises(
        ValueError,
        match="Duplicate store location",
    ):
        optimize_shopping_route(
            ORIGIN,
            (STORE_A, STORE_A),
        )


def test_duplicate_retailer_normalization():

    store_a = make_location(
        "100",
        1,
        0,
        retailer="kroger",
    )

    duplicate = make_location(
        "100",
        1,
        0,
        retailer=" KROGER ",
    )

    with pytest.raises(
        ValueError,
        match="Duplicate store location",
    ):
        optimize_shopping_route(
            ORIGIN,
            (store_a, duplicate),
        )


def test_same_location_id_different_retailers():

    store_a = make_location(
        "100",
        1,
        0,
        retailer="kroger",
    )

    store_b = make_location(
        "100",
        0,
        1,
        retailer="walmart",
    )

    route = optimize_shopping_route(
        ORIGIN,
        (store_a, store_b),
    )

    assert len(route.locations) == 2

    assert {
        location.retailer
        for location in route.locations
    } == {"kroger", "walmart"}


def test_same_retailer_different_store_ids():

    route = optimize_shopping_route(
        ORIGIN,
        LOCATIONS,
    )

    assert len(route.locations) == 3


def test_more_than_three_stores_rejected():

    fourth_store = make_location(
        "400",
        2,
        2,
    )

    with pytest.raises(
        ValueError,
        match="Cannot optimize more than 3 store visits",
    ):
        optimize_shopping_route(
            ORIGIN,
            (
                STORE_A,
                STORE_B,
                STORE_C,
                fourth_store,
            ),
        )


@pytest.mark.parametrize(
    "calculator",
    [
        calculate_route_distance,
        optimize_shopping_route,
    ],
)
@pytest.mark.parametrize(
    "latitude,longitude",
    [
        (None, 1),
        (1, None),
        (None, None),
    ],
    ids=[
        "missing-latitude",
        "missing-longitude",
        "missing-both",
    ],
)
def test_missing_coordinates(
    calculator,
    latitude,
    longitude,
):

    store = make_location(
        "999",
        latitude,
        longitude,
    )

    with pytest.raises(
        ValueError,
        match="Missing coordinates for store: 999",
    ):
        calculator(
            ORIGIN,
            (store,),
        )


@pytest.mark.parametrize(
    "calculator",
    [
        calculate_route_distance,
        optimize_shopping_route,
    ],
)
@pytest.mark.parametrize(
    "latitude,longitude",
    [
        (100, 0),
        (-100, 0),
        (0, 200),
        (0, -200),
        (float("nan"), 0),
        (0, float("inf")),
    ],
)
def test_invalid_store_coordinates(
    calculator,
    latitude,
    longitude,
):

    store = make_location(
        "999",
        latitude,
        longitude,
    )

    with pytest.raises(ValueError):
        calculator(
            ORIGIN,
            (store,),
        )


def test_optimized_route_distance_is_non_negative():

    route = optimize_shopping_route(
        ORIGIN,
        LOCATIONS,
    )

    assert route.total_distance_miles >= Decimal("0")


def test_optimized_route_distance_is_finite():

    route = optimize_shopping_route(
        ORIGIN,
        LOCATIONS,
    )

    assert route.total_distance_miles.is_finite()


def test_optimized_route_locations_are_immutable():

    route = optimize_shopping_route(
        ORIGIN,
        LOCATIONS,
    )

    assert isinstance(route.locations, tuple)