from datetime import datetime, UTC
from decimal import Decimal

import pytest

from pydantic import ValidationError

from backend.agents.checkpoint_serializer import (
    PantryPilotCheckpointSerializer,
)

from backend.domain.basket_cost_calculator import (
    BasketRequirement,
)

from backend.domain.ingredient_product_search import (
    IngredientSearchQuery,
)

from backend.domain.ingredient_constraint import (
    IngredientConstraint,
    IngredientConstraintSet,
)


@pytest.fixture
def serializer():

    return PantryPilotCheckpointSerializer()


def round_trip(serializer, value):

    serialized = serializer.dumps_typed(value)

    return serializer.loads_typed(serialized)


@pytest.mark.parametrize(
    "value",
    [
        None,
        True,
        False,
        100,
        3.14,
        "",
        "Chickpeas",
        Decimal("3.99"),
        b"test-data",
        datetime(2027, 1, 1, tzinfo=UTC),
    ],
)
def test_scalar_round_trip(
    serializer,
    value,
):

    restored = round_trip(
        serializer,
        value,
    )

    assert restored == value

    assert type(restored) is type(value)


@pytest.mark.parametrize(
    "value",
    [
        (),
        ("Milk", "Rice"),
        (1, 2, 3),
        ("Milk", 2, Decimal("3.99")),
        (("Milk",), ("Rice", "Eggs")),
    ],
)
def test_tuple_round_trip(
    serializer,
    value,
):

    restored = round_trip(
        serializer,
        value,
    )

    assert isinstance(restored, tuple)

    assert restored == value


@pytest.mark.parametrize(
    "value",
    [
        [],
        ["Milk", "Rice"],
        [1, 2, 3],
        ["Milk", 2, Decimal("3.99")],
    ],
)
def test_list_round_trip(
    serializer,
    value,
):

    restored = round_trip(
        serializer,
        value,
    )

    assert isinstance(restored, list)

    assert restored == value


@pytest.mark.parametrize(
    "value",
    [
        {},
        {"ingredient": "Milk"},
        {"candidate_id": 1},
        {"candidate_id": None},
        {"price": Decimal("3.99")},
        {
            "ingredient": "Rice",
            "attempted_queries": (
                "Rice",
                "White Rice",
            ),
        },
    ],
)
def test_dictionary_round_trip(
    serializer,
    value,
):

    restored = round_trip(
        serializer,
        value,
    )

    assert isinstance(restored, dict)

    assert restored == value


def test_preserves_nested_collection_types(
    serializer,
):

    original = {
        "ingredients": (
            "Rice",
            "Milk",
        ),
        "prices": [
            Decimal("2.99"),
            Decimal("3.49"),
        ],
        "metadata": {
            "confirmed": True,
            "attempts": 2,
        },
    }

    restored = round_trip(
        serializer,
        original,
    )

    assert restored == original

    assert isinstance(restored["ingredients"], tuple)

    assert isinstance(restored["prices"], list)

    assert isinstance(
        restored["prices"][0],
        Decimal,
    )

    assert isinstance(restored["metadata"], dict)


def test_basket_requirement_round_trip(
    serializer,
):

    requirement = BasketRequirement(
        ingredient_id=1,
        quantity=Decimal("500"),
        unit="gram",
    )

    restored = round_trip(
        serializer,
        requirement,
    )

    assert isinstance(
        restored,
        BasketRequirement,
    )

    assert restored == requirement

    assert isinstance(
        restored.quantity,
        Decimal,
    )


def test_ingredient_search_query_round_trip(
    serializer,
):

    query = IngredientSearchQuery(
        ingredient_id=1,
        ingredient_name="Chickpeas",
        search_term="Garbanzo Beans",
    )

    restored = round_trip(
        serializer,
        query,
    )

    assert isinstance(
        restored,
        IngredientSearchQuery,
    )

    assert restored == query

    assert restored.ingredient_name == "Chickpeas"

    assert restored.search_term == "Garbanzo Beans"


def test_constraint_set_round_trip(
    serializer,
):

    requirement = BasketRequirement(
        ingredient_id=1,
        quantity=Decimal("1500"),
        unit="milliliter",
    )

    constraint_set = IngredientConstraintSet(
        requirement=requirement,
        constraints=(
            IngredientConstraint(
                attribute="lactose_free",
                expected_value="true",
            ),
            IngredientConstraint(
                attribute="fat_percentage",
                expected_value="2",
            ),
        ),
        is_confirmed=True,
    )

    restored = round_trip(
        serializer,
        constraint_set,
    )

    assert isinstance(
        restored,
        IngredientConstraintSet,
    )

    assert restored == constraint_set

    assert isinstance(
        restored.requirement,
        BasketRequirement,
    )

    assert isinstance(
        restored.constraints,
        tuple,
    )

    assert all(
        isinstance(
            constraint,
            IngredientConstraint,
        )
        for constraint in restored.constraints
    )

    assert restored.is_confirmed is True


def test_domain_object_inside_dictionary(
    serializer,
):

    requirement = BasketRequirement(
        ingredient_id=1,
        quantity=Decimal("500"),
        unit="gram",
    )

    original = {
        "requirement": requirement,
        "attempted_queries": (
            "Chickpeas",
            "Garbanzo Beans",
        ),
        "status": "approval_required",
    }

    restored = round_trip(
        serializer,
        original,
    )

    assert restored == original

    assert isinstance(
        restored["requirement"],
        BasketRequirement,
    )

    assert isinstance(
        restored["attempted_queries"],
        tuple,
    )


def test_domain_object_inside_tuple(
    serializer,
):

    requirement = BasketRequirement(
        ingredient_id=1,
        quantity=Decimal("500"),
        unit="gram",
    )

    original = (requirement,)

    restored = round_trip(
        serializer,
        original,
    )

    assert isinstance(restored, tuple)

    assert isinstance(
        restored[0],
        BasketRequirement,
    )

    assert restored == original


def test_domain_object_inside_list(
    serializer,
):

    requirement = BasketRequirement(
        ingredient_id=1,
        quantity=Decimal("500"),
        unit="gram",
    )

    original = [requirement]

    restored = round_trip(
        serializer,
        original,
    )

    assert isinstance(restored, list)

    assert isinstance(
        restored[0],
        BasketRequirement,
    )

    assert restored == original


def test_preserves_domain_object_dictionary_key(
    serializer,
):

    requirement = BasketRequirement(
        ingredient_id=1,
        quantity=Decimal("500"),
        unit="gram",
    )

    original = {
        requirement: "accepted",
    }

    restored = round_trip(
        serializer,
        original,
    )

    assert restored == original

    restored_key = next(iter(restored))

    assert isinstance(
        restored_key,
        BasketRequirement,
    )

    assert restored[requirement] == "accepted"


def test_preserves_tuple_dictionary_key(
    serializer,
):

    original = {
        (1, "gram"): Decimal("500"),
    }

    restored = round_trip(
        serializer,
        original,
    )

    assert restored == original

    restored_key = next(iter(restored))

    assert isinstance(restored_key, tuple)


def test_registered_domain_type_identifier(
    serializer,
):

    requirement = BasketRequirement(
        ingredient_id=1,
        quantity=Decimal("500"),
        unit="gram",
    )

    type_name, payload = serializer.dumps_typed(
        requirement
    )

    assert type_name == (
        "pantrypilot:domain:BasketRequirement"
    )

    assert isinstance(payload, bytes)


def test_unsupported_domain_type(
    serializer,
):

    with pytest.raises(
        ValueError,
        match="Unsupported checkpoint type",
    ):

        serializer.loads_typed(
            (
                "pantrypilot:domain:UnknownDomainType",
                b"{}",
            )
        )


def test_unsupported_checkpoint_type(
    serializer,
):

    with pytest.raises(
        ValueError,
        match="Unsupported checkpoint type",
    ):

        serializer.loads_typed(
            (
                "pantrypilot:unknown",
                b"{}",
            )
        )


def test_invalid_domain_payload(
    serializer,
):

    with pytest.raises(ValidationError):

        serializer.loads_typed(
            (
                "pantrypilot:domain:BasketRequirement",
                b"{}",
            )
        )


def test_invalid_domain_json(
    serializer,
):

    with pytest.raises(ValidationError):

        serializer.loads_typed(
            (
                "pantrypilot:domain:BasketRequirement",
                b"invalid-json",
            )
        )


def test_pickle_fallback_is_disabled(
    serializer,
):

    assert (
        serializer.default_serializer.pickle_fallback
        is False
    )