from dataclasses import FrozenInstanceError
from decimal import Decimal

import pytest

from backend.domain.basket_cost_calculator import (
    BasketRequirement,
)

from backend.domain.ingredient_constraint import (
    IngredientConstraint,
    IngredientConstraintSet,
)


@pytest.fixture
def requirement():

    return BasketRequirement(
        ingredient_id=5,
        quantity=Decimal("1500"),
        unit="milliliter",
    )


@pytest.fixture
def constraints():

    return (
        IngredientConstraint("product_type", "milk"),
        IngredientConstraint("lactose_free", "true"),
        IngredientConstraint("fat_percentage", "2"),
    )


@pytest.fixture
def constraint_set(requirement, constraints):

    return IngredientConstraintSet(
        requirement=requirement,
        constraints=constraints,
    )


# ============================================================
# IngredientConstraint
# ============================================================


def test_create_constraint():

    constraint = IngredientConstraint(
        attribute="lactose_free",
        expected_value="true",
    )

    assert constraint.attribute == "lactose_free"
    assert constraint.expected_value == "true"


@pytest.mark.parametrize(
    "attribute,expected",
    [
        ("Lactose_Free", "lactose_free"),
        ("  lactose_free  ", "lactose_free"),
        ("PRODUCT_TYPE", "product_type"),
        ("\tFat_Percentage\n", "fat_percentage"),
    ],
)
def test_attribute_normalization(attribute, expected):

    constraint = IngredientConstraint(attribute, "true")

    assert constraint.attribute == expected


@pytest.mark.parametrize(
    "value,expected",
    [
        ("TRUE", "true"),
        ("  Milk  ", "milk"),
        ("\t2\n", "2"),
        ("FALSE", "false"),
    ],
)
def test_value_normalization(value, expected):

    constraint = IngredientConstraint("attribute", value)

    assert constraint.expected_value == expected


@pytest.mark.parametrize(
    "attribute",
    [None, 123, True, [], {}],
)
def test_invalid_attribute_type(attribute):

    with pytest.raises(ValueError, match="must be a string"):

        IngredientConstraint(attribute, "true")


@pytest.mark.parametrize(
    "value",
    [None, 123, True, [], {}],
)
def test_invalid_value_type(value):

    with pytest.raises(ValueError, match="must be a string"):

        IngredientConstraint("lactose_free", value)


@pytest.mark.parametrize(
    "attribute",
    ["", " ", "\t", "\n"],
)
def test_blank_attribute(attribute):

    with pytest.raises(ValueError, match="cannot be blank"):

        IngredientConstraint(attribute, "true")


@pytest.mark.parametrize(
    "value",
    ["", " ", "\t", "\n"],
)
def test_blank_expected_value(value):

    with pytest.raises(ValueError, match="cannot be blank"):

        IngredientConstraint("lactose_free", value)


def test_constraint_equality():

    first = IngredientConstraint(
        "  Lactose_Free  ",
        " TRUE ",
    )

    second = IngredientConstraint(
        "lactose_free",
        "true",
    )

    assert first == second


def test_constraint_hash():

    first = IngredientConstraint(
        "LACTOSE_FREE",
        "TRUE",
    )

    second = IngredientConstraint(
        "lactose_free",
        "true",
    )

    assert hash(first) == hash(second)
    assert len({first, second}) == 1


def test_constraint_is_immutable():

    constraint = IngredientConstraint(
        "lactose_free",
        "true",
    )

    with pytest.raises(FrozenInstanceError):

        constraint.expected_value = "false"


# ============================================================
# IngredientConstraintSet
# ============================================================


def test_create_constraint_set(
    constraint_set,
    requirement,
    constraints,
):

    assert constraint_set.requirement is requirement
    assert constraint_set.constraints == constraints
    assert constraint_set.is_confirmed is False


def test_confirmed_constraint_set(
    requirement,
    constraints,
):

    result = IngredientConstraintSet(
        requirement=requirement,
        constraints=constraints,
        is_confirmed=True,
    )

    assert result.is_confirmed is True


@pytest.mark.parametrize(
    "confirmed",
    [True, False],
)
def test_empty_constraint_set(
    requirement,
    confirmed,
):

    result = IngredientConstraintSet(
        requirement=requirement,
        constraints=(),
        is_confirmed=confirmed,
    )

    assert result.constraints == ()
    assert result.is_confirmed is confirmed


@pytest.mark.parametrize(
    "requirement",
    [None, 123, "milk"],
)
def test_invalid_requirement(requirement):

    with pytest.raises(ValueError, match="Invalid basket requirement"):

        IngredientConstraintSet(
            requirement=requirement,
            constraints=(),
        )


def test_constraints_must_be_tuple(
    requirement,
    constraints,
):

    with pytest.raises(ValueError, match="must be a tuple"):

        IngredientConstraintSet(
            requirement=requirement,
            constraints=list(constraints),
        )


@pytest.mark.parametrize(
    "confirmed",
    [None, 0, 1, "true", "false"],
)
def test_invalid_confirmation(
    requirement,
    confirmed,
):

    with pytest.raises(ValueError, match="must be a boolean"):

        IngredientConstraintSet(
            requirement=requirement,
            constraints=(),
            is_confirmed=confirmed,
        )


@pytest.mark.parametrize(
    "constraint",
    [None, "invalid", 123],
)
def test_invalid_constraint_record(
    requirement,
    constraint,
):

    with pytest.raises(ValueError, match="Invalid ingredient constraint"):

        IngredientConstraintSet(
            requirement=requirement,
            constraints=(constraint,),
        )


def test_duplicate_constraint(requirement):

    with pytest.raises(
        ValueError,
        match="Duplicate constraint attribute",
    ):

        IngredientConstraintSet(
            requirement=requirement,
            constraints=(
                IngredientConstraint("lactose_free", "true"),
                IngredientConstraint("lactose_free", "true"),
            ),
        )


def test_duplicate_constraint_after_normalization(
    requirement,
):

    with pytest.raises(
        ValueError,
        match="Duplicate constraint attribute",
    ):

        IngredientConstraintSet(
            requirement=requirement,
            constraints=(
                IngredientConstraint("Lactose_Free", "TRUE"),
                IngredientConstraint(" lactose_free ", "true"),
            ),
        )


def test_conflicting_constraints(requirement):

    with pytest.raises(
        ValueError,
        match="Conflicting constraint values",
    ):

        IngredientConstraintSet(
            requirement=requirement,
            constraints=(
                IngredientConstraint("lactose_free", "true"),
                IngredientConstraint("lactose_free", "false"),
            ),
        )


def test_constraint_order_is_preserved(
    constraint_set,
    constraints,
):

    assert constraint_set.constraints == constraints


def test_constraint_set_is_immutable(constraint_set):

    with pytest.raises(FrozenInstanceError):

        constraint_set.is_confirmed = True


# ============================================================
# Constraint lookup
# ============================================================


@pytest.mark.parametrize(
    "attribute,expected",
    [
        ("product_type", "milk"),
        ("lactose_free", "true"),
        ("fat_percentage", "2"),
        ("  FAT_PERCENTAGE  ", "2"),
        ("\tLACTOSE_FREE\n", "true"),
    ],
)
def test_get_constraint(
    constraint_set,
    attribute,
    expected,
):

    result = constraint_set.get_constraint(attribute)

    assert result is not None
    assert result.expected_value == expected


def test_get_constraint_preserves_original_object(
    constraint_set,
    constraints,
):

    assert (
        constraint_set.get_constraint("product_type")
        is constraints[0]
    )


def test_missing_constraint(constraint_set):

    assert constraint_set.get_constraint("organic") is None


def test_lookup_empty_constraint_set(requirement):

    result = IngredientConstraintSet(
        requirement=requirement,
        constraints=(),
    )

    assert result.get_constraint("organic") is None


@pytest.mark.parametrize(
    "attribute",
    [None, 123, True, []],
)
def test_invalid_lookup_attribute(
    constraint_set,
    attribute,
):

    with pytest.raises(ValueError, match="must be a string"):

        constraint_set.get_constraint(attribute)


@pytest.mark.parametrize(
    "attribute",
    ["", " ", "\t", "\n"],
)
def test_blank_lookup_attribute(
    constraint_set,
    attribute,
):

    with pytest.raises(ValueError, match="cannot be blank"):

        constraint_set.get_constraint(attribute)