from dataclasses import dataclass

from backend.domain.basket_cost_calculator import (
    BasketRequirement,
)

@dataclass(frozen=True, slots=True)
class IngredientConstraint:

    attribute: str
    expected_value: str

    def __post_init__(self) -> None:

        if not isinstance(self.attribute, str):
            raise ValueError(
                "Constraint attribute must be a string"
            )

        if not isinstance(self.expected_value, str):
            raise ValueError(
                "Constraint expected value must be a string"
            )

        attribute = self.attribute.strip().casefold()

        expected_value = (
            self.expected_value.strip().casefold()
        )

        if not attribute:
            raise ValueError(
                "Constraint attribute cannot be blank"
            )

        if not expected_value:
            raise ValueError(
                "Constraint expected value cannot be blank"
            )

        object.__setattr__(
            self,
            "attribute",
            attribute,
        )

        object.__setattr__(
            self,
            "expected_value",
            expected_value,
        )


@dataclass(frozen=True, slots=True)
class IngredientConstraintSet:

    requirement: BasketRequirement

    constraints: tuple[IngredientConstraint, ...]

    is_confirmed: bool = False

    def __post_init__(self) -> None:

        if not isinstance(
            self.requirement,
            BasketRequirement,
        ):
            raise ValueError(
                "Invalid basket requirement"
            )

        if not isinstance(self.constraints, tuple):
            raise ValueError(
                "Ingredient constraints must be a tuple"
            )

        if not isinstance(self.is_confirmed, bool):
            raise ValueError(
                "Constraint confirmation must be a boolean"
            )

        seen_constraints: dict[str, str] = {}

        for constraint in self.constraints:

            if not isinstance(
                constraint,
                IngredientConstraint,
            ):
                raise ValueError(
                    "Invalid ingredient constraint"
                )

            attribute = constraint.attribute

            expected_value = constraint.expected_value

            if attribute in seen_constraints:

                if (
                    seen_constraints[attribute]
                    != expected_value
                ):
                    raise ValueError(
                        f"Conflicting constraint values for: "
                        f"{attribute}"
                    )

                raise ValueError(
                    f"Duplicate constraint attribute: "
                    f"{attribute}"
                )

            seen_constraints[attribute] = expected_value

    def get_constraint(
        self,
        attribute: str,
    ) -> IngredientConstraint | None:

        if not isinstance(attribute, str):
            raise ValueError(
                "Constraint attribute must be a string"
            )

        normalized_attribute = (
            attribute.strip().casefold()
        )

        if not normalized_attribute:
            raise ValueError(
                "Constraint attribute cannot be blank"
            )

        for constraint in self.constraints:

            if constraint.attribute == normalized_attribute:

                return constraint

        return None