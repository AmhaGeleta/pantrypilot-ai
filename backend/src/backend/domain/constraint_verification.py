from enum import StrEnum

from dataclasses import dataclass

from backend.domain.ingredient_constraint import (
    IngredientConstraint,
    IngredientConstraintSet,
)

from backend.domain.product_evidence import (
    ProductEvidence,
)

from backend.domain.product_evidence import (
    ProductEvidence,
    ProductEvidenceSet,
)

class ConstraintVerificationStatus(StrEnum):

    SATISFIED = "satisfied"

    VIOLATED = "violated"

    UNVERIFIED = "unverified"


@dataclass(frozen=True, slots=True)
class ConstraintVerificationResult:

    constraint: IngredientConstraint

    status: ConstraintVerificationStatus

    evidence: tuple[ProductEvidence, ...]

    reason: str

    def __post_init__(self) -> None:

        if not isinstance(
            self.constraint,
            IngredientConstraint,
        ):
            raise ValueError("Invalid ingredient constraint")

        if not isinstance(
            self.status,
            ConstraintVerificationStatus,
        ):
            raise ValueError("Invalid verification status")

        if not isinstance(self.evidence, tuple):
            raise ValueError("Evidence must be a tuple")

        if not isinstance(self.reason, str):
            raise ValueError("Verification reason must be a string")

        reason = self.reason.strip()

        if not reason:
            raise ValueError("Verification reason cannot be blank")

        if any(
            not isinstance(record, ProductEvidence)
            for record in self.evidence
        ):
            raise ValueError("Invalid product evidence")

        if any(
            record.attribute != self.constraint.attribute
            for record in self.evidence
        ):
            raise ValueError(
                "Evidence must match the constraint attribute"
            )

        product_identities = {
            (record.retailer, record.product_id)
            for record in self.evidence
        }

        if len(product_identities) > 1:
            raise ValueError(
                "Evidence must belong to the same product"
            )

        observed_values = {
            record.observed_value
            for record in self.evidence
        }

        expected_value = self.constraint.expected_value

        if (
            self.status == ConstraintVerificationStatus.SATISFIED
            and observed_values != {expected_value}
        ):
            raise ValueError(
                "Satisfied constraint requires matching evidence"
            )

        if (
            self.status == ConstraintVerificationStatus.VIOLATED
            and (
                len(observed_values) != 1
                or expected_value in observed_values
            )
        ):
            raise ValueError(
                "Violated constraint requires consistent opposing evidence"
            )

        object.__setattr__(self, "reason", reason)

def verify_constraint(
    constraint: IngredientConstraint,
    trusted_evidence: ProductEvidenceSet,
) -> ConstraintVerificationResult:

    if not isinstance(constraint, IngredientConstraint):
        raise ValueError("Invalid ingredient constraint")

    if not isinstance(trusted_evidence, ProductEvidenceSet):
        raise ValueError("Invalid product evidence set")

    evidence = tuple(
        record
        for record in trusted_evidence.get_evidence(
            constraint.attribute
        )
        if record.source != "llm_proposal"
    )

    observed_values = {
        record.observed_value
        for record in evidence
    }

    if not observed_values:

        status = ConstraintVerificationStatus.UNVERIFIED
        reason = "No supporting evidence available"

    elif len(observed_values) > 1:

        status = ConstraintVerificationStatus.UNVERIFIED
        reason = "Conflicting product evidence"

    elif constraint.expected_value in observed_values:

        status = ConstraintVerificationStatus.SATISFIED
        reason = "Observed value matches expected value"

    else:

        status = ConstraintVerificationStatus.VIOLATED
        reason = "Observed value differs from expected value"

    return ConstraintVerificationResult(
        constraint=constraint,
        status=status,
        evidence=evidence,
        reason=reason,
    )

def verify_ingredient_constraints(
    constraint_set: IngredientConstraintSet,
    trusted_evidence: ProductEvidenceSet,
) -> tuple[bool, tuple[ConstraintVerificationResult, ...]]:

    if not isinstance(
        constraint_set,
        IngredientConstraintSet,
    ):
        raise ValueError("Invalid ingredient constraint set")

    if not isinstance(
        trusted_evidence,
        ProductEvidenceSet,
    ):
        raise ValueError("Invalid product evidence set")

    results = tuple(
        verify_constraint(
            constraint=constraint,
            trusted_evidence=trusted_evidence,
        )
        for constraint in constraint_set.constraints
    )

    all_verified = (
        constraint_set.is_confirmed
        and all(
            result.status
            == ConstraintVerificationStatus.SATISFIED
            for result in results
        )
    )

    return all_verified, results