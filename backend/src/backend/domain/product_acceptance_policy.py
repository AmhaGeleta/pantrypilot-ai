from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from backend.domain.basket_cost_calculator import (
    BasketRequirement,
)

from backend.domain.product_suitability import (
    ProductSuitability,
    ProductSuitabilityAssessment,
    ProductSuitabilityResult,
)

from backend.integrations.retailers.models import (
    RetailerOffer,
)

from backend.domain.ingredient_constraint import (
    IngredientConstraintSet,
)

from backend.domain.product_evidence import (
    ProductEvidenceSet,
)

from backend.domain.constraint_verification import (
    ConstraintVerificationResult,
    verify_ingredient_constraints,
)


class ProductAcceptanceDecision(StrEnum):

    ACCEPTED = "accepted"

    REQUIRES_APPROVAL = "requires_approval"

    APPROVED_SUBSTITUTE = "approved_substitute"

    REJECTED = "rejected"


@dataclass(frozen=True, slots=True)
class ProductAcceptanceResult:

    assessment: ProductSuitabilityAssessment

    decision: ProductAcceptanceDecision

    reason: str

    def __post_init__(self) -> None:

        if not isinstance(
            self.assessment,
            ProductSuitabilityAssessment,
        ):
            raise ValueError(
                "Invalid product suitability assessment"
            )

        if not isinstance(
            self.decision,
            ProductAcceptanceDecision,
        ):
            raise ValueError(
                "Invalid product acceptance decision"
            )

        if not isinstance(self.reason, str):
            raise ValueError(
                "Acceptance reason must be a string"
            )

        reason = self.reason.strip()

        if not reason:
            raise ValueError(
                "Acceptance reason cannot be blank"
            )

        if (
            self.decision
            == ProductAcceptanceDecision.ACCEPTED
            and self.assessment.suitability
            != ProductSuitability.EXACT_MATCH
        ):
            raise ValueError(
                "Only exact matches can be accepted"
            )

        if (
            self.decision
            == ProductAcceptanceDecision.REQUIRES_APPROVAL
            and self.assessment.suitability
            != ProductSuitability.POTENTIAL_SUBSTITUTE
        ):
            raise ValueError(
                "Only potential substitutes can require approval"
            )

        if (
            self.decision
            == ProductAcceptanceDecision.APPROVED_SUBSTITUTE
            and self.assessment.suitability
            != ProductSuitability.POTENTIAL_SUBSTITUTE
        ):
            raise ValueError(
                "Only potential substitutes can be approved "
                "as substitutes"
            )

        object.__setattr__(
            self,
            "reason",
            reason,
        )

    @property
    def requirement(self) -> BasketRequirement:

        return self.assessment.requirement

    @property
    def offer(self) -> RetailerOffer:

        return self.assessment.offer

    @property
    def suitability(self) -> ProductSuitability:

        return self.assessment.suitability

    @property
    def is_accepted(self) -> bool:

        return self.decision in (
            ProductAcceptanceDecision.ACCEPTED,
            ProductAcceptanceDecision.APPROVED_SUBSTITUTE,
        )


@dataclass(frozen=True, slots=True)
class ProductAcceptanceBatchResult:

    suitability_result: ProductSuitabilityResult

    results: tuple[ProductAcceptanceResult, ...]

    @property
    def accepted_offers(
        self,
    ) -> tuple[RetailerOffer, ...]:

        return tuple(
            result.offer
            for result in self.accepted_results
        )

    @property
    def accepted_results(
        self,
    ) -> tuple[ProductAcceptanceResult, ...]:

        return tuple(
            result
            for result in self.results
            if result.is_accepted
        )

    @property
    def approval_required_results(
        self,
    ) -> tuple[ProductAcceptanceResult, ...]:

        return self.get_results_by_decision(
            ProductAcceptanceDecision.REQUIRES_APPROVAL
        )

    @property
    def rejected_results(
        self,
    ) -> tuple[ProductAcceptanceResult, ...]:

        return self.get_results_by_decision(
            ProductAcceptanceDecision.REJECTED
        )

    def __post_init__(self) -> None:

        if not isinstance(
            self.suitability_result,
            ProductSuitabilityResult,
        ):
            raise ValueError(
                "Invalid product suitability result"
            )

        if not isinstance(self.results, tuple):
            raise ValueError(
                "Acceptance results must be a tuple"
            )

        if any(
            not isinstance(result, ProductAcceptanceResult)
            for result in self.results
        ):
            raise ValueError(
                "Invalid product acceptance result"
            )

        assessed_candidates = tuple(
            result.assessment
            for result in self.results
        )

        if (
            assessed_candidates
            != self.suitability_result.assessments
        ):
            raise ValueError(
                "Acceptance results must match suitability "
                "assessments in their original order"
            )

    def get_results_by_decision(
        self,
        decision: ProductAcceptanceDecision,
    ) -> tuple[ProductAcceptanceResult, ...]:

        return tuple(
            result
            for result in self.results
            if result.decision == decision
        )


def evaluate_product_acceptance(
    assessment: ProductSuitabilityAssessment,
    *,
    mandatory_constraints_verified: bool = False,
) -> ProductAcceptanceResult:

    if not isinstance(
        assessment,
        ProductSuitabilityAssessment,
    ):
        raise ValueError(
            "Invalid product suitability assessment"
        )

    if not isinstance(
        mandatory_constraints_verified,
        bool,
    ):
        raise ValueError(
            "Mandatory constraint verification must be a boolean"
        )

    if assessment.suitability == ProductSuitability.INCOMPATIBLE:

        decision = ProductAcceptanceDecision.REJECTED

        reason = "Product is incompatible with the requirement"

    elif assessment.suitability == ProductSuitability.UNCERTAIN:

        decision = ProductAcceptanceDecision.REJECTED

        reason = "Product suitability could not be established"

    elif not mandatory_constraints_verified:

        decision = ProductAcceptanceDecision.REJECTED

        reason = "Mandatory constraints have not been verified"

    elif assessment.suitability == ProductSuitability.EXACT_MATCH:

        decision = ProductAcceptanceDecision.ACCEPTED

        reason = "Exact match with verified mandatory constraints"

    else:

        decision = ProductAcceptanceDecision.REQUIRES_APPROVAL

        reason = "Potential substitute requires user approval"

    return ProductAcceptanceResult(
        assessment=assessment,
        decision=decision,
        reason=reason,
    )


def resolve_product_approval(
    result: ProductAcceptanceResult,
    approved: bool,
) -> ProductAcceptanceResult:

    if not isinstance(
        result,
        ProductAcceptanceResult,
    ):
        raise ValueError(
            "Invalid product acceptance result"
        )

    if not isinstance(approved, bool):
        raise ValueError(
            "Approval decision must be a boolean"
        )

    if (
        result.decision
        != ProductAcceptanceDecision.REQUIRES_APPROVAL
    ):
        raise ValueError(
            "Product is not awaiting approval"
        )

    if approved:

        decision = (
            ProductAcceptanceDecision.APPROVED_SUBSTITUTE
        )

        reason = "Potential substitute approved by user"

    else:

        decision = ProductAcceptanceDecision.REJECTED

        reason = "Potential substitute rejected by user"

    return ProductAcceptanceResult(
        assessment=result.assessment,
        decision=decision,
        reason=reason,
    )


def evaluate_product_acceptance_batch(
    suitability_result: ProductSuitabilityResult,
    *,
    constraint_verifier: Callable[
        [ProductSuitabilityAssessment],
        bool,
    ] | None = None,
) -> ProductAcceptanceBatchResult:

    if not isinstance(
        suitability_result,
        ProductSuitabilityResult,
    ):
        raise ValueError(
            "Invalid product suitability result"
        )

    if (
        constraint_verifier is not None
        and not callable(constraint_verifier)
    ):
        raise ValueError(
            "Constraint verifier must be callable"
        )

    results: list[ProductAcceptanceResult] = []

    for assessment in suitability_result.assessments:

        mandatory_constraints_verified = False

        if (
            constraint_verifier is not None
            and assessment.suitability in (
                ProductSuitability.EXACT_MATCH,
                ProductSuitability.POTENTIAL_SUBSTITUTE,
            )
        ):
            mandatory_constraints_verified = (
                constraint_verifier(assessment)
            )

        result = evaluate_product_acceptance(
            assessment=assessment,
            mandatory_constraints_verified=(
                mandatory_constraints_verified
            ),
        )

        results.append(result)

    return ProductAcceptanceBatchResult(
        suitability_result=suitability_result,
        results=tuple(results),
    )


def evaluate_product_acceptance_with_evidence(
    assessment: ProductSuitabilityAssessment,
    constraint_set: IngredientConstraintSet,
    trusted_evidence: ProductEvidenceSet,
) -> tuple[
    ProductAcceptanceResult,
    tuple[ConstraintVerificationResult, ...],
]:

    if not isinstance(
        assessment,
        ProductSuitabilityAssessment,
    ):
        raise ValueError(
            "Invalid product suitability assessment"
        )

    if not isinstance(
        constraint_set,
        IngredientConstraintSet,
    ):
        raise ValueError(
            "Invalid ingredient constraint set"
        )

    if not isinstance(
        trusted_evidence,
        ProductEvidenceSet,
    ):
        raise ValueError(
            "Invalid product evidence set"
        )

    if assessment.requirement != constraint_set.requirement:

        raise ValueError(
            "Constraint set must match the assessment requirement"
        )

    assessment_product = assessment.offer.product

    evidence_product = trusted_evidence.product

    if (
        assessment_product.retailer.strip().casefold()
        != evidence_product.retailer.strip().casefold()
        or assessment_product.product_id.strip()
        != evidence_product.product_id.strip()
    ):
        raise ValueError(
            "Evidence must belong to the assessed product"
        )

    verified, verification_results = (
        verify_ingredient_constraints(
            constraint_set=constraint_set,
            trusted_evidence=trusted_evidence,
        )
    )

    acceptance_result = evaluate_product_acceptance(
        assessment=assessment,
        mandatory_constraints_verified=verified,
    )

    return acceptance_result, verification_results