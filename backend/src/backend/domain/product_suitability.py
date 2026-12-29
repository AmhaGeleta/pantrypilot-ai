from dataclasses import dataclass
from enum import StrEnum

from backend.domain.basket_cost_calculator import (
    BasketRequirement,
)

from backend.domain.hybrid_product_relevance import (
    HybridProductCandidate,
    HybridProductRelevanceResult,
)

from backend.domain.product_evidence import (
    ProductEvidence,
)

from backend.integrations.retailers.models import (
    RetailerOffer,
)


class ProductSuitability(StrEnum):

    EXACT_MATCH = "exact_match"

    POTENTIAL_SUBSTITUTE = "potential_substitute"

    INCOMPATIBLE = "incompatible"

    UNCERTAIN = "uncertain"


@dataclass(frozen=True, slots=True)
class ProductSuitabilityAssessment:

    hybrid_candidate: HybridProductCandidate

    suitability: ProductSuitability

    reason: str

    proposed_evidence: tuple[ProductEvidence, ...] = ()

    def __post_init__(self) -> None:

        if not isinstance(
            self.suitability,
            ProductSuitability,
        ):
            raise ValueError(
                "Invalid product suitability classification"
            )

        reason = self.reason.strip()

        if not reason:
            raise ValueError(
                "Assessment reason cannot be blank"
            )

        object.__setattr__(
            self,
            "reason",
            reason,
        )

    @property
    def requirement(self) -> BasketRequirement:

        return self.hybrid_candidate.requirement

    @property
    def offer(self) -> RetailerOffer:

        return self.hybrid_candidate.offer

    @property
    def lexical_score(self) -> float:

        return self.hybrid_candidate.lexical_score

    @property
    def semantic_score(self) -> float:

        return self.hybrid_candidate.semantic_score

    @property
    def hybrid_score(self) -> float:

        return self.hybrid_candidate.hybrid_score


@dataclass(frozen=True, slots=True)
class ProductSuitabilityResult:

    hybrid_result: HybridProductRelevanceResult

    assessments: tuple[ProductSuitabilityAssessment, ...]

    provider_name: str

    model_name: str

    def __post_init__(self) -> None:

        assessed_candidates = tuple(
            assessment.hybrid_candidate
            for assessment in self.assessments
        )

        if (
            assessed_candidates
            != self.hybrid_result.ranked_candidates
        ):
            raise ValueError(
                "Assessments must match ranked candidates "
                "in their original order"
            )

        provider_name = self.provider_name.strip().lower()

        model_name = self.model_name.strip()

        if not provider_name:
            raise ValueError(
                "LLM provider name cannot be blank"
            )

        if not model_name:
            raise ValueError(
                "LLM model name cannot be blank"
            )

        object.__setattr__(
            self,
            "provider_name",
            provider_name,
        )

        object.__setattr__(
            self,
            "model_name",
            model_name,
        )

    def get_assessments_by_suitability(
        self,
        suitability: ProductSuitability,
    ) -> tuple[ProductSuitabilityAssessment, ...]:

        return tuple(
            assessment
            for assessment in self.assessments
            if assessment.suitability == suitability
        )

    @property
    def exact_matches(
        self,
    ) -> tuple[ProductSuitabilityAssessment, ...]:

        return self.get_assessments_by_suitability(
            ProductSuitability.EXACT_MATCH
        )

    @property
    def potential_substitutes(
        self,
    ) -> tuple[ProductSuitabilityAssessment, ...]:

        return self.get_assessments_by_suitability(
            ProductSuitability.POTENTIAL_SUBSTITUTE
        )

    @property
    def incompatible_products(
        self,
    ) -> tuple[ProductSuitabilityAssessment, ...]:

        return self.get_assessments_by_suitability(
            ProductSuitability.INCOMPATIBLE
        )

    @property
    def uncertain_products(
        self,
    ) -> tuple[ProductSuitabilityAssessment, ...]:

        return self.get_assessments_by_suitability(
            ProductSuitability.UNCERTAIN
        )
