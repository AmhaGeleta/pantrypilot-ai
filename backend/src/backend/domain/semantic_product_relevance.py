from dataclasses import dataclass
from math import isfinite

from backend.domain.product_relevance_scorer import (
    ScoredProductCandidate,
)

from backend.domain.basket_cost_calculator import (
    BasketRequirement,
)

from backend.integrations.retailers.models import (
    RetailerOffer,
)

from backend.domain.ingredient_product_filter import (
    ProductCandidateFilterResult,
)

@dataclass(frozen=True, slots=True)
class SemanticProductCandidate:

    lexical_candidate: ScoredProductCandidate
    semantic_score: float

    def __post_init__(self):

        if (
            not isfinite(self.semantic_score)
            or not -1.0 <= self.semantic_score <= 1.0
        ):
            raise ValueError(
                "Semantic score must be finite "
                "and between -1 and 1"
            )


    @property
    def requirement(self) -> BasketRequirement:

        return self.lexical_candidate.requirement

    @property
    def offer(self) -> RetailerOffer:

        return self.lexical_candidate.offer

    @property
    def lexical_score(self) -> float:

        return self.lexical_candidate.lexical_score


@dataclass(frozen=True, slots=True)
class SemanticProductRelevanceResult:

    filter_result: ProductCandidateFilterResult

    scored_candidates: tuple[
        SemanticProductCandidate, ...
    ]

    provider_name: str
    model_name: str


    def __post_init__(self):

        requirement = self.filter_result.requirement

        if (
            self.filter_result.search_result.query.ingredient_id
            != requirement.ingredient_id
        ):
            raise ValueError(
                "Search result and requirement ingredient IDs "
                "must match"
            )

        if any(
            candidate.requirement != requirement
            for candidate in self.scored_candidates
        ):
            raise ValueError(
                "Semantic candidates must belong "
                "to the same requirement"
            )

        scored_offers = tuple(
            candidate.offer
            for candidate in self.scored_candidates
        )

        if scored_offers != self.filter_result.eligible_offers:
            raise ValueError(
                "Semantic candidates must match "
                "eligible offers in their original order"
            )

        provider_name = self.provider_name.strip().lower()
        model_name = self.model_name.strip()

        if not provider_name:
            raise ValueError(
                "Embedding provider name cannot be blank"
            )

        if not model_name:
            raise ValueError(
                "Embedding model name cannot be blank"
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