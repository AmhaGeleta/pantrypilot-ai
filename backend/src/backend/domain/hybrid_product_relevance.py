from math import isfinite

from dataclasses import dataclass, field

from backend.domain.semantic_product_relevance import (
    SemanticProductCandidate,
)

from backend.domain.basket_cost_calculator import (
    BasketRequirement,
)

from backend.integrations.retailers.models import (
    RetailerOffer,
)

from backend.domain.semantic_product_relevance import (
    SemanticProductCandidate,
    SemanticProductRelevanceResult,
)

@dataclass(frozen=True, slots=True)
class HybridProductCandidate:

    semantic_candidate: SemanticProductCandidate

    lexical_weight: float = 0.3

    hybrid_score: float = field(init=False)

    def __post_init__(self):

        score = calculate_hybrid_relevance(
            lexical_score=self.semantic_candidate.lexical_score,
            semantic_score=self.semantic_candidate.semantic_score,
            lexical_weight=self.lexical_weight,
        )

        object.__setattr__(
            self,
            "hybrid_score",
            score,
        )

    @property
    def requirement(self) -> BasketRequirement:

        return self.semantic_candidate.requirement

    @property
    def offer(self) -> RetailerOffer:

        return self.semantic_candidate.offer

    @property
    def lexical_score(self) -> float:

        return self.semantic_candidate.lexical_score

    @property
    def semantic_score(self) -> float:

        return self.semantic_candidate.semantic_score


@dataclass(frozen=True, slots=True)
class HybridProductRelevanceResult:

    semantic_result: SemanticProductRelevanceResult

    lexical_weight: float

    ranked_candidates: tuple[
        HybridProductCandidate, ...
    ]

    def __post_init__(self):

        expected_candidates = rank_hybrid_candidates(
            score_hybrid_candidates(
                self.semantic_result,
                lexical_weight=self.lexical_weight,
            )
        )

        if any(
            candidate.lexical_weight != self.lexical_weight
            for candidate in self.ranked_candidates
        ):
            raise ValueError(
                "Ranked candidates must use "
                "the configured lexical weight"
            )

        if self.ranked_candidates != expected_candidates:
            raise ValueError(
                "Ranked candidates must match "
                "the expected hybrid ranking"
            )

    @property
    def best_candidate(self) -> HybridProductCandidate | None:

        if not self.ranked_candidates:
            return None

        return self.ranked_candidates[0]

def normalize_semantic_score(
    semantic_score: float,
) -> float:

    if (
        not isfinite(semantic_score)
        or not -1.0 <= semantic_score <= 1.0
    ):
        raise ValueError(
            "Semantic score must be finite "
            "and between -1 and 1"
        )

    return (semantic_score + 1.0) / 2.0


def calculate_hybrid_relevance(
    lexical_score: float,
    semantic_score: float,
    *,
    lexical_weight: float = 0.3,
) -> float:

    if (
        not isfinite(lexical_score)
        or not 0.0 <= lexical_score <= 1.0
    ):
        raise ValueError(
            "Lexical score must be finite "
            "and between 0 and 1"
        )

    if (
        not isfinite(lexical_weight)
        or not 0.0 <= lexical_weight <= 1.0
    ):
        raise ValueError(
            "Lexical weight must be finite "
            "and between 0 and 1"
        )

    normalized_semantic_score = (
        normalize_semantic_score(semantic_score)
    )

    semantic_weight = 1.0 - lexical_weight

    return (
        lexical_weight * lexical_score
        + semantic_weight * normalized_semantic_score
    )


def score_hybrid_candidates(
    semantic_result: SemanticProductRelevanceResult,
    *,
    lexical_weight: float = 0.3,
) -> tuple[HybridProductCandidate, ...]:

    if (
        not isfinite(lexical_weight)
        or not 0.0 <= lexical_weight <= 1.0
    ):
        raise ValueError(
            "Lexical weight must be finite "
            "and between 0 and 1"
        )

    hybrid_candidates = tuple(
        HybridProductCandidate(
            semantic_candidate=candidate,
            lexical_weight=lexical_weight,
        )
        for candidate in semantic_result.scored_candidates
    )

    return hybrid_candidates


def rank_hybrid_candidates(
    candidates: tuple[HybridProductCandidate, ...],
) -> tuple[HybridProductCandidate, ...]:

    if not candidates:
        return ()

    requirement = candidates[0].requirement

    lexical_weight = candidates[0].lexical_weight

    if any(
        candidate.requirement != requirement
        for candidate in candidates
    ):
        raise ValueError(
            "Candidates must belong to the same requirement"
        )

    if any(
        candidate.lexical_weight != lexical_weight
        for candidate in candidates
    ):
        raise ValueError(
            "Candidates must use the same lexical weight"
        )

    ranked_candidates = sorted(
        candidates,
        key=lambda candidate: (
            -candidate.hybrid_score,
            candidate.offer.product.retailer.strip().lower(),
            candidate.offer.product.product_id,
            candidate.offer.location.location_id,
            candidate.offer.item_id or "",
        ),
    )

    return tuple(ranked_candidates)


def evaluate_hybrid_product_relevance(
    semantic_result: SemanticProductRelevanceResult,
    *,
    lexical_weight: float = 0.3,
) -> HybridProductRelevanceResult:

    hybrid_candidates = score_hybrid_candidates(
        semantic_result,
        lexical_weight=lexical_weight,
    )

    ranked_candidates = rank_hybrid_candidates(
        hybrid_candidates
    )

    return HybridProductRelevanceResult(
        semantic_result=semantic_result,
        lexical_weight=lexical_weight,
        ranked_candidates=ranked_candidates,
    )