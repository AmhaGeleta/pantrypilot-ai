import re

from dataclasses import dataclass

from math import isfinite

from backend.integrations.retailers.models import (
    RetailerOffer,
)

from backend.domain.basket_cost_calculator import (
    BasketRequirement,
)

from backend.domain.ingredient_product_filter import (
    ProductCandidateFilterResult,
)

@dataclass(frozen=True, slots=True)
class ScoredProductCandidate:
    requirement: BasketRequirement
    offer: RetailerOffer
    lexical_score: float

    def __post_init__(self):

        if (
            not isfinite(self.lexical_score)
            or not 0 <= self.lexical_score <= 1
        ):
            raise ValueError(
                "Lexical score must be finite and between 0 and 1"
            )

def tokenize_product_text(
    text: str,
) -> frozenset[str]:

    normalized_text = text.casefold()

    normalized_text = re.sub(
        r"(?<=\d)\s+%",
        "%",
        normalized_text,
    )

    tokens = re.findall(
        r"\d+(?:\.\d+)?%|[^\W_]+",
        normalized_text,
    )

    return frozenset(tokens)


def calculate_lexical_relevance(
    ingredient_name: str,
    product_name: str,
) -> float:

    ingredient_tokens = tokenize_product_text(
        ingredient_name,
    )

    product_tokens = tokenize_product_text(
        product_name,
    )

    if not ingredient_tokens:
        raise ValueError(
            "Ingredient name must contain searchable tokens"
        )

    matching_tokens = (
        ingredient_tokens & product_tokens
    )

    return (
        len(matching_tokens)
        / len(ingredient_tokens)
    )


def score_product_candidates(
    filter_result: ProductCandidateFilterResult,
) -> tuple[ScoredProductCandidate, ...]:

    requirement = filter_result.requirement

    query = filter_result.search_result.query

    if requirement.ingredient_id != query.ingredient_id:
        raise ValueError(
            "Search result and requirement ingredient IDs must match"
        )

    scored_candidates: list[ScoredProductCandidate] = []

    for offer in filter_result.eligible_offers:

        lexical_score = calculate_lexical_relevance(
            ingredient_name=query.ingredient_name,
            product_name=offer.product.name,
        )

        scored_candidates.append(
            ScoredProductCandidate(
                requirement=requirement,
                offer=offer,
                lexical_score=lexical_score,
            )
        )

    return tuple(scored_candidates)


def rank_product_candidates(
    candidates: tuple[ScoredProductCandidate, ...],
) -> tuple[ScoredProductCandidate, ...]:

    if not candidates:
        return ()

    requirement = candidates[0].requirement

    if any(
        candidate.requirement != requirement
        for candidate in candidates
    ):
        raise ValueError(
            "Candidates must belong to the same requirement"
        )

    ranked_candidates = sorted(
        candidates,
        key=lambda candidate: (
            -candidate.lexical_score,
            candidate.offer.product.retailer.strip().lower(),
            candidate.offer.product.product_id,
            candidate.offer.location.location_id,
            candidate.offer.item_id or "",
        ),
    )

    return tuple(ranked_candidates)