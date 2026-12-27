from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from backend.domain.basket_cost_calculator import (
    BasketRequirement,
)

from backend.domain.ingredient_product_search import (
    IngredientSearchQuery,
    IngredientProductSearchResult,
)

from backend.domain.ingredient_product_filter import (
    filter_product_candidates,
)

from backend.domain.product_relevance_scorer import (
    score_product_candidates,
)

from backend.domain.semantic_product_relevance import (
    SemanticProductCandidate,
    SemanticProductRelevanceResult,
)

from backend.domain.hybrid_product_relevance import (
    normalize_semantic_score,
    calculate_hybrid_relevance,
    HybridProductCandidate,
    score_hybrid_candidates,
    rank_hybrid_candidates,
    HybridProductRelevanceResult,
    evaluate_hybrid_product_relevance,
)

from backend.integrations.retailers.models import (
    RetailerLocation,
    RetailerProduct,
    RetailerOffer,
)


# ============================================================
# Fixtures and helpers
# ============================================================


@pytest.fixture
def location():

    return RetailerLocation(
        retailer="kroger",
        location_id="100",
        name="Test Store",
        postal_code="87111",
    )


@pytest.fixture
def requirement():

    return BasketRequirement(
        ingredient_id=5,
        quantity=Decimal("1500"),
        unit="milliliter",
    )


@pytest.fixture
def query():

    return IngredientSearchQuery(
        ingredient_id=5,
        ingredient_name="Lactose-free 2% Milk",
    )


def make_offer(
    location,
    product_id,
    name,
    *,
    price="3.69",
    retailer="kroger",
    item_id=None,
):

    return RetailerOffer(
        product=RetailerProduct(
            retailer=retailer,
            product_id=product_id,
            name=name,
            package_size="1 L",
        ),
        location=location,
        regular_price=Decimal(price),
        promotional_price=None,
        currency="USD",
        in_stock=True,
        item_id=item_id,
        observed_at=datetime.now(timezone.utc),
    )


@pytest.fixture
def offers(location):

    return (
        make_offer(
            location,
            "300",
            "Chocolate Milk",
        ),
        make_offer(
            location,
            "200",
            "Lactose Free Whole Milk",
        ),
        make_offer(
            location,
            "100",
            "Kroger Lactose Free 2% Milk",
        ),
    )


@pytest.fixture
def filter_result(
    location,
    requirement,
    query,
    offers,
):

    search_result = IngredientProductSearchResult(
        query=query,
        location=location,
        offers=offers,
    )

    return filter_product_candidates(
        search_result=search_result,
        requirement=requirement,
    )


@pytest.fixture
def semantic_result(filter_result):

    lexical_candidates = score_product_candidates(
        filter_result
    )

    semantic_scores = {
        "300": 0.2,
        "200": 0.6,
        "100": 0.8,
    }

    semantic_candidates = tuple(
        SemanticProductCandidate(
            lexical_candidate=candidate,
            semantic_score=semantic_scores[
                candidate.offer.product.product_id
            ],
        )
        for candidate in lexical_candidates
    )

    return SemanticProductRelevanceResult(
        filter_result=filter_result,
        scored_candidates=semantic_candidates,
        provider_name="test",
        model_name="test-embedding-model",
    )


@pytest.fixture
def semantic_candidate(semantic_result):

    return semantic_result.scored_candidates[-1]


@pytest.fixture
def hybrid_candidates(semantic_result):

    return score_hybrid_candidates(
        semantic_result
    )


@pytest.fixture
def hybrid_result(semantic_result):

    return evaluate_hybrid_product_relevance(
        semantic_result
    )


@pytest.fixture
def empty_semantic_result(
    location,
    requirement,
    query,
):

    search_result = IngredientProductSearchResult(
        query=query,
        location=location,
        offers=(),
    )

    filtered = filter_product_candidates(
        search_result=search_result,
        requirement=requirement,
    )

    return SemanticProductRelevanceResult(
        filter_result=filtered,
        scored_candidates=(),
        provider_name="test",
        model_name="test-embedding-model",
    )


def product_ids(candidates):

    return [
        candidate.offer.product.product_id
        for candidate in candidates
    ]


# ============================================================
# Semantic score normalization
# ============================================================


@pytest.mark.parametrize(
    ("semantic_score", "expected"),
    [
        (-1.0, 0.0),
        (-0.75, 0.125),
        (-0.5, 0.25),
        (0.0, 0.5),
        (0.25, 0.625),
        (0.5, 0.75),
        (0.75, 0.875),
        (1.0, 1.0),
    ],
)
def test_normalize_semantic_score(
    semantic_score,
    expected,
):

    assert normalize_semantic_score(
        semantic_score
    ) == pytest.approx(expected)


@pytest.mark.parametrize(
    "score",
    [
        -1.01,
        -2.0,
        1.01,
        2.0,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_semantic_normalization(score):

    with pytest.raises(ValueError):

        normalize_semantic_score(score)


def test_normalization_preserves_score_order():

    scores = (
        -1.0,
        -0.5,
        0.0,
        0.5,
        1.0,
    )

    normalized = tuple(
        normalize_semantic_score(score)
        for score in scores
    )

    assert normalized == tuple(
        sorted(normalized)
    )


# ============================================================
# Hybrid relevance calculation
# ============================================================


@pytest.mark.parametrize(
    (
        "lexical_score",
        "semantic_score",
        "lexical_weight",
        "expected",
    ),
    [
        (1.0, 1.0, 0.3, 1.0),
        (0.0, -1.0, 0.3, 0.0),
        (0.75, 0.8, 0.3, 0.855),
        (1.0, 0.8, 0.3, 0.93),
        (0.75, 0.6, 0.3, 0.785),
        (0.25, 0.2, 0.3, 0.495),
        (0.0, 0.0, 0.3, 0.35),
        (0.0, 1.0, 0.3, 0.7),
        (1.0, -1.0, 0.3, 0.3),
        (0.8, 0.4, 1.0, 0.8),
        (0.8, 0.4, 0.0, 0.7),
        (0.8, 0.4, 0.5, 0.75),
        (0.2, -0.6, 0.5, 0.2),
    ],
)
def test_calculate_hybrid_relevance(
    lexical_score,
    semantic_score,
    lexical_weight,
    expected,
):

    result = calculate_hybrid_relevance(
        lexical_score=lexical_score,
        semantic_score=semantic_score,
        lexical_weight=lexical_weight,
    )

    assert result == pytest.approx(expected)


def test_default_lexical_weight():

    result = calculate_hybrid_relevance(
        lexical_score=0.75,
        semantic_score=0.8,
    )

    assert result == pytest.approx(0.855)


def test_lexical_only():

    result = calculate_hybrid_relevance(
        lexical_score=0.75,
        semantic_score=-1.0,
        lexical_weight=1.0,
    )

    assert result == pytest.approx(0.75)


def test_semantic_only():

    result = calculate_hybrid_relevance(
        lexical_score=0.0,
        semantic_score=0.8,
        lexical_weight=0.0,
    )

    assert result == pytest.approx(0.9)


@pytest.mark.parametrize(
    "lexical_score",
    [
        -0.01,
        -1.0,
        1.01,
        2.0,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_lexical_score(lexical_score):

    with pytest.raises(ValueError):

        calculate_hybrid_relevance(
            lexical_score=lexical_score,
            semantic_score=0.8,
        )


@pytest.mark.parametrize(
    "semantic_score",
    [
        -1.01,
        1.01,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_hybrid_semantic_score(
    semantic_score,
):

    with pytest.raises(ValueError):

        calculate_hybrid_relevance(
            lexical_score=0.8,
            semantic_score=semantic_score,
        )


@pytest.mark.parametrize(
    "lexical_weight",
    [
        -0.01,
        -1.0,
        1.01,
        2.0,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_lexical_weight(
    lexical_weight,
):

    with pytest.raises(ValueError):

        calculate_hybrid_relevance(
            lexical_score=0.8,
            semantic_score=0.7,
            lexical_weight=lexical_weight,
        )


@pytest.mark.parametrize(
    "lexical_weight",
    [
        0.0,
        0.1,
        0.3,
        0.5,
        0.7,
        0.9,
        1.0,
    ],
)
def test_hybrid_score_remains_in_valid_range(
    lexical_weight,
):

    for lexical_score in (0.0, 0.5, 1.0):

        for semantic_score in (-1.0, 0.0, 1.0):

            result = calculate_hybrid_relevance(
                lexical_score=lexical_score,
                semantic_score=semantic_score,
                lexical_weight=lexical_weight,
            )

            assert 0.0 <= result <= 1.0


# ============================================================
# HybridProductCandidate
# ============================================================


def test_create_hybrid_product_candidate(
    semantic_candidate,
):

    candidate = HybridProductCandidate(
        semantic_candidate=semantic_candidate,
    )

    assert candidate.semantic_candidate is (
        semantic_candidate
    )

    assert candidate.lexical_weight == 0.3

    assert candidate.hybrid_score == pytest.approx(
        0.93
    )


def test_candidate_requirement_property(
    semantic_candidate,
):

    candidate = HybridProductCandidate(
        semantic_candidate=semantic_candidate,
    )

    assert candidate.requirement == (
        semantic_candidate.requirement
    )


def test_candidate_offer_property(
    semantic_candidate,
):

    candidate = HybridProductCandidate(
        semantic_candidate=semantic_candidate,
    )

    assert candidate.offer is semantic_candidate.offer


def test_candidate_lexical_score_property(
    semantic_candidate,
):

    candidate = HybridProductCandidate(
        semantic_candidate=semantic_candidate,
    )

    assert candidate.lexical_score == (
        semantic_candidate.lexical_score
    )


def test_candidate_semantic_score_property(
    semantic_candidate,
):

    candidate = HybridProductCandidate(
        semantic_candidate=semantic_candidate,
    )

    assert candidate.semantic_score == (
        semantic_candidate.semantic_score
    )


@pytest.mark.parametrize(
    ("weight", "expected"),
    [
        (0.0, 0.9),
        (0.3, 0.93),
        (0.5, 0.95),
        (1.0, 1.0),
    ],
)
def test_candidate_custom_weight(
    semantic_candidate,
    weight,
    expected,
):

    candidate = HybridProductCandidate(
        semantic_candidate=semantic_candidate,
        lexical_weight=weight,
    )

    assert candidate.hybrid_score == pytest.approx(
        expected
    )


def test_candidate_is_immutable(
    semantic_candidate,
):

    candidate = HybridProductCandidate(
        semantic_candidate=semantic_candidate,
    )

    with pytest.raises(FrozenInstanceError):

        candidate.lexical_weight = 0.5


def test_hybrid_score_is_immutable(
    semantic_candidate,
):

    candidate = HybridProductCandidate(
        semantic_candidate=semantic_candidate,
    )

    with pytest.raises(FrozenInstanceError):

        candidate.hybrid_score = 0.1


def test_hybrid_score_cannot_be_supplied(
    semantic_candidate,
):

    with pytest.raises(TypeError):

        HybridProductCandidate(
            semantic_candidate=semantic_candidate,
            hybrid_score=0.99,
        )


def test_score_recalculated_when_weight_changes(
    semantic_candidate,
):

    original = HybridProductCandidate(
        semantic_candidate=semantic_candidate,
        lexical_weight=0.3,
    )

    updated = replace(
        original,
        lexical_weight=1.0,
    )

    assert original.hybrid_score == pytest.approx(
        0.93
    )

    assert updated.hybrid_score == pytest.approx(
        1.0
    )


@pytest.mark.parametrize(
    "weight",
    [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_candidate_rejects_invalid_weight(
    semantic_candidate,
    weight,
):

    with pytest.raises(ValueError):

        HybridProductCandidate(
            semantic_candidate=semantic_candidate,
            lexical_weight=weight,
        )


# ============================================================
# score_hybrid_candidates
# ============================================================


def test_score_multiple_candidates(
    semantic_result,
):

    candidates = score_hybrid_candidates(
        semantic_result
    )

    assert len(candidates) == 3

    assert [
        candidate.hybrid_score
        for candidate in candidates
    ] == pytest.approx(
        [0.495, 0.785, 0.93]
    )


def test_score_preserves_candidate_order(
    semantic_result,
):

    candidates = score_hybrid_candidates(
        semantic_result
    )

    assert product_ids(candidates) == [
        "300",
        "200",
        "100",
    ]


def test_score_preserves_semantic_candidates(
    semantic_result,
):

    candidates = score_hybrid_candidates(
        semantic_result
    )

    for original, scored in zip(
        semantic_result.scored_candidates,
        candidates,
        strict=True,
    ):

        assert scored.semantic_candidate is original


def test_score_preserves_original_scores(
    semantic_result,
):

    candidates = score_hybrid_candidates(
        semantic_result
    )

    for original, scored in zip(
        semantic_result.scored_candidates,
        candidates,
        strict=True,
    ):

        assert scored.lexical_score == (
            original.lexical_score
        )

        assert scored.semantic_score == (
            original.semantic_score
        )


def test_score_preserves_requirement(
    semantic_result,
    requirement,
):

    candidates = score_hybrid_candidates(
        semantic_result
    )

    assert all(
        candidate.requirement == requirement
        for candidate in candidates
    )


@pytest.mark.parametrize(
    "weight",
    [0.0, 0.3, 0.5, 1.0],
)
def test_score_applies_requested_weight(
    semantic_result,
    weight,
):

    candidates = score_hybrid_candidates(
        semantic_result,
        lexical_weight=weight,
    )

    assert all(
        candidate.lexical_weight == weight
        for candidate in candidates
    )


def test_score_returns_tuple(
    semantic_result,
):

    candidates = score_hybrid_candidates(
        semantic_result
    )

    assert isinstance(candidates, tuple)


def test_score_empty_candidates(
    empty_semantic_result,
):

    candidates = score_hybrid_candidates(
        empty_semantic_result
    )

    assert candidates == ()


@pytest.mark.parametrize(
    "weight",
    [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_score_rejects_invalid_weight(
    semantic_result,
    weight,
):

    with pytest.raises(ValueError):

        score_hybrid_candidates(
            semantic_result,
            lexical_weight=weight,
        )


def test_empty_candidates_still_validate_weight(
    empty_semantic_result,
):

    with pytest.raises(ValueError):

        score_hybrid_candidates(
            empty_semantic_result,
            lexical_weight=1.5,
        )


# ============================================================
# rank_hybrid_candidates
# ============================================================


def test_rank_candidates_by_hybrid_score(
    hybrid_candidates,
):

    ranked = rank_hybrid_candidates(
        hybrid_candidates
    )

    assert product_ids(ranked) == [
        "100",
        "200",
        "300",
    ]


def test_rank_scores_in_descending_order(
    hybrid_candidates,
):

    ranked = rank_hybrid_candidates(
        hybrid_candidates
    )

    scores = [
        candidate.hybrid_score
        for candidate in ranked
    ]

    assert scores == sorted(
        scores,
        reverse=True,
    )


def test_rank_does_not_modify_original_candidates(
    hybrid_candidates,
):

    original_order = product_ids(
        hybrid_candidates
    )

    rank_hybrid_candidates(
        hybrid_candidates
    )

    assert product_ids(
        hybrid_candidates
    ) == original_order


def test_rank_preserves_all_candidates(
    hybrid_candidates,
):

    ranked = rank_hybrid_candidates(
        hybrid_candidates
    )

    assert len(ranked) == len(
        hybrid_candidates
    )

    assert all(
        candidate in ranked
        for candidate in hybrid_candidates
    )


def test_rank_empty_candidates():

    assert rank_hybrid_candidates(()) == ()


def test_rank_single_candidate(
    hybrid_candidates,
):

    candidate = hybrid_candidates[0]

    assert rank_hybrid_candidates(
        (candidate,)
    ) == (candidate,)


def test_rank_returns_tuple(
    hybrid_candidates,
):

    ranked = rank_hybrid_candidates(
        hybrid_candidates
    )

    assert isinstance(ranked, tuple)


@pytest.mark.parametrize(
    "field",
    [
        "ingredient_id",
        "quantity",
        "unit",
    ],
)
def test_rank_rejects_different_requirements(
    hybrid_candidates,
    field,
):

    original = hybrid_candidates[0]

    changes = {
        "ingredient_id": 999,
        "quantity": Decimal("2000"),
        "unit": "liter",
    }

    different_requirement = replace(
        original.requirement,
        **{field: changes[field]},
    )

    changed_lexical = replace(
        original.semantic_candidate.lexical_candidate,
        requirement=different_requirement,
    )

    changed_semantic = replace(
        original.semantic_candidate,
        lexical_candidate=changed_lexical,
    )

    changed_hybrid = replace(
        original,
        semantic_candidate=changed_semantic,
    )

    with pytest.raises(ValueError):

        rank_hybrid_candidates(
            (
                original,
                changed_hybrid,
            )
        )


def test_rank_rejects_different_weights(
    hybrid_candidates,
):

    first = hybrid_candidates[0]

    second = replace(
        hybrid_candidates[1],
        lexical_weight=0.8,
    )

    with pytest.raises(ValueError):

        rank_hybrid_candidates(
            (first, second)
        )


# ============================================================
# Deterministic tie-breakers
# ============================================================


def make_tied_candidate(
    original,
    *,
    retailer="kroger",
    product_id="100",
    location_id="100",
    item_id=None,
    price="3.69",
):

    location = replace(
        original.offer.location,
        retailer=retailer,
        location_id=location_id,
    )

    product = replace(
        original.offer.product,
        retailer=retailer,
        product_id=product_id,
    )

    offer = replace(
        original.offer,
        product=product,
        location=location,
        regular_price=Decimal(price),
        item_id=item_id,
    )

    lexical_candidate = replace(
        original.semantic_candidate.lexical_candidate,
        offer=offer,
    )

    semantic_candidate = replace(
        original.semantic_candidate,
        lexical_candidate=lexical_candidate,
    )

    return HybridProductCandidate(
        semantic_candidate=semantic_candidate,
        lexical_weight=original.lexical_weight,
    )


def test_product_id_tie_breaker(
    hybrid_candidates,
):

    original = hybrid_candidates[0]

    first = make_tied_candidate(
        original,
        product_id="200",
    )

    second = make_tied_candidate(
        original,
        product_id="100",
    )

    ranked = rank_hybrid_candidates(
        (first, second)
    )

    assert product_ids(ranked) == [
        "100",
        "200",
    ]


def test_retailer_tie_breaker(
    hybrid_candidates,
):

    original = hybrid_candidates[0]

    first = make_tied_candidate(
        original,
        retailer="walmart",
    )

    second = make_tied_candidate(
        original,
        retailer="kroger",
    )

    ranked = rank_hybrid_candidates(
        (first, second)
    )

    assert ranked == (
        second,
        first,
    )


def test_retailer_normalization_in_tie_breaker(
    hybrid_candidates,
):

    original = hybrid_candidates[0]

    first = make_tied_candidate(
        original,
        retailer="  WALMART  ",
    )

    second = make_tied_candidate(
        original,
        retailer="KROGER",
    )

    ranked = rank_hybrid_candidates(
        (first, second)
    )

    assert ranked == (
        second,
        first,
    )


def test_location_id_tie_breaker(
    hybrid_candidates,
):

    original = hybrid_candidates[0]

    first = make_tied_candidate(
        original,
        location_id="200",
    )

    second = make_tied_candidate(
        original,
        location_id="100",
    )

    ranked = rank_hybrid_candidates(
        (first, second)
    )

    assert ranked == (
        second,
        first,
    )


def test_item_id_tie_breaker(
    hybrid_candidates,
):

    original = hybrid_candidates[0]

    first = make_tied_candidate(
        original,
        item_id="200",
    )

    second = make_tied_candidate(
        original,
        item_id="100",
    )

    ranked = rank_hybrid_candidates(
        (first, second)
    )

    assert ranked == (
        second,
        first,
    )


def test_missing_item_id_tie_breaker(
    hybrid_candidates,
):

    original = hybrid_candidates[0]

    first = make_tied_candidate(
        original,
        item_id="100",
    )

    second = make_tied_candidate(
        original,
        item_id=None,
    )

    ranked = rank_hybrid_candidates(
        (first, second)
    )

    assert ranked == (
        second,
        first,
    )


def test_price_does_not_determine_relevance_ranking(
    hybrid_candidates,
):

    original = hybrid_candidates[0]

    cheap = make_tied_candidate(
        original,
        product_id="200",
        price="1.00",
    )

    expensive = make_tied_candidate(
        original,
        product_id="100",
        price="10.00",
    )

    ranked = rank_hybrid_candidates(
        (cheap, expensive)
    )

    assert ranked == (
        expensive,
        cheap,
    )


def test_deterministic_ranking(
    hybrid_candidates,
):

    original = rank_hybrid_candidates(
        hybrid_candidates
    )

    reversed_input = rank_hybrid_candidates(
        tuple(reversed(hybrid_candidates))
    )

    assert original == reversed_input


# ============================================================
# HybridProductRelevanceResult
# ============================================================


def test_create_hybrid_relevance_result(
    semantic_result,
    hybrid_candidates,
):

    ranked = rank_hybrid_candidates(
        hybrid_candidates
    )

    result = HybridProductRelevanceResult(
        semantic_result=semantic_result,
        lexical_weight=0.3,
        ranked_candidates=ranked,
    )

    assert result.semantic_result is (
        semantic_result
    )

    assert result.ranked_candidates == ranked

    assert result.lexical_weight == 0.3


def test_best_candidate(
    hybrid_result,
):

    assert hybrid_result.best_candidate is (
        hybrid_result.ranked_candidates[0]
    )

    assert (
        hybrid_result.best_candidate
        .offer.product.product_id
    ) == "100"


def test_empty_result_has_no_best_candidate(
    empty_semantic_result,
):

    result = HybridProductRelevanceResult(
        semantic_result=empty_semantic_result,
        lexical_weight=0.3,
        ranked_candidates=(),
    )

    assert result.best_candidate is None


def test_result_is_immutable(
    hybrid_result,
):

    with pytest.raises(FrozenInstanceError):

        hybrid_result.lexical_weight = 0.9


def test_result_candidates_are_tuple(
    hybrid_result,
):

    assert isinstance(
        hybrid_result.ranked_candidates,
        tuple,
    )


def test_result_rejects_missing_candidate(
    hybrid_result,
):

    with pytest.raises(ValueError):

        replace(
            hybrid_result,
            ranked_candidates=(
                hybrid_result.ranked_candidates[:-1]
            ),
        )


def test_result_rejects_additional_candidate(
    hybrid_result,
):

    candidates = hybrid_result.ranked_candidates

    with pytest.raises(ValueError):

        replace(
            hybrid_result,
            ranked_candidates=(
                candidates + (candidates[0],)
            ),
        )


def test_result_rejects_duplicate_candidate(
    hybrid_result,
):

    candidates = hybrid_result.ranked_candidates

    with pytest.raises(ValueError):

        replace(
            hybrid_result,
            ranked_candidates=(
                candidates[0],
                candidates[0],
                candidates[2],
            ),
        )


def test_result_rejects_incorrect_ranking(
    hybrid_result,
):

    with pytest.raises(ValueError):

        replace(
            hybrid_result,
            ranked_candidates=tuple(
                reversed(
                    hybrid_result.ranked_candidates
                )
            ),
        )


def test_result_rejects_inconsistent_weights(
    hybrid_result,
):

    with pytest.raises(ValueError):

        replace(
            hybrid_result,
            lexical_weight=0.9,
        )


def test_result_rejects_changed_semantic_score(
    hybrid_result,
):

    candidates = hybrid_result.ranked_candidates

    changed_semantic = replace(
        candidates[0].semantic_candidate,
        semantic_score=-0.5,
    )

    changed_candidate = replace(
        candidates[0],
        semantic_candidate=changed_semantic,
    )

    with pytest.raises(ValueError):

        replace(
            hybrid_result,
            ranked_candidates=(
                changed_candidate,
                *candidates[1:],
            ),
        )


@pytest.mark.parametrize(
    "weight",
    [
        -0.1,
        1.1,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_result_rejects_invalid_weight(
    empty_semantic_result,
    weight,
):

    with pytest.raises(ValueError):

        HybridProductRelevanceResult(
            semantic_result=empty_semantic_result,
            lexical_weight=weight,
            ranked_candidates=(),
        )


# ============================================================
# evaluate_hybrid_product_relevance
# ============================================================


def test_evaluate_hybrid_product_relevance(
    semantic_result,
):

    result = evaluate_hybrid_product_relevance(
        semantic_result
    )

    assert isinstance(
        result,
        HybridProductRelevanceResult,
    )

    assert result.lexical_weight == 0.3

    assert product_ids(
        result.ranked_candidates
    ) == [
        "100",
        "200",
        "300",
    ]

    assert [
        candidate.hybrid_score
        for candidate in result.ranked_candidates
    ] == pytest.approx(
        [0.93, 0.785, 0.495]
    )


@pytest.mark.parametrize(
    ("weight", "expected_scores"),
    [
        (0.0, [0.9, 0.8, 0.6]),
        (0.3, [0.93, 0.785, 0.495]),
        (0.5, [0.95, 0.775, 0.425]),
        (1.0, [1.0, 0.75, 0.25]),
    ],
)
def test_evaluate_custom_weights(
    semantic_result,
    weight,
    expected_scores,
):

    result = evaluate_hybrid_product_relevance(
        semantic_result,
        lexical_weight=weight,
    )

    assert result.lexical_weight == weight

    assert [
        candidate.hybrid_score
        for candidate in result.ranked_candidates
    ] == pytest.approx(
        expected_scores
    )


def test_evaluate_preserves_semantic_result(
    semantic_result,
):

    result = evaluate_hybrid_product_relevance(
        semantic_result
    )

    assert result.semantic_result is (
        semantic_result
    )


def test_evaluate_preserves_provider_information(
    semantic_result,
):

    result = evaluate_hybrid_product_relevance(
        semantic_result
    )

    assert (
        result.semantic_result.provider_name
    ) == "test"

    assert (
        result.semantic_result.model_name
    ) == "test-embedding-model"


def test_evaluate_preserves_filter_result(
    semantic_result,
):

    result = evaluate_hybrid_product_relevance(
        semantic_result
    )

    assert (
        result.semantic_result.filter_result
        is semantic_result.filter_result
    )


def test_evaluate_empty_result(
    empty_semantic_result,
):

    result = evaluate_hybrid_product_relevance(
        empty_semantic_result
    )

    assert result.ranked_candidates == ()

    assert result.best_candidate is None


def test_evaluate_invalid_weight(
    semantic_result,
):

    with pytest.raises(ValueError):

        evaluate_hybrid_product_relevance(
            semantic_result,
            lexical_weight=1.5,
        )


def test_weight_can_change_highest_ranked_product(
    semantic_result,
):

    revised_candidates = tuple(
        replace(
            candidate,
            semantic_score={
                "300": 0.1,
                "200": 0.95,
                "100": 0.6,
            }[
                candidate.offer.product.product_id
            ],
        )
        for candidate in semantic_result.scored_candidates
    )

    revised_result = replace(
        semantic_result,
        scored_candidates=revised_candidates,
    )

    lexical_only = (
        evaluate_hybrid_product_relevance(
            revised_result,
            lexical_weight=1.0,
        )
    )

    semantic_only = (
        evaluate_hybrid_product_relevance(
            revised_result,
            lexical_weight=0.0,
        )
    )

    assert (
        lexical_only.best_candidate
        .offer.product.product_id
    ) == "100"

    assert (
        semantic_only.best_candidate
        .offer.product.product_id
    ) == "200"


def test_evaluate_excluded_offers_are_not_ranked(
    location,
    requirement,
    query,
    offers,
):

    excluded_offer = replace(
        make_offer(
            location,
            "999",
            "Lactose Free 2% Milk",
        ),
        in_stock=False,
    )

    search_result = IngredientProductSearchResult(
        query=query,
        location=location,
        offers=(
            *offers,
            excluded_offer,
        ),
    )

    filtered = filter_product_candidates(
        search_result=search_result,
        requirement=requirement,
    )

    lexical_candidates = score_product_candidates(
        filtered
    )

    semantic_candidates = tuple(
        SemanticProductCandidate(
            lexical_candidate=candidate,
            semantic_score=0.8,
        )
        for candidate in lexical_candidates
    )

    semantic_result = SemanticProductRelevanceResult(
        filter_result=filtered,
        scored_candidates=semantic_candidates,
        provider_name="test",
        model_name="test-embedding-model",
    )

    result = evaluate_hybrid_product_relevance(
        semantic_result
    )

    assert len(result.ranked_candidates) == 3

    assert "999" not in product_ids(
        result.ranked_candidates
    )

    assert len(
        result.semantic_result
        .filter_result.excluded_candidates
    ) == 1


def test_complete_hybrid_relevance_workflow(
    location,
    requirement,
    query,
):

    offers = (
        make_offer(
            location,
            "300",
            "French Vanilla Coffee Creamer",
            price="1.99",
        ),
        make_offer(
            location,
            "200",
            "Lactose Free Whole Milk",
            price="3.19",
        ),
        make_offer(
            location,
            "100",
            "Kroger Lactose Free 2% Milk",
            price="3.29",
        ),
    )

    search_result = IngredientProductSearchResult(
        query=query,
        location=location,
        offers=offers,
    )

    filtered = filter_product_candidates(
        search_result=search_result,
        requirement=requirement,
    )

    lexical_candidates = score_product_candidates(
        filtered
    )

    semantic_scores = {
        "100": 0.754133,
        "200": 0.650344,
        "300": 0.339670,
    }

    semantic_candidates = tuple(
        SemanticProductCandidate(
            lexical_candidate=candidate,
            semantic_score=semantic_scores[
                candidate.offer.product.product_id
            ],
        )
        for candidate in lexical_candidates
    )

    semantic_result = SemanticProductRelevanceResult(
        filter_result=filtered,
        scored_candidates=semantic_candidates,
        provider_name="test",
        model_name="test-embedding-model",
    )

    result = evaluate_hybrid_product_relevance(
        semantic_result,
        lexical_weight=0.3,
    )

    assert product_ids(
        result.ranked_candidates
    ) == [
        "100",
        "200",
        "300",
    ]

    assert result.best_candidate is not None

    assert (
        result.best_candidate.hybrid_score
    ) == pytest.approx(
        0.91394655
    )

    assert (
        result.best_candidate.requirement
        == requirement
    )

    assert (
        result.best_candidate.offer.regular_price
        == Decimal("3.29")
    )

    assert (
        result.ranked_candidates[-1].hybrid_score
    ) == pytest.approx(
        0.4688845
    )