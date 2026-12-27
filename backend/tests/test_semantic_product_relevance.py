from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timezone
from decimal import Decimal
from math import sqrt
from unittest.mock import Mock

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

from backend.integrations.embeddings.base import (
    EmbeddingProvider,
    EmbeddingProviderError,
)

from backend.integrations.retailers.models import (
    RetailerLocation,
    RetailerProduct,
    RetailerOffer,
)

from backend.services.semantic_product_relevance import (
    SemanticProductRelevanceService,
)


# ==================================================
# FIXTURES
# ==================================================


@pytest.fixture
def requirement():

    return BasketRequirement(
        ingredient_id=5,
        quantity=Decimal("1500"),
        unit="milliliter",
    )


@pytest.fixture
def location():

    return RetailerLocation(
        retailer="kroger",
        location_id="100",
        name="Test Store",
        postal_code="87111",
    )


@pytest.fixture
def make_offer(location):

    def factory(
        product_id,
        name,
        *,
        package_size="1 L",
        regular_price=Decimal("3.69"),
        promotional_price=None,
        in_stock=True,
    ):

        product = RetailerProduct(
            retailer="kroger",
            product_id=product_id,
            name=name,
            package_size=package_size,
        )

        return RetailerOffer(
            product=product,
            location=location,
            regular_price=regular_price,
            promotional_price=promotional_price,
            currency="USD",
            in_stock=in_stock,
            item_id=product_id,
            observed_at=datetime.now(timezone.utc),
        )

    return factory


@pytest.fixture
def filter_result(
    requirement,
    location,
    make_offer,
):

    offers = (
        make_offer(
            "100",
            "Kroger Lactose Free 2% Milk",
        ),
        make_offer(
            "200",
            "Lactose Free Whole Milk",
        ),
        make_offer(
            "300",
            "Chocolate Milk",
        ),
        make_offer(
            "400",
            "Lactose Free Milk Missing Price",
            regular_price=None,
        ),
    )

    search_result = IngredientProductSearchResult(
        query=IngredientSearchQuery(
            ingredient_id=5,
            ingredient_name="Lactose-free 2% Milk",
        ),
        location=location,
        offers=offers,
    )

    return filter_product_candidates(
        search_result=search_result,
        requirement=requirement,
    )


@pytest.fixture
def lexical_candidates(filter_result):

    return score_product_candidates(filter_result)


@pytest.fixture
def embedding_provider():

    provider = Mock(spec=EmbeddingProvider)

    provider.provider_name = "test-provider"
    provider.model_name = "test-embedding-model"

    provider.embed.return_value = (
        (1.0, 0.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (0.0, 1.0),
    )

    return provider


@pytest.fixture
def service(embedding_provider):

    return SemanticProductRelevanceService(
        embedding_provider=embedding_provider,
    )


@pytest.fixture
def result(service, filter_result):

    return service.score(filter_result)


# ==================================================
# SEMANTIC PRODUCT CANDIDATE
# ==================================================


def test_create_semantic_product_candidate(
    lexical_candidates,
):

    candidate = SemanticProductCandidate(
        lexical_candidate=lexical_candidates[0],
        semantic_score=0.85,
    )

    assert candidate.semantic_score == 0.85

    assert (
        candidate.lexical_candidate
        is lexical_candidates[0]
    )


@pytest.mark.parametrize(
    "semantic_score",
    [
        -1.0,
        -0.5,
        0.0,
        0.25,
        0.5,
        0.75,
        1.0,
    ],
)
def test_valid_semantic_scores(
    lexical_candidates,
    semantic_score,
):

    candidate = SemanticProductCandidate(
        lexical_candidate=lexical_candidates[0],
        semantic_score=semantic_score,
    )

    assert candidate.semantic_score == semantic_score


@pytest.mark.parametrize(
    "semantic_score",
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
def test_invalid_semantic_scores(
    lexical_candidates,
    semantic_score,
):

    with pytest.raises(
        ValueError,
        match="Semantic score must be finite",
    ):
        SemanticProductCandidate(
            lexical_candidate=lexical_candidates[0],
            semantic_score=semantic_score,
        )


def test_candidate_requirement_property(
    lexical_candidates,
):

    original = lexical_candidates[0]

    candidate = SemanticProductCandidate(
        lexical_candidate=original,
        semantic_score=0.8,
    )

    assert candidate.requirement is original.requirement


def test_candidate_offer_property(
    lexical_candidates,
):

    original = lexical_candidates[0]

    candidate = SemanticProductCandidate(
        lexical_candidate=original,
        semantic_score=0.8,
    )

    assert candidate.offer is original.offer


def test_candidate_lexical_score_property(
    lexical_candidates,
):

    original = lexical_candidates[0]

    candidate = SemanticProductCandidate(
        lexical_candidate=original,
        semantic_score=0.8,
    )

    assert (
        candidate.lexical_score
        == original.lexical_score
    )


def test_semantic_candidate_is_immutable(
    lexical_candidates,
):

    candidate = SemanticProductCandidate(
        lexical_candidate=lexical_candidates[0],
        semantic_score=0.8,
    )

    with pytest.raises(FrozenInstanceError):
        candidate.semantic_score = 0.9


# ==================================================
# SEMANTIC RELEVANCE RESULT
# ==================================================


def test_create_semantic_relevance_result(result):

    assert isinstance(
        result,
        SemanticProductRelevanceResult,
    )

    assert len(result.scored_candidates) == 3


def test_result_preserves_filter_result(
    result,
    filter_result,
):

    assert result.filter_result is filter_result


def test_result_preserves_excluded_candidates(result):

    assert len(
        result.filter_result.excluded_candidates
    ) == 1


def test_result_provider_information(result):

    assert result.provider_name == "test-provider"

    assert result.model_name == "test-embedding-model"


def test_result_provider_name_normalization(result):

    updated = replace(
        result,
        provider_name="  TEST-PROVIDER  ",
    )

    assert updated.provider_name == "test-provider"


def test_result_model_name_normalization(result):

    updated = replace(
        result,
        model_name="  Test-Model  ",
    )

    assert updated.model_name == "Test-Model"


@pytest.mark.parametrize(
    "provider_name",
    [
        "",
        "   ",
        "\t",
        "\n",
    ],
)
def test_blank_provider_name(
    result,
    provider_name,
):

    with pytest.raises(
        ValueError,
        match="Embedding provider name cannot be blank",
    ):
        replace(
            result,
            provider_name=provider_name,
        )


@pytest.mark.parametrize(
    "model_name",
    [
        "",
        "   ",
        "\t",
        "\n",
    ],
)
def test_blank_model_name(
    result,
    model_name,
):

    with pytest.raises(
        ValueError,
        match="Embedding model name cannot be blank",
    ):
        replace(
            result,
            model_name=model_name,
        )


def test_result_is_immutable(result):

    with pytest.raises(FrozenInstanceError):
        result.model_name = "different-model"


def test_result_candidates_are_tuple(result):

    assert isinstance(
        result.scored_candidates,
        tuple,
    )


def test_result_rejects_missing_candidate(result):

    with pytest.raises(
        ValueError,
        match="Semantic candidates must match eligible offers",
    ):
        replace(
            result,
            scored_candidates=result.scored_candidates[:-1],
        )


def test_result_rejects_additional_candidate(result):

    candidates = result.scored_candidates

    with pytest.raises(
        ValueError,
        match="Semantic candidates must match eligible offers",
    ):
        replace(
            result,
            scored_candidates=(
                *candidates,
                candidates[0],
            ),
        )


def test_result_rejects_incorrect_candidate_order(
    result,
):

    with pytest.raises(
        ValueError,
        match="Semantic candidates must match eligible offers",
    ):
        replace(
            result,
            scored_candidates=tuple(
                reversed(result.scored_candidates)
            ),
        )


def test_result_rejects_wrong_candidate_requirement(
    result,
):

    candidate = result.scored_candidates[0]

    wrong_requirement = replace(
        candidate.requirement,
        ingredient_id=99,
    )

    wrong_lexical_candidate = replace(
        candidate.lexical_candidate,
        requirement=wrong_requirement,
    )

    wrong_candidate = replace(
        candidate,
        lexical_candidate=wrong_lexical_candidate,
    )

    with pytest.raises(
        ValueError,
        match="Semantic candidates must belong to the same requirement",
    ):
        replace(
            result,
            scored_candidates=(
                wrong_candidate,
                *result.scored_candidates[1:],
            ),
        )


def test_result_rejects_different_required_quantity(
    result,
):

    candidate = result.scored_candidates[0]

    wrong_requirement = replace(
        candidate.requirement,
        quantity=Decimal("500"),
    )

    wrong_candidate = replace(
        candidate,
        lexical_candidate=replace(
            candidate.lexical_candidate,
            requirement=wrong_requirement,
        ),
    )

    with pytest.raises(ValueError):
        replace(
            result,
            scored_candidates=(
                wrong_candidate,
                *result.scored_candidates[1:],
            ),
        )


def test_result_rejects_search_requirement_mismatch(
    result,
):

    wrong_requirement = replace(
        result.filter_result.requirement,
        ingredient_id=99,
    )

    wrong_filter_result = replace(
        result.filter_result,
        requirement=wrong_requirement,
    )

    with pytest.raises(
        ValueError,
        match="Search result and requirement ingredient IDs",
    ):
        replace(
            result,
            filter_result=wrong_filter_result,
        )


# ==================================================
# SERVICE CONSTRUCTION
# ==================================================


def test_service_dependency(
    service,
    embedding_provider,
):

    assert (
        service.embedding_provider
        is embedding_provider
    )


def test_service_initialization_does_not_embed(
    service,
    embedding_provider,
):

    embedding_provider.embed.assert_not_called()


# ==================================================
# SUCCESSFUL SEMANTIC SCORING
# ==================================================


def test_score_multiple_candidates(
    service,
    filter_result,
):

    result = service.score(filter_result)

    assert len(result.scored_candidates) == 3

    scores = [
        candidate.semantic_score
        for candidate in result.scored_candidates
    ]

    assert scores == pytest.approx(
        [
            1.0,
            1 / sqrt(2),
            0.0,
        ]
    )


def test_embedding_request_contains_ingredient_and_products(
    service,
    filter_result,
    embedding_provider,
):

    service.score(filter_result)

    embedding_provider.embed.assert_called_once_with(
        [
            "Lactose-free 2% Milk",
            "Kroger Lactose Free 2% Milk",
            "Lactose Free Whole Milk",
            "Chocolate Milk",
        ]
    )


def test_original_lexical_scores_preserved(result):

    scores = [
        candidate.lexical_score
        for candidate in result.scored_candidates
    ]

    assert scores == pytest.approx(
        [
            1.0,
            0.75,
            0.25,
        ]
    )


def test_service_preserves_requirements(
    result,
    requirement,
):

    assert all(
        candidate.requirement == requirement
        for candidate in result.scored_candidates
    )


def test_service_preserves_original_offer_order(
    result,
    filter_result,
):

    offers = tuple(
        candidate.offer
        for candidate in result.scored_candidates
    )

    assert offers == filter_result.eligible_offers


def test_excluded_offers_are_not_scored(result):

    product_ids = [
        candidate.offer.product.product_id
        for candidate in result.scored_candidates
    ]

    assert "400" not in product_ids

    assert product_ids == [
        "100",
        "200",
        "300",
    ]


def test_semantic_score_does_not_overwrite_lexical_score(
    result,
):

    candidate = result.scored_candidates[1]

    assert candidate.lexical_score == 0.75

    assert candidate.semantic_score == pytest.approx(
        1 / sqrt(2)
    )


def test_negative_similarity_is_preserved(
    service,
    filter_result,
    embedding_provider,
):

    embedding_provider.embed.return_value = (
        (1.0, 0.0),
        (1.0, 0.0),
        (-1.0, 0.0),
        (0.0, 1.0),
    )

    result = service.score(filter_result)

    assert (
        result.scored_candidates[1].semantic_score
        == -1.0
    )


def test_service_does_not_rank_candidates(
    service,
    filter_result,
    embedding_provider,
):

    embedding_provider.embed.return_value = (
        (1.0, 0.0),
        (0.0, 1.0),
        (-1.0, 0.0),
        (1.0, 0.0),
    )

    result = service.score(filter_result)

    product_ids = [
        candidate.offer.product.product_id
        for candidate in result.scored_candidates
    ]

    assert product_ids == [
        "100",
        "200",
        "300",
    ]

    assert result.scored_candidates[-1].semantic_score == 1.0


# ==================================================
# EMPTY DISCOVERY AND FILTER RESULTS
# ==================================================


def test_no_discovered_offers(
    service,
    filter_result,
    embedding_provider,
):

    search_result = replace(
        filter_result.search_result,
        offers=(),
    )

    empty_filter_result = filter_product_candidates(
        search_result=search_result,
        requirement=filter_result.requirement,
    )

    result = service.score(empty_filter_result)

    assert result.scored_candidates == ()

    embedding_provider.embed.assert_not_called()


def test_all_offers_excluded(
    service,
    filter_result,
    embedding_provider,
):

    excluded_offers = (
        filter_result.search_result.offers[-1],
    )

    search_result = replace(
        filter_result.search_result,
        offers=excluded_offers,
    )

    excluded_filter_result = filter_product_candidates(
        search_result=search_result,
        requirement=filter_result.requirement,
    )

    result = service.score(
        excluded_filter_result
    )

    assert result.scored_candidates == ()

    assert len(
        result.filter_result.excluded_candidates
    ) == 1

    embedding_provider.embed.assert_not_called()


def test_failed_retailer_search(
    service,
    filter_result,
    embedding_provider,
):

    search_result = replace(
        filter_result.search_result,
        offers=(),
        failure_reason="HTTP 503",
    )

    failed_filter_result = filter_product_candidates(
        search_result=search_result,
        requirement=filter_result.requirement,
    )

    result = service.score(failed_filter_result)

    assert result.scored_candidates == ()

    assert (
        result.filter_result.search_result.failure_reason
        == "HTTP 503"
    )

    embedding_provider.embed.assert_not_called()


def test_single_eligible_candidate(
    service,
    filter_result,
    embedding_provider,
):

    search_result = replace(
        filter_result.search_result,
        offers=(
            filter_result.eligible_offers[0],
        ),
    )

    single_filter_result = filter_product_candidates(
        search_result=search_result,
        requirement=filter_result.requirement,
    )

    embedding_provider.embed.return_value = (
        (1.0, 0.0),
        (1.0, 0.0),
    )

    result = service.score(single_filter_result)

    assert len(result.scored_candidates) == 1

    assert (
        result.scored_candidates[0].semantic_score
        == 1.0
    )


# ==================================================
# INVALID EMBEDDING RESPONSES
# ==================================================


@pytest.mark.parametrize(
    "embeddings",
    [
        pytest.param(
            (),
            id="empty-response",
        ),
        pytest.param(
            (
                (1.0, 0.0),
                (1.0, 0.0),
            ),
            id="missing-vectors",
        ),
        pytest.param(
            (
                (1.0, 0.0),
                (1.0, 0.0),
                (1.0, 1.0),
                (0.0, 1.0),
                (0.5, 0.5),
            ),
            id="additional-vector",
        ),
        pytest.param(
            (
                (1.0, 0.0),
                (1.0,),
                (1.0, 1.0),
                (0.0, 1.0),
            ),
            id="inconsistent-dimensions",
        ),
        pytest.param(
            (
                (1.0, 0.0),
                (0.0, 0.0),
                (1.0, 1.0),
                (0.0, 1.0),
            ),
            id="zero-product-vector",
        ),
        pytest.param(
            (
                (0.0, 0.0),
                (1.0, 0.0),
                (1.0, 1.0),
                (0.0, 1.0),
            ),
            id="zero-ingredient-vector",
        ),
        pytest.param(
            (
                (1.0, 0.0),
                (float("nan"), 0.0),
                (1.0, 1.0),
                (0.0, 1.0),
            ),
            id="nan-vector",
        ),
        pytest.param(
            (
                (1.0, 0.0),
                (float("inf"), 0.0),
                (1.0, 1.0),
                (0.0, 1.0),
            ),
            id="infinite-vector",
        ),
    ],
)
def test_invalid_embedding_response(
    service,
    filter_result,
    embedding_provider,
    embeddings,
):

    embedding_provider.embed.return_value = embeddings

    with pytest.raises(EmbeddingProviderError):
        service.score(filter_result)


# ==================================================
# ERROR HANDLING
# ==================================================


def test_embedding_provider_error_propagates(
    service,
    filter_result,
    embedding_provider,
):

    embedding_provider.embed.side_effect = (
        EmbeddingProviderError(
            "Embedding service unavailable"
        )
    )

    with pytest.raises(
        EmbeddingProviderError,
        match="Embedding service unavailable",
    ):
        service.score(filter_result)


def test_unexpected_error_propagates(
    service,
    filter_result,
    embedding_provider,
):

    embedding_provider.embed.side_effect = (
        RuntimeError("Unexpected error")
    )

    with pytest.raises(
        RuntimeError,
        match="Unexpected error",
    ):
        service.score(filter_result)


def test_invalid_requirement_prevents_embedding(
    service,
    filter_result,
    embedding_provider,
):

    wrong_requirement = replace(
        filter_result.requirement,
        ingredient_id=99,
    )

    invalid_filter_result = replace(
        filter_result,
        requirement=wrong_requirement,
    )

    with pytest.raises(ValueError):
        service.score(invalid_filter_result)

    embedding_provider.embed.assert_not_called()


def test_service_does_not_retry_failed_embeddings(
    service,
    filter_result,
    embedding_provider,
):

    embedding_provider.embed.side_effect = (
        EmbeddingProviderError(
            "Temporary failure"
        )
    )

    with pytest.raises(EmbeddingProviderError):
        service.score(filter_result)

    embedding_provider.embed.assert_called_once()


# ==================================================
# COMPLETE WORKFLOW
# ==================================================


def test_complete_semantic_relevance_workflow(
    service,
    filter_result,
    embedding_provider,
):

    result = service.score(filter_result)

    assert len(
        result.filter_result.search_result.offers
    ) == 4

    assert len(
        result.filter_result.eligible_offers
    ) == 3

    assert len(
        result.filter_result.excluded_candidates
    ) == 1

    assert len(result.scored_candidates) == 3

    first = result.scored_candidates[0]

    assert first.requirement.ingredient_id == 5

    assert (
        first.offer.product.name
        == "Kroger Lactose Free 2% Milk"
    )

    assert first.lexical_score == 1.0

    assert first.semantic_score == 1.0

    assert result.provider_name == "test-provider"

    assert result.model_name == "test-embedding-model"

    embedding_provider.embed.assert_called_once()