import json

from dataclasses import replace
from datetime import datetime, UTC
from decimal import Decimal
from unittest.mock import Mock, call

import pytest

from backend.agents.ingredient_product_search import (
    SearchRevisionResponse,
    build_ingredient_product_search_graph,
)

from backend.domain.basket_cost_calculator import (
    BasketRequirement,
)

from backend.domain.ingredient_constraint import (
    IngredientConstraint,
    IngredientConstraintSet,
)

from backend.domain.constraint_verification import (
    ConstraintVerificationStatus,
)

from backend.domain.product_acceptance_policy import (
    ProductAcceptanceDecision,
)

from backend.domain.ingredient_product_search import (
    IngredientSearchQuery,
)

from backend.domain.product_suitability import (
    ProductSuitability,
)

from backend.integrations.retailers.base import (
    RetailerProvider,
    RetailerProviderError,
)

from backend.integrations.retailers.models import (
    RetailerLocation,
    RetailerProduct,
    RetailerOffer,
)

from backend.integrations.llm.base import (
    LLMProvider,
    LLMProviderError,
)

from backend.integrations.embeddings.base import (
    EmbeddingProvider,
    EmbeddingProviderError,
)

from backend.schemas.product_suitability import (
    ProductSuitabilityBatchResponse,
)

from backend.services.ingredient_product_search import (
    IngredientProductSearchService,
)

from backend.services.semantic_product_relevance import (
    SemanticProductRelevanceService,
)

from backend.services.product_suitability import (
    ProductSuitabilityService,
)


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def provider():

    provider = Mock(spec=RetailerProvider)

    provider.retailer_name = "kroger"

    provider.search_products.return_value = ()

    return provider


@pytest.fixture
def llm_provider():

    provider = Mock(spec=LLMProvider)

    provider.generate_structured.return_value = (
        SearchRevisionResponse(
            search_term=None,
            reason="No reasonable alternative found",
        )
    )

    return provider


@pytest.fixture
def search_service(provider):

    return IngredientProductSearchService(
        provider=provider,
    )


@pytest.fixture
def embedding_provider():

    provider = Mock(spec=EmbeddingProvider)

    provider.provider_name = "test-provider"

    provider.model_name = "test-model"

    provider.embed.side_effect = lambda texts: tuple(
        (1.0, 0.0)
        for _ in texts
    )

    return provider


@pytest.fixture
def semantic_relevance_service(
    embedding_provider,
):

    return SemanticProductRelevanceService(
        embedding_provider=embedding_provider,
    )


@pytest.fixture
def assessment_llm_provider():

    provider = Mock(spec=LLMProvider)

    provider.provider_name = "test-provider"

    provider.model_name = "test-model"

    def generate_assessments(
        *,
        instructions,
        input_text,
        response_model,
    ):

        payload = json.loads(input_text)

        return ProductSuitabilityBatchResponse(
            assessments=[
                {
                    "candidate_id": candidate["candidate_id"],
                    "suitability": "exact_match",
                    "reason": "Simulated exact match",
                    "proposed_evidence": [],
                }
                for candidate in payload["candidates"]
            ],
        )

    provider.generate_structured.side_effect = (
        generate_assessments
    )

    return provider


@pytest.fixture
def suitability_service(
    assessment_llm_provider,
):

    return ProductSuitabilityService(
        llm_provider=assessment_llm_provider,
    )


@pytest.fixture
def initial_state():

    requirement = BasketRequirement(
        ingredient_id=5,
        quantity=Decimal("500"),
        unit="gram",
    )

    return {
        "query": IngredientSearchQuery(
            ingredient_id=5,
            ingredient_name="Chickpeas",
        ),
        "requirement": requirement,
        "constraint_set": IngredientConstraintSet(
            requirement=requirement,
            constraints=(
                IngredientConstraint(
                    attribute="package_size",
                    expected_value="500 g",
                ),
            ),
            is_confirmed=True,
        ),
        "location": RetailerLocation(
            retailer="kroger",
            location_id="100",
            name="Test Store",
            postal_code="87111",
        ),
        "limit": 10,
    }


@pytest.fixture
def eligible_offer(initial_state):

    product = RetailerProduct(
        retailer="kroger",
        product_id="test-product-1",
        name="Chickpeas",
        upc=None,
        brand=None,
        package_size="500 g",
    )

    return RetailerOffer(
        product=product,
        location=initial_state["location"],
        regular_price=Decimal("2.99"),
        promotional_price=None,
        currency="USD",
        in_stock=True,
        item_id="test-item-1",
        observed_at=datetime.now(UTC),
    )


@pytest.fixture
def graph(
    search_service,
    llm_provider,
    semantic_relevance_service,
    suitability_service,
):

    return build_ingredient_product_search_graph(
        search_service=search_service,
        llm_provider=llm_provider,
        semantic_relevance_service=semantic_relevance_service,
        suitability_service=suitability_service,
        max_attempts=3,
    )


# ============================================================
# Test helpers
# ============================================================


def assessment_response(
    suitability="exact_match",
    *,
    candidate_id=1,
    reason="Simulated assessment",
    proposed_evidence=None,
):

    return ProductSuitabilityBatchResponse(
        assessments=[
            {
                "candidate_id": candidate_id,
                "suitability": suitability,
                "reason": reason,
                "proposed_evidence": (
                    proposed_evidence
                    if proposed_evidence is not None
                    else []
                ),
            }
        ],
    )


def set_assessment(
    assessment_llm_provider,
    suitability,
    **kwargs,
):

    assessment_llm_provider.generate_structured.side_effect = None

    assessment_llm_provider.generate_structured.return_value = (
        assessment_response(
            suitability,
            **kwargs,
        )
    )


def assert_no_acceptance(result):

    assert result["acceptance_result"] is None

    assert result["verification_results"] is None


# ============================================================
# Search and query revision tests
# ============================================================


def test_successful_initial_search(
    graph,
    provider,
    llm_provider,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
):

    provider.search_products.return_value = (
        eligible_offer,
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "accepted"

    assert result["search_result"].offers == (
        eligible_offer,
    )

    assert result["attempted_queries"] == (
        "Chickpeas",
    )

    assert result["filter_result"].eligible_offers == (
        eligible_offer,
    )

    assert result["filter_result"].excluded_candidates == ()

    assert result["hybrid_result"] is not None

    assert result["suitability_result"] is not None

    assert result["acceptance_result"].accepted_offers == (
        eligible_offer,
    )

    provider.search_products.assert_called_once_with(
        query="Chickpeas",
        location_id="100",
        limit=10,
    )

    llm_provider.generate_structured.assert_not_called()

    assessment_llm_provider.generate_structured.assert_called_once()


def test_successful_revised_search(
    graph,
    provider,
    llm_provider,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
):

    provider.search_products.side_effect = [
        (),
        (eligible_offer,),
    ]

    llm_provider.generate_structured.return_value = (
        SearchRevisionResponse(
            search_term="Garbanzo Beans",
            reason="Equivalent ingredient name",
        )
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "accepted"

    assert result["query"].ingredient_id == 5

    assert result["query"].ingredient_name == "Chickpeas"

    assert result["query"].search_term == "Garbanzo Beans"

    assert result["attempted_queries"] == (
        "Chickpeas",
        "Garbanzo Beans",
    )

    assert result["search_result"].offers == (
        eligible_offer,
    )

    assert result["filter_result"].eligible_offers == (
        eligible_offer,
    )

    assert result["hybrid_result"] is not None

    assert result["suitability_result"] is not None

    assert result["revision_reason"] == (
        "Equivalent ingredient name"
    )

    assert result["acceptance_result"].accepted_offers == (
        eligible_offer,
    )

    assert provider.search_products.call_args_list == [
        call(
            query="Chickpeas",
            location_id="100",
            limit=10,
        ),
        call(
            query="Garbanzo Beans",
            location_id="100",
            limit=10,
        ),
    ]

    llm_provider.generate_structured.assert_called_once()

    arguments = (
        llm_provider.generate_structured.call_args.kwargs
    )

    assert arguments["response_model"] is SearchRevisionResponse

    payload = json.loads(arguments["input_text"])

    assert payload["ingredient_name"] == "Chickpeas"

    assert payload["attempted_queries"] == ["Chickpeas"]

    assert payload["search_outcome"] == "No products found"

    assert payload["exclusion_reasons"] == []

    assert payload["mandatory_constraints"] == [
        {
            "attribute": "package_size",
            "expected_value": "500 g",
        }
    ]

    assert "rejected_products" not in payload

    assessment_llm_provider.generate_structured.assert_called_once()


def test_original_query_is_not_modified(
    graph,
    provider,
    llm_provider,
    initial_state,
    eligible_offer,
):

    original_query = initial_state["query"]

    provider.search_products.side_effect = [
        (),
        (eligible_offer,),
    ]

    llm_provider.generate_structured.return_value = (
        SearchRevisionResponse(
            search_term="Garbanzo Beans",
            reason="Equivalent ingredient name",
        )
    )

    result = graph.invoke(initial_state)

    assert original_query.search_term is None

    assert original_query.ingredient_name == "Chickpeas"

    assert result["query"] is not original_query


def test_maximum_attempts_reached(
    graph,
    provider,
    llm_provider,
    assessment_llm_provider,
    initial_state,
):

    llm_provider.generate_structured.side_effect = [
        SearchRevisionResponse(
            search_term="Garbanzo Beans",
            reason="Alternative ingredient name",
        ),
        SearchRevisionResponse(
            search_term="Garbanzo",
            reason="Shorter search term",
        ),
    ]

    result = graph.invoke(initial_state)

    assert result["status"] == "search_exhausted"

    assert result["attempted_queries"] == (
        "Chickpeas",
        "Garbanzo Beans",
        "Garbanzo",
    )

    assert result["hybrid_result"] is None

    assert result["suitability_result"] is None

    assert_no_acceptance(result)

    assert provider.search_products.call_count == 3

    assert llm_provider.generate_structured.call_count == 2

    assessment_llm_provider.generate_structured.assert_not_called()


def test_single_attempt_limit(
    search_service,
    provider,
    llm_provider,
    semantic_relevance_service,
    suitability_service,
    initial_state,
):

    graph = build_ingredient_product_search_graph(
        search_service=search_service,
        llm_provider=llm_provider,
        semantic_relevance_service=semantic_relevance_service,
        suitability_service=suitability_service,
        max_attempts=1,
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "search_exhausted"

    assert provider.search_products.call_count == 1

    llm_provider.generate_structured.assert_not_called()


@pytest.mark.parametrize(
    "max_attempts",
    [
        0,
        -1,
        6,
        100,
        1.5,
        True,
        None,
        "3",
    ],
)
def test_invalid_maximum_attempts(
    search_service,
    llm_provider,
    semantic_relevance_service,
    suitability_service,
    max_attempts,
):

    with pytest.raises(
        ValueError,
        match="Maximum search attempts must be between 1 and 5",
    ):

        build_ingredient_product_search_graph(
            search_service=search_service,
            llm_provider=llm_provider,
            semantic_relevance_service=semantic_relevance_service,
            suitability_service=suitability_service,
            max_attempts=max_attempts,
        )


def test_llm_abstains(
    graph,
    provider,
    llm_provider,
    initial_state,
):

    result = graph.invoke(initial_state)

    assert result["status"] == "search_exhausted"

    assert result["revision_reason"] == (
        "No reasonable alternative found"
    )

    assert provider.search_products.call_count == 1

    llm_provider.generate_structured.assert_called_once()


@pytest.mark.parametrize(
    "search_term",
    [
        "Chickpeas",
        "CHICKPEAS",
        "  Chickpeas  ",
        "\tchickpeas\n",
    ],
)
def test_repeated_search_term(
    graph,
    provider,
    llm_provider,
    initial_state,
    search_term,
):

    llm_provider.generate_structured.return_value = (
        SearchRevisionResponse(
            search_term=search_term,
            reason="Retry previous search",
        )
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "search_exhausted"

    assert result["revision_reason"] == (
        "LLM proposed a previously attempted search term"
    )

    assert result["attempted_queries"] == (
        "Chickpeas",
    )

    assert provider.search_products.call_count == 1

    llm_provider.generate_structured.assert_called_once()


def test_duplicate_internal_whitespace(
    graph,
    provider,
    llm_provider,
    initial_state,
):

    initial_state["query"] = IngredientSearchQuery(
        ingredient_id=5,
        ingredient_name="Green Onions",
    )

    llm_provider.generate_structured.return_value = (
        SearchRevisionResponse(
            search_term="GREEN   ONIONS",
            reason="Alternative spelling",
        )
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "search_exhausted"

    assert provider.search_products.call_count == 1


@pytest.mark.parametrize(
    "search_term",
    ["", " ", "\t", "\n"],
)
def test_blank_revised_search_term(
    graph,
    provider,
    llm_provider,
    initial_state,
    search_term,
):

    llm_provider.generate_structured.return_value = (
        SearchRevisionResponse(
            search_term=search_term,
            reason="Invalid query",
        )
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "revision_failed"

    assert result["revision_reason"] == (
        "LLM returned a blank search term"
    )

    assert provider.search_products.call_count == 1


def test_retailer_api_failure(
    graph,
    provider,
    llm_provider,
    assessment_llm_provider,
    initial_state,
):

    provider.search_products.side_effect = (
        RetailerProviderError("HTTP 503")
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "search_failed"

    assert result["search_result"].failure_reason == "HTTP 503"

    assert result["filter_result"] is None

    assert result["hybrid_result"] is None

    assert result["suitability_result"] is None

    assert_no_acceptance(result)

    assert provider.search_products.call_count == 1

    llm_provider.generate_structured.assert_not_called()

    assessment_llm_provider.generate_structured.assert_not_called()


def test_llm_api_failure(
    graph,
    provider,
    llm_provider,
    assessment_llm_provider,
    initial_state,
):

    llm_provider.generate_structured.side_effect = (
        LLMProviderError("LLM service unavailable")
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "revision_failed"

    assert result["revision_reason"] == (
        "LLM query revision failed"
    )

    assert result["suitability_result"] is None

    assert_no_acceptance(result)

    assert provider.search_products.call_count == 1

    llm_provider.generate_structured.assert_called_once()

    assessment_llm_provider.generate_structured.assert_not_called()


def test_unexpected_retailer_error_propagates(
    graph,
    provider,
    initial_state,
):

    provider.search_products.side_effect = (
        RuntimeError("Unexpected application error")
    )

    with pytest.raises(
        RuntimeError,
        match="Unexpected application error",
    ):

        graph.invoke(initial_state)


def test_unexpected_llm_error_propagates(
    graph,
    llm_provider,
    initial_state,
):

    llm_provider.generate_structured.side_effect = (
        RuntimeError("Unexpected LLM integration error")
    )

    with pytest.raises(
        RuntimeError,
        match="Unexpected LLM integration error",
    ):

        graph.invoke(initial_state)


# ============================================================
# Candidate filtering tests
# ============================================================


def test_filter_mixed_product_offers(
    graph,
    provider,
    llm_provider,
    initial_state,
    eligible_offer,
):

    excluded_offer = replace(
        eligible_offer,
        in_stock=False,
    )

    provider.search_products.return_value = (
        eligible_offer,
        excluded_offer,
    )

    result = graph.invoke(initial_state)

    filter_result = result["filter_result"]

    assert result["status"] == "accepted"

    assert filter_result.eligible_offers == (
        eligible_offer,
    )

    assert len(filter_result.excluded_candidates) == 1

    assert filter_result.excluded_candidates[0].offer == (
        excluded_offer
    )

    assert filter_result.excluded_candidates[0].reason == (
        "Product is out of stock"
    )

    assert len(result["suitability_result"].assessments) == 1

    assert provider.search_products.call_count == 1

    llm_provider.generate_structured.assert_not_called()


def test_revise_query_when_all_offers_excluded(
    graph,
    provider,
    llm_provider,
    initial_state,
    eligible_offer,
):

    excluded_offer = replace(
        eligible_offer,
        regular_price=None,
        promotional_price=None,
    )

    provider.search_products.side_effect = [
        (excluded_offer,),
        (eligible_offer,),
    ]

    llm_provider.generate_structured.return_value = (
        SearchRevisionResponse(
            search_term="Garbanzo Beans",
            reason="Try an alternative ingredient name",
        )
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "accepted"

    assert result["attempted_queries"] == (
        "Chickpeas",
        "Garbanzo Beans",
    )

    assert result["filter_result"].eligible_offers == (
        eligible_offer,
    )

    assert result["filter_result"].excluded_candidates == ()

    assert provider.search_products.call_count == 2

    llm_provider.generate_structured.assert_called_once()

    payload = json.loads(
        llm_provider.generate_structured.call_args
        .kwargs["input_text"]
    )

    assert payload["search_outcome"] == (
        "No products passed candidate filtering"
    )

    assert payload["attempted_queries"] == [
        "Chickpeas",
    ]

    assert payload["exclusion_reasons"] == [
        "Price or package size unavailable",
    ]

    assert "rejected_products" not in payload


def test_filtering_respects_maximum_attempts(
    search_service,
    provider,
    llm_provider,
    semantic_relevance_service,
    suitability_service,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
):

    excluded_offer = replace(
        eligible_offer,
        in_stock=False,
    )

    provider.search_products.return_value = (
        excluded_offer,
    )

    graph = build_ingredient_product_search_graph(
        search_service=search_service,
        llm_provider=llm_provider,
        semantic_relevance_service=semantic_relevance_service,
        suitability_service=suitability_service,
        max_attempts=1,
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "search_exhausted"

    assert result["filter_result"].eligible_offers == ()

    assert len(result["filter_result"].excluded_candidates) == 1

    assert result["attempted_queries"] == (
        "Chickpeas",
    )

    assert result["hybrid_result"] is None

    assert result["suitability_result"] is None

    assert_no_acceptance(result)

    assert provider.search_products.call_count == 1

    llm_provider.generate_structured.assert_not_called()

    assessment_llm_provider.generate_structured.assert_not_called()


def test_filter_result_cleared_after_failed_retry(
    graph,
    provider,
    llm_provider,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
):

    excluded_offer = replace(
        eligible_offer,
        in_stock=False,
    )

    provider.search_products.side_effect = [
        (excluded_offer,),
        RetailerProviderError("HTTP 503"),
    ]

    llm_provider.generate_structured.return_value = (
        SearchRevisionResponse(
            search_term="Garbanzo Beans",
            reason="Equivalent ingredient name",
        )
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "search_failed"

    assert result["filter_result"] is None

    assert result["hybrid_result"] is None

    assert result["suitability_result"] is None

    assert_no_acceptance(result)

    assert result["search_result"].failure_reason == "HTTP 503"

    assert result["attempted_queries"] == (
        "Chickpeas",
        "Garbanzo Beans",
    )

    assert provider.search_products.call_count == 2

    llm_provider.generate_structured.assert_called_once()

    assessment_llm_provider.generate_structured.assert_not_called()


def test_requirement_ingredient_id_mismatch(
    graph,
    provider,
    llm_provider,
    initial_state,
):

    initial_state["requirement"] = BasketRequirement(
        ingredient_id=99,
        quantity=Decimal("500"),
        unit="gram",
    )

    with pytest.raises(
        ValueError,
        match=(
            "Search query and requirement "
            "ingredient IDs must match"
        ),
    ):

        graph.invoke(initial_state)

    provider.search_products.assert_not_called()

    llm_provider.generate_structured.assert_not_called()


# ============================================================
# Hybrid relevance scoring tests
# ============================================================


def test_hybrid_relevance_ranking(
    graph,
    provider,
    embedding_provider,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
):

    unrelated_offer = replace(
        eligible_offer,
        product=replace(
            eligible_offer.product,
            product_id="test-product-2",
            name="Chocolate Milk",
        ),
        item_id="test-item-2",
    )

    provider.search_products.return_value = (
        unrelated_offer,
        eligible_offer,
    )

    embedding_provider.embed.side_effect = None

    embedding_provider.embed.return_value = (
        (1.0, 0.0),
        (0.0, 1.0),
        (1.0, 0.0),
    )

    assessment_llm_provider.generate_structured.side_effect = None

    assessment_llm_provider.generate_structured.return_value = (
        ProductSuitabilityBatchResponse(
            assessments=[
                {
                    "candidate_id": 1,
                    "suitability": "exact_match",
                    "reason": "Correct ingredient",
                    "proposed_evidence": [],
                },
                {
                    "candidate_id": 2,
                    "suitability": "incompatible",
                    "reason": "Different product",
                    "proposed_evidence": [],
                },
            ],
        )
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "accepted"

    hybrid_result = result["hybrid_result"]

    assert hybrid_result is not None

    candidates = hybrid_result.ranked_candidates

    assert len(candidates) == 2

    assert candidates[0].offer == eligible_offer

    assert candidates[1].offer == unrelated_offer

    assert candidates[0].lexical_score == pytest.approx(1.0)

    assert candidates[0].semantic_score == pytest.approx(1.0)

    assert candidates[0].hybrid_score == pytest.approx(1.0)

    assert candidates[1].lexical_score == pytest.approx(0.0)

    assert candidates[1].semantic_score == pytest.approx(0.0)

    assert candidates[1].hybrid_score == pytest.approx(0.35)

    embedding_provider.embed.assert_called_once_with(
        [
            "Chickpeas",
            "Chocolate Milk",
            "Chickpeas",
        ]
    )

    assert result["acceptance_result"].accepted_offers == (
        eligible_offer,
    )


def test_revised_search_preserves_original_scoring_context(
    graph,
    provider,
    llm_provider,
    embedding_provider,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
):

    revised_offer = replace(
        eligible_offer,
        product=replace(
            eligible_offer.product,
            name="Garbanzo Beans",
        ),
    )

    provider.search_products.side_effect = [
        (),
        (revised_offer,),
    ]

    llm_provider.generate_structured.return_value = (
        SearchRevisionResponse(
            search_term="Garbanzo Beans",
            reason="Equivalent ingredient name",
        )
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "accepted"

    assert result["query"].ingredient_name == "Chickpeas"

    assert result["query"].search_term == "Garbanzo Beans"

    assert result["hybrid_result"] is not None

    assert result["suitability_result"] is not None

    embedding_provider.embed.assert_called_once_with(
        [
            "Chickpeas",
            "Garbanzo Beans",
        ]
    )

    assessment_payload = json.loads(
        assessment_llm_provider.generate_structured
        .call_args.kwargs["input_text"]
    )

    assert assessment_payload["ingredient_name"] == "Chickpeas"

    assert assessment_payload["candidates"][0]["product_name"] == (
        "Garbanzo Beans"
    )


@pytest.mark.parametrize(
    "retailer_error, expected_status",
    [
        (
            None,
            "search_exhausted",
        ),
        (
            RetailerProviderError("HTTP 503"),
            "search_failed",
        ),
    ],
)
def test_unsuccessful_search_skips_embeddings(
    graph,
    provider,
    llm_provider,
    embedding_provider,
    assessment_llm_provider,
    initial_state,
    retailer_error,
    expected_status,
):

    provider.search_products.return_value = ()

    provider.search_products.side_effect = retailer_error

    result = graph.invoke(initial_state)

    assert result["status"] == expected_status

    assert result["hybrid_result"] is None

    assert result["suitability_result"] is None

    assert_no_acceptance(result)

    embedding_provider.embed.assert_not_called()

    assessment_llm_provider.generate_structured.assert_not_called()


def test_embedding_provider_failure(
    graph,
    provider,
    llm_provider,
    embedding_provider,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
):

    provider.search_products.return_value = (
        eligible_offer,
    )

    embedding_provider.embed.side_effect = (
        EmbeddingProviderError(
            "Embedding service unavailable"
        )
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "relevance_failed"

    assert result["hybrid_result"] is None

    assert result["suitability_result"] is None

    assert_no_acceptance(result)

    assert provider.search_products.call_count == 1

    embedding_provider.embed.assert_called_once()

    llm_provider.generate_structured.assert_not_called()

    assessment_llm_provider.generate_structured.assert_not_called()


def test_unexpected_embedding_error_propagates(
    graph,
    provider,
    embedding_provider,
    initial_state,
    eligible_offer,
):

    provider.search_products.return_value = (
        eligible_offer,
    )

    embedding_provider.embed.side_effect = (
        RuntimeError("Unexpected embedding error")
    )

    with pytest.raises(
        RuntimeError,
        match="Unexpected embedding error",
    ):

        graph.invoke(initial_state)


# ============================================================
# Product suitability assessment tests
# ============================================================


def test_successful_suitability_assessment(
    graph,
    provider,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
):

    provider.search_products.return_value = (
        eligible_offer,
    )

    set_assessment(
        assessment_llm_provider,
        "exact_match",
        reason="The product matches the ingredient",
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "accepted"

    suitability_result = result["suitability_result"]

    assert suitability_result is not None

    assert len(suitability_result.assessments) == 1

    assessment = suitability_result.assessments[0]

    assert assessment.offer == eligible_offer

    assert assessment.suitability == (
        ProductSuitability.EXACT_MATCH
    )

    assert suitability_result.exact_matches == (
        assessment,
    )

    assert assessment.proposed_evidence == ()

    assessment_llm_provider.generate_structured.assert_called_once()

    arguments = (
        assessment_llm_provider.generate_structured
        .call_args.kwargs
    )

    assert arguments["response_model"] is (
        ProductSuitabilityBatchResponse
    )

    payload = json.loads(arguments["input_text"])

    assert payload["ingredient_name"] == "Chickpeas"

    assert len(payload["candidates"]) == 1

    assert payload["candidates"][0]["candidate_id"] == 1

    assert payload["candidates"][0]["product_name"] == (
        "Chickpeas"
    )


def test_suitability_preserves_proposed_evidence(
    graph,
    provider,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
):

    provider.search_products.return_value = (
        eligible_offer,
    )

    initial_state["constraint_set"] = replace(
        initial_state["constraint_set"],
        constraints=(
            IngredientConstraint(
                "product_name",
                "chickpeas",
            ),
        ),
    )

    set_assessment(
        assessment_llm_provider,
        "exact_match",
        reason="The product name matches",
        proposed_evidence=[
            {
                "attribute": "product_name",
                "observed_value": "chickpeas",
                "source_field": "product_name",
                "evidence_text": "Chickpeas",
            }
        ],
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "accepted"

    assessment = (
        result["suitability_result"].assessments[0]
    )

    assert len(assessment.proposed_evidence) == 1

    evidence = assessment.proposed_evidence[0]

    assert evidence.attribute == "product_name"

    assert evidence.observed_value == "chickpeas"

    assert evidence.source == "llm_proposal"

    assert evidence.evidence_text == "Chickpeas"

    assert evidence.retailer == eligible_offer.product.retailer

    assert evidence.product_id == eligible_offer.product.product_id

    assert evidence.source_reference == (
        f"{eligible_offer.product.product_id}:product_name"
    )


def test_suitability_provider_failure(
    graph,
    provider,
    llm_provider,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
):

    provider.search_products.return_value = (
        eligible_offer,
    )

    assessment_llm_provider.generate_structured.side_effect = (
        LLMProviderError(
            "Assessment service unavailable"
        )
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "assessment_failed"

    assert result["suitability_result"] is None

    assert result["hybrid_result"] is not None

    assert result["filter_result"] is not None

    assert_no_acceptance(result)

    assert provider.search_products.call_count == 1

    llm_provider.generate_structured.assert_not_called()

    assessment_llm_provider.generate_structured.assert_called_once()


def test_incompatible_product_assessment(
    graph,
    provider,
    llm_provider,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
):

    incompatible_offer = replace(
        eligible_offer,
        product=replace(
            eligible_offer.product,
            name="Chickpea Flour",
        ),
    )

    provider.search_products.return_value = (
        incompatible_offer,
    )

    set_assessment(
        assessment_llm_provider,
        "incompatible",
        reason="Different product form",
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "no_acceptable_products"

    suitability_result = result["suitability_result"]

    assert suitability_result.exact_matches == ()

    assert len(suitability_result.incompatible_products) == 1

    assert (
        suitability_result.incompatible_products[0].offer
        == incompatible_offer
    )

    assert len(result["acceptance_result"].rejected_results) == 1

    llm_provider.generate_structured.assert_called_once()


def test_invalid_assessment_candidate_id(
    graph,
    provider,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
):

    provider.search_products.return_value = (
        eligible_offer,
    )

    set_assessment(
        assessment_llm_provider,
        "exact_match",
        candidate_id=99,
        reason="Invalid candidate identifier",
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "assessment_failed"

    assert result["suitability_result"] is None

    assert result["hybrid_result"] is not None

    assert_no_acceptance(result)

    assert provider.search_products.call_count == 1

    assessment_llm_provider.generate_structured.assert_called_once()


def test_unexpected_assessment_error_propagates(
    graph,
    provider,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
):

    provider.search_products.return_value = (
        eligible_offer,
    )

    assessment_llm_provider.generate_structured.side_effect = (
        RuntimeError("Unexpected assessment error")
    )

    with pytest.raises(
        RuntimeError,
        match="Unexpected assessment error",
    ):

        graph.invoke(initial_state)


# ============================================================
# Constraint verification and acceptance tests
# ============================================================


def test_unconfirmed_constraints_skip_external_calls(
    graph,
    provider,
    llm_provider,
    embedding_provider,
    assessment_llm_provider,
    initial_state,
):

    initial_state["constraint_set"] = replace(
        initial_state["constraint_set"],
        is_confirmed=False,
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "constraints_unconfirmed"

    assert_no_acceptance(result)

    assert not result.get("attempted_queries")

    provider.search_products.assert_not_called()

    llm_provider.generate_structured.assert_not_called()

    embedding_provider.embed.assert_not_called()

    assessment_llm_provider.generate_structured.assert_not_called()


def test_constraint_set_requirement_mismatch(
    graph,
    provider,
    llm_provider,
    embedding_provider,
    assessment_llm_provider,
    initial_state,
):

    different_requirement = replace(
        initial_state["requirement"],
        quantity=Decimal("1000"),
    )

    initial_state["constraint_set"] = replace(
        initial_state["constraint_set"],
        requirement=different_requirement,
    )

    with pytest.raises(
        ValueError,
        match="Constraint set must match the basket requirement",
    ):

        graph.invoke(initial_state)

    provider.search_products.assert_not_called()

    llm_provider.generate_structured.assert_not_called()

    embedding_provider.embed.assert_not_called()

    assessment_llm_provider.generate_structured.assert_not_called()


@pytest.mark.parametrize(
    (
        "suitability",
        "attribute",
        "expected_value",
        "expected_verification",
        "expected_decision",
        "expected_status",
    ),
    [
        (
            "exact_match",
            "product_name",
            "chickpeas",
            ConstraintVerificationStatus.SATISFIED,
            ProductAcceptanceDecision.ACCEPTED,
            "accepted",
        ),
        (
            "exact_match",
            "package_size",
            "1 kg",
            ConstraintVerificationStatus.VIOLATED,
            ProductAcceptanceDecision.REJECTED,
            "no_acceptable_products",
        ),
        (
            "exact_match",
            "product_type",
            "chickpeas",
            ConstraintVerificationStatus.UNVERIFIED,
            ProductAcceptanceDecision.REJECTED,
            "no_acceptable_products",
        ),
        (
            "potential_substitute",
            "package_size",
            "500 g",
            ConstraintVerificationStatus.SATISFIED,
            ProductAcceptanceDecision.REQUIRES_APPROVAL,
            "approval_required",
        ),
        (
            "potential_substitute",
            "package_size",
            "1 kg",
            ConstraintVerificationStatus.VIOLATED,
            ProductAcceptanceDecision.REJECTED,
            "no_acceptable_products",
        ),
        (
            "potential_substitute",
            "product_type",
            "chickpeas",
            ConstraintVerificationStatus.UNVERIFIED,
            ProductAcceptanceDecision.REJECTED,
            "no_acceptable_products",
        ),
        (
            "incompatible",
            "package_size",
            "500 g",
            ConstraintVerificationStatus.SATISFIED,
            ProductAcceptanceDecision.REJECTED,
            "no_acceptable_products",
        ),
        (
            "uncertain",
            "package_size",
            "500 g",
            ConstraintVerificationStatus.SATISFIED,
            ProductAcceptanceDecision.REJECTED,
            "no_acceptable_products",
        ),
    ],
    ids=[
        "verified-exact-match",
        "exact-match-violated-constraint",
        "exact-match-missing-evidence",
        "verified-substitute",
        "substitute-violated-constraint",
        "substitute-missing-evidence",
        "incompatible-even-with-matching-evidence",
        "uncertain-even-with-matching-evidence",
    ],
)
def test_evidence_based_acceptance(
    graph,
    provider,
    llm_provider,
    embedding_provider,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
    suitability,
    attribute,
    expected_value,
    expected_verification,
    expected_decision,
    expected_status,
):

    constraint = IngredientConstraint(
        attribute=attribute,
        expected_value=expected_value,
    )

    initial_state["constraint_set"] = replace(
        initial_state["constraint_set"],
        constraints=(constraint,),
    )

    provider.search_products.return_value = (
        eligible_offer,
    )

    set_assessment(
        assessment_llm_provider,
        suitability,
    )

    result = graph.invoke(initial_state)

    assert result["status"] == expected_status

    batch = result["acceptance_result"]

    assert batch.suitability_result == result["suitability_result"]

    assert len(batch.results) == 1

    acceptance = batch.results[0]

    assert acceptance.offer == eligible_offer

    assert acceptance.requirement == initial_state["requirement"]

    assert acceptance.suitability == ProductSuitability(suitability)

    assert acceptance.decision == expected_decision

    assert acceptance.reason

    assert batch.accepted_results == (
        (acceptance,)
        if expected_decision == ProductAcceptanceDecision.ACCEPTED
        else ()
    )

    assert batch.approval_required_results == (
        (acceptance,)
        if expected_decision == ProductAcceptanceDecision.REQUIRES_APPROVAL
        else ()
    )

    assert batch.rejected_results == (
        (acceptance,)
        if expected_decision == ProductAcceptanceDecision.REJECTED
        else ()
    )

    assert batch.accepted_offers == (
        (eligible_offer,)
        if expected_decision == ProductAcceptanceDecision.ACCEPTED
        else ()
    )

    verification_results = result["verification_results"]

    assert len(verification_results) == 1

    assert len(verification_results[0]) == 1

    assert verification_results[0][0].constraint == constraint

    assert verification_results[0][0].status == expected_verification

    provider.search_products.assert_called_once()

    embedding_provider.embed.assert_called_once()

    assessment_llm_provider.generate_structured.assert_called_once()

    if expected_decision == ProductAcceptanceDecision.REJECTED:

        llm_provider.generate_structured.assert_called_once()

    else:

        llm_provider.generate_structured.assert_not_called()


def test_multiple_constraints_require_all_to_be_satisfied(
    graph,
    provider,
    llm_provider,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
):

    constraints = (
        IngredientConstraint(
            "product_name",
            "chickpeas",
        ),
        IngredientConstraint(
            "package_size",
            "1 kg",
        ),
        IngredientConstraint(
            "brand",
            "test brand",
        ),
    )

    initial_state["constraint_set"] = replace(
        initial_state["constraint_set"],
        constraints=constraints,
    )

    provider.search_products.return_value = (
        eligible_offer,
    )

    set_assessment(
        assessment_llm_provider,
        "exact_match",
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "no_acceptable_products"

    assert result["acceptance_result"].accepted_offers == ()

    assert len(result["acceptance_result"].rejected_results) == 1

    verification = result["verification_results"][0]

    assert tuple(
        item.constraint
        for item in verification
    ) == constraints

    assert tuple(
        item.status
        for item in verification
    ) == (
        ConstraintVerificationStatus.SATISFIED,
        ConstraintVerificationStatus.VIOLATED,
        ConstraintVerificationStatus.UNVERIFIED,
    )

    llm_provider.generate_structured.assert_called_once()


def test_llm_evidence_proposal_cannot_authorize_acceptance(
    graph,
    provider,
    llm_provider,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
):

    initial_state["constraint_set"] = replace(
        initial_state["constraint_set"],
        constraints=(
            IngredientConstraint(
                "product_type",
                "chickpeas",
            ),
        ),
    )

    provider.search_products.return_value = (
        eligible_offer,
    )

    set_assessment(
        assessment_llm_provider,
        "exact_match",
        proposed_evidence=[
            {
                "attribute": "product_type",
                "observed_value": "chickpeas",
                "source_field": "product_name",
                "evidence_text": "Chickpeas",
            }
        ],
    )

    result = graph.invoke(initial_state)

    assessment = result["suitability_result"].assessments[0]

    assert assessment.suitability == ProductSuitability.EXACT_MATCH

    assert len(assessment.proposed_evidence) == 1

    assert assessment.proposed_evidence[0].source == "llm_proposal"

    assert result["status"] == "no_acceptable_products"

    assert result["acceptance_result"].accepted_offers == ()

    assert len(result["acceptance_result"].rejected_results) == 1

    assert (
        result["verification_results"][0][0].status
        == ConstraintVerificationStatus.UNVERIFIED
    )

    provider.search_products.assert_called_once()

    llm_provider.generate_structured.assert_called_once()


def test_mixed_product_acceptance_decisions(
    graph,
    provider,
    llm_provider,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
):

    substitute_offer = replace(
        eligible_offer,
        product=replace(
            eligible_offer.product,
            product_id="test-product-2",
            name="Chickpeas Alternative",
        ),
        item_id="test-item-2",
    )

    rejected_offer = replace(
        eligible_offer,
        product=replace(
            eligible_offer.product,
            product_id="test-product-3",
            name="Chickpea Flour",
        ),
        item_id="test-item-3",
    )

    provider.search_products.return_value = (
        substitute_offer,
        rejected_offer,
        eligible_offer,
    )

    classifications = {
        eligible_offer.product.name: "exact_match",
        substitute_offer.product.name: "potential_substitute",
        rejected_offer.product.name: "incompatible",
    }

    def generate_assessments(
        *,
        instructions,
        input_text,
        response_model,
    ):

        payload = json.loads(input_text)

        return ProductSuitabilityBatchResponse(
            assessments=[
                {
                    "candidate_id": candidate["candidate_id"],
                    "suitability": classifications[
                        candidate["product_name"]
                    ],
                    "reason": "Simulated suitability",
                    "proposed_evidence": [],
                }
                for candidate in payload["candidates"]
            ],
        )

    assessment_llm_provider.generate_structured.side_effect = (
        generate_assessments
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "accepted"

    batch = result["acceptance_result"]

    assert len(batch.results) == 3

    assert len(batch.accepted_results) == 1

    assert len(batch.approval_required_results) == 1

    assert len(batch.rejected_results) == 1

    assert batch.accepted_offers == (
        eligible_offer,
    )

    assert batch.approval_required_results[0].offer == (
        substitute_offer
    )

    assert batch.rejected_results[0].offer == rejected_offer

    assert tuple(
        item.assessment
        for item in batch.results
    ) == result["suitability_result"].assessments

    assert tuple(
        item.offer
        for item in batch.results
    ) == tuple(
        candidate.offer
        for candidate in result["hybrid_result"].ranked_candidates
    )

    verification = result["verification_results"]

    assert len(verification) == 3

    assert all(
        len(records) == 1
        and records[0].status == ConstraintVerificationStatus.SATISFIED
        for records in verification
    )

    provider.search_products.assert_called_once()

    assessment_llm_provider.generate_structured.assert_called_once()

    llm_provider.generate_structured.assert_not_called()


def test_approval_required_status_with_rejected_candidates(
    graph,
    provider,
    llm_provider,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
):

    rejected_offer = replace(
        eligible_offer,
        product=replace(
            eligible_offer.product,
            product_id="test-product-2",
            name="Chickpea Flour",
        ),
        item_id="test-item-2",
    )

    provider.search_products.return_value = (
        eligible_offer,
        rejected_offer,
    )

    def generate_assessments(
        *,
        instructions,
        input_text,
        response_model,
    ):

        payload = json.loads(input_text)

        return ProductSuitabilityBatchResponse(
            assessments=[
                {
                    "candidate_id": candidate["candidate_id"],
                    "suitability": (
                        "potential_substitute"
                        if candidate["product_name"] == eligible_offer.product.name
                        else "incompatible"
                    ),
                    "reason": "Simulated suitability",
                    "proposed_evidence": [],
                }
                for candidate in payload["candidates"]
            ],
        )

    assessment_llm_provider.generate_structured.side_effect = (
        generate_assessments
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "approval_required"

    batch = result["acceptance_result"]

    assert batch.accepted_results == ()

    assert batch.accepted_offers == ()

    assert len(batch.approval_required_results) == 1

    assert batch.approval_required_results[0].offer == eligible_offer

    assert len(batch.rejected_results) == 1

    assert batch.rejected_results[0].offer == rejected_offer

    assert len(result["verification_results"]) == 2

    provider.search_products.assert_called_once()

    llm_provider.generate_structured.assert_not_called()


# ============================================================
# NEW: Agentic recovery after product rejection
# ============================================================


def test_successful_recovery_after_product_rejection(
    graph,
    provider,
    llm_provider,
    embedding_provider,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
):

    rejected_offer = replace(
        eligible_offer,
        product=replace(
            eligible_offer.product,
            product_id="test-product-2",
            name="Chickpea Flour",
        ),
        item_id="test-item-2",
    )

    provider.search_products.side_effect = [
        (rejected_offer,),
        (eligible_offer,),
    ]

    assessment_llm_provider.generate_structured.side_effect = [
        assessment_response(
            "incompatible",
            reason="Different product form",
        ),
        assessment_response(
            "exact_match",
            reason="Correct ingredient",
        ),
    ]

    llm_provider.generate_structured.return_value = (
        SearchRevisionResponse(
            search_term="Garbanzo Beans",
            reason="Search using an equivalent ingredient name",
        )
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "accepted"

    assert result["attempted_queries"] == (
        "Chickpeas",
        "Garbanzo Beans",
    )

    assert result["query"].ingredient_name == "Chickpeas"

    assert result["query"].search_term == "Garbanzo Beans"

    assert result["acceptance_result"].accepted_offers == (
        eligible_offer,
    )

    assert result["acceptance_result"].rejected_results == ()

    assert result["search_result"].offers == (
        eligible_offer,
    )

    assert provider.search_products.call_count == 2

    assert embedding_provider.embed.call_count == 2

    assert assessment_llm_provider.generate_structured.call_count == 2

    llm_provider.generate_structured.assert_called_once()

    payload = json.loads(
        llm_provider.generate_structured.call_args
        .kwargs["input_text"]
    )

    assert payload["search_outcome"] == (
        "No acceptable products"
    )

    assert payload["ingredient_name"] == "Chickpeas"

    assert payload["attempted_queries"] == [
        "Chickpeas",
    ]

    assert len(payload["rejected_products"]) == 1

    rejected_product = payload["rejected_products"][0]

    assert rejected_product["product_name"] == "Chickpea Flour"

    assert rejected_product["suitability"] == "incompatible"

    assert rejected_product["suitability_reason"] == (
        "Different product form"
    )

    assert rejected_product["acceptance_reason"] == (
        "Product is incompatible with the requirement"
    )

    assert rejected_product["constraint_verification"] == [
        {
            "attribute": "package_size",
            "expected_value": "500 g",
            "status": "satisfied",
        }
    ]


def test_recovery_preserves_mandatory_constraints(
    graph,
    provider,
    llm_provider,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
):

    original_constraints = initial_state["constraint_set"]

    original_requirement = initial_state["requirement"]

    rejected_offer = replace(
        eligible_offer,
        product=replace(
            eligible_offer.product,
            product_id="test-product-2",
            package_size="1 kg",
        ),
        item_id="test-item-2",
    )

    provider.search_products.side_effect = [
        (rejected_offer,),
        (eligible_offer,),
    ]

    set_assessment(
        assessment_llm_provider,
        "exact_match",
    )

    llm_provider.generate_structured.return_value = (
        SearchRevisionResponse(
            search_term="Garbanzo Beans 500 g",
            reason="Search for the required package size",
        )
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "accepted"

    assert result["constraint_set"] == original_constraints

    assert result["requirement"] == original_requirement

    assert result["acceptance_result"].accepted_offers == (
        eligible_offer,
    )

    payload = json.loads(
        llm_provider.generate_structured.call_args
        .kwargs["input_text"]
    )

    assert payload["mandatory_constraints"] == [
        {
            "attribute": "package_size",
            "expected_value": "500 g",
        }
    ]

    rejected_product = payload["rejected_products"][0]

    assert rejected_product["suitability"] == "exact_match"

    assert rejected_product["constraint_verification"] == [
        {
            "attribute": "package_size",
            "expected_value": "500 g",
            "status": "violated",
        }
    ]

    assert (
        result["verification_results"][0][0].status
        == ConstraintVerificationStatus.SATISFIED
    )

    assert provider.search_products.call_count == 2


def test_recovery_stops_at_maximum_attempts(
    graph,
    provider,
    llm_provider,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
):

    provider.search_products.return_value = (
        eligible_offer,
    )

    set_assessment(
        assessment_llm_provider,
        "incompatible",
    )

    llm_provider.generate_structured.side_effect = [
        SearchRevisionResponse(
            search_term="Garbanzo Beans",
            reason="Alternative search term",
        ),
        SearchRevisionResponse(
            search_term="Garbanzo",
            reason="Shorter search term",
        ),
    ]

    result = graph.invoke(initial_state)

    assert result["status"] == "no_acceptable_products"

    assert result["attempted_queries"] == (
        "Chickpeas",
        "Garbanzo Beans",
        "Garbanzo",
    )

    assert provider.search_products.call_count == 3

    assert llm_provider.generate_structured.call_count == 2

    assert assessment_llm_provider.generate_structured.call_count == 3

    assert result["acceptance_result"].accepted_offers == ()

    assert len(result["acceptance_result"].rejected_results) == 1


def test_recovery_respects_single_attempt_limit(
    search_service,
    provider,
    llm_provider,
    semantic_relevance_service,
    suitability_service,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
):

    graph = build_ingredient_product_search_graph(
        search_service=search_service,
        llm_provider=llm_provider,
        semantic_relevance_service=semantic_relevance_service,
        suitability_service=suitability_service,
        max_attempts=1,
    )

    provider.search_products.return_value = (
        eligible_offer,
    )

    set_assessment(
        assessment_llm_provider,
        "incompatible",
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "no_acceptable_products"

    assert result["attempted_queries"] == (
        "Chickpeas",
    )

    provider.search_products.assert_called_once()

    llm_provider.generate_structured.assert_not_called()

    assessment_llm_provider.generate_structured.assert_called_once()


def test_recovery_respects_five_attempt_limit(
    search_service,
    provider,
    llm_provider,
    semantic_relevance_service,
    suitability_service,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
):

    graph = build_ingredient_product_search_graph(
        search_service=search_service,
        llm_provider=llm_provider,
        semantic_relevance_service=semantic_relevance_service,
        suitability_service=suitability_service,
        max_attempts=5,
    )

    provider.search_products.return_value = (
        eligible_offer,
    )

    set_assessment(
        assessment_llm_provider,
        "incompatible",
    )

    alternative_queries = [
        "Garbanzo Beans",
        "Garbanzo",
        "Whole Chickpeas",
        "Whole Garbanzo Beans",
    ]

    llm_provider.generate_structured.side_effect = [
        SearchRevisionResponse(
            search_term=term,
            reason="Alternative search term",
        )
        for term in alternative_queries
    ]

    result = graph.invoke(
        initial_state,
        config={"recursion_limit": 40},
    )

    assert result["status"] == "no_acceptable_products"

    assert result["attempted_queries"] == (
        "Chickpeas",
        *alternative_queries,
    )

    assert provider.search_products.call_count == 5

    assert llm_provider.generate_structured.call_count == 4

    assert assessment_llm_provider.generate_structured.call_count == 5


def test_recovery_llm_abstains(
    graph,
    provider,
    llm_provider,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
):

    provider.search_products.return_value = (
        eligible_offer,
    )

    set_assessment(
        assessment_llm_provider,
        "uncertain",
    )

    llm_provider.generate_structured.return_value = (
        SearchRevisionResponse(
            search_term=None,
            reason="No suitable alternative query exists",
        )
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "no_acceptable_products"

    assert result["revision_reason"] == (
        "No suitable alternative query exists"
    )

    assert len(result["acceptance_result"].rejected_results) == 1

    provider.search_products.assert_called_once()

    llm_provider.generate_structured.assert_called_once()


@pytest.mark.parametrize(
    "repeated_term",
    [
        "Chickpeas",
        "CHICKPEAS",
        " Chickpeas ",
    ],
)
def test_recovery_rejects_repeated_query(
    graph,
    provider,
    llm_provider,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
    repeated_term,
):

    provider.search_products.return_value = (
        eligible_offer,
    )

    set_assessment(
        assessment_llm_provider,
        "incompatible",
    )

    llm_provider.generate_structured.return_value = (
        SearchRevisionResponse(
            search_term=repeated_term,
            reason="Repeated search",
        )
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "no_acceptable_products"

    assert result["revision_reason"] == (
        "LLM proposed a previously attempted search term"
    )

    assert result["attempted_queries"] == (
        "Chickpeas",
    )

    provider.search_products.assert_called_once()

    llm_provider.generate_structured.assert_called_once()


def test_recovery_revision_provider_failure(
    graph,
    provider,
    llm_provider,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
):

    provider.search_products.return_value = (
        eligible_offer,
    )

    set_assessment(
        assessment_llm_provider,
        "incompatible",
    )

    llm_provider.generate_structured.side_effect = (
        LLMProviderError(
            "Revision service unavailable"
        )
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "revision_failed"

    assert result["revision_reason"] == (
        "LLM query revision failed"
    )

    assert result["acceptance_result"].accepted_offers == ()

    assert len(result["acceptance_result"].rejected_results) == 1

    provider.search_products.assert_called_once()

    llm_provider.generate_structured.assert_called_once()


def test_recovery_rejects_blank_search_term(
    graph,
    provider,
    llm_provider,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
):

    provider.search_products.return_value = (
        eligible_offer,
    )

    set_assessment(
        assessment_llm_provider,
        "incompatible",
    )

    llm_provider.generate_structured.return_value = (
        SearchRevisionResponse(
            search_term="   ",
            reason="Invalid revision",
        )
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "revision_failed"

    assert result["revision_reason"] == (
        "LLM returned a blank search term"
    )

    provider.search_products.assert_called_once()

    llm_provider.generate_structured.assert_called_once()


def test_recovery_clears_results_after_failed_search(
    graph,
    provider,
    llm_provider,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
):

    provider.search_products.side_effect = [
        (eligible_offer,),
        RetailerProviderError("HTTP 503"),
    ]

    set_assessment(
        assessment_llm_provider,
        "incompatible",
    )

    llm_provider.generate_structured.return_value = (
        SearchRevisionResponse(
            search_term="Garbanzo Beans",
            reason="Alternative search term",
        )
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "search_failed"

    assert result["search_result"].failure_reason == "HTTP 503"

    assert result["filter_result"] is None

    assert result["hybrid_result"] is None

    assert result["suitability_result"] is None

    assert_no_acceptance(result)

    assert result["attempted_queries"] == (
        "Chickpeas",
        "Garbanzo Beans",
    )

    assert provider.search_products.call_count == 2

    assessment_llm_provider.generate_structured.assert_called_once()

    llm_provider.generate_structured.assert_called_once()


def test_recovery_shares_attempt_budget_with_discovery(
    graph,
    provider,
    llm_provider,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
):

    provider.search_products.side_effect = [
        (),
        (eligible_offer,),
        (eligible_offer,),
    ]

    set_assessment(
        assessment_llm_provider,
        "incompatible",
    )

    llm_provider.generate_structured.side_effect = [
        SearchRevisionResponse(
            search_term="Garbanzo Beans",
            reason="Alternative ingredient name",
        ),
        SearchRevisionResponse(
            search_term="Garbanzo",
            reason="Alternative after product rejection",
        ),
    ]

    result = graph.invoke(initial_state)

    assert result["status"] == "no_acceptable_products"

    assert result["attempted_queries"] == (
        "Chickpeas",
        "Garbanzo Beans",
        "Garbanzo",
    )

    assert provider.search_products.call_count == 3

    assert llm_provider.generate_structured.call_count == 2

    assert assessment_llm_provider.generate_structured.call_count == 2

    first_payload = json.loads(
        llm_provider.generate_structured.call_args_list[0]
        .kwargs["input_text"]
    )

    second_payload = json.loads(
        llm_provider.generate_structured.call_args_list[1]
        .kwargs["input_text"]
    )

    assert first_payload["search_outcome"] == "No products found"

    assert "rejected_products" not in first_payload

    assert second_payload["search_outcome"] == (
        "No acceptable products"
    )

    assert second_payload["attempted_queries"] == [
        "Chickpeas",
        "Garbanzo Beans",
    ]

    assert len(second_payload["rejected_products"]) == 1


def test_recovery_does_not_reuse_stale_rejection_feedback(
    graph,
    provider,
    llm_provider,
    assessment_llm_provider,
    initial_state,
    eligible_offer,
):

    provider.search_products.side_effect = [
        (eligible_offer,),
        (),
        (eligible_offer,),
    ]

    assessment_llm_provider.generate_structured.side_effect = [
        assessment_response(
            "incompatible",
        ),
        assessment_response(
            "exact_match",
        ),
    ]

    llm_provider.generate_structured.side_effect = [
        SearchRevisionResponse(
            search_term="Garbanzo Beans",
            reason="Alternative after rejection",
        ),
        SearchRevisionResponse(
            search_term="Whole Chickpeas",
            reason="Alternative after empty search",
        ),
    ]

    result = graph.invoke(initial_state)

    assert result["status"] == "accepted"

    assert result["attempted_queries"] == (
        "Chickpeas",
        "Garbanzo Beans",
        "Whole Chickpeas",
    )

    payloads = [
        json.loads(arguments.kwargs["input_text"])
        for arguments in llm_provider.generate_structured.call_args_list
    ]

    assert payloads[0]["search_outcome"] == (
        "No acceptable products"
    )

    assert "rejected_products" in payloads[0]

    assert payloads[1]["search_outcome"] == (
        "No products found"
    )

    assert "rejected_products" not in payloads[1]

    assert result["acceptance_result"].accepted_offers == (
        eligible_offer,
    )

    assert provider.search_products.call_count == 3

    assert llm_provider.generate_structured.call_count == 2

    assert assessment_llm_provider.generate_structured.call_count == 2