import json

from dataclasses import replace
from datetime import datetime, UTC
from decimal import Decimal
from unittest.mock import Mock
from uuid import uuid4

import pytest

from langgraph.checkpoint.memory import (
    InMemorySaver,
)

from langgraph.types import Command

from backend.agents.checkpoint_serializer import (
    PantryPilotCheckpointSerializer,
)

from backend.agents.ingredient_product_search import (
    build_ingredient_product_search_graph,
)

from backend.domain.basket_cost_calculator import (
    BasketRequirement,
    StoreBasketResult,
)

from backend.domain.ingredient_constraint import (
    IngredientConstraint,
    IngredientConstraintSet,
)

from backend.domain.ingredient_product_search import (
    IngredientSearchQuery,
)

from backend.domain.product_acceptance_policy import (
    ProductAcceptanceBatchResult,
    ProductAcceptanceDecision,
)

from backend.domain.product_suitability import (
    ProductSuitability,
)

from backend.integrations.retailers.base import (
    RetailerProvider,
)

from backend.integrations.retailers.models import (
    RetailerLocation,
    RetailerProduct,
    RetailerOffer,
)

from backend.integrations.llm.base import (
    LLMProvider,
)

from backend.integrations.embeddings.base import (
    EmbeddingProvider,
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
def requirement():

    return BasketRequirement(
        ingredient_id=1,
        quantity=Decimal("500"),
        unit="gram",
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
def initial_state(
    requirement,
    location,
):

    return {
        "query": IngredientSearchQuery(
            ingredient_id=1,
            ingredient_name="Long Grain White Rice",
        ),
        "requirement": requirement,
        "constraint_set": IngredientConstraintSet(
            requirement=requirement,
            constraints=(),
            is_confirmed=True,
        ),
        "location": location,
        "limit": 10,
    }


@pytest.fixture
def config():

    return {
        "configurable": {
            "thread_id": str(uuid4()),
        },
        "recursion_limit": 40,
    }


@pytest.fixture
def make_offer(location):

    def factory(
        product_id,
        name,
        package_size="500 g",
        price="3.99",
    ):

        return RetailerOffer(
            product=RetailerProduct(
                retailer="kroger",
                product_id=product_id,
                name=name,
                package_size=package_size,
            ),
            location=location,
            observed_at=datetime.now(UTC),
            regular_price=Decimal(price),
            promotional_price=None,
            currency="USD",
            in_stock=True,
            item_id=product_id,
        )

    return factory


@pytest.fixture
def exact_offer(make_offer):

    return make_offer(
        product_id="100",
        name="Long Grain White Rice",
    )


@pytest.fixture
def substitute_offer(make_offer):

    return make_offer(
        product_id="101",
        name="Medium Grain White Rice",
    )


@pytest.fixture
def another_substitute_offer(make_offer):

    return make_offer(
        product_id="102",
        name="Short Grain White Rice",
        price="4.99",
    )


@pytest.fixture
def incompatible_offer(make_offer):

    return make_offer(
        product_id="103",
        name="White Rice Flour",
    )


@pytest.fixture
def retailer_provider(substitute_offer):

    provider = Mock(
        spec=RetailerProvider,
    )

    provider.retailer_name = "kroger"

    provider.search_products.return_value = (
        substitute_offer,
    )

    return provider


@pytest.fixture
def revision_llm_provider():

    return Mock(
        spec=LLMProvider,
    )


@pytest.fixture
def embedding_provider():

    provider = Mock(
        spec=EmbeddingProvider,
    )

    provider.provider_name = "test-provider"

    provider.model_name = "test-embedding-model"

    provider.embed.side_effect = lambda texts: tuple(
        (1.0, 0.0)
        for _ in texts
    )

    return provider


@pytest.fixture
def assessment_llm_provider():

    provider = Mock(
        spec=LLMProvider,
    )

    provider.provider_name = "test-provider"

    provider.model_name = "test-llm-model"

    return provider


@pytest.fixture
def configure_assessments(
    assessment_llm_provider,
):

    def configure(classifications):

        def generate_assessments(
            *,
            instructions,
            input_text,
            response_model,
        ):

            payload = json.loads(
                input_text
            )

            return ProductSuitabilityBatchResponse(
                assessments=[
                    {
                        "candidate_id": candidate[
                            "candidate_id"
                        ],
                        "suitability": classifications[
                            candidate["product_name"]
                        ],
                        "reason": "Controlled suitability assessment",
                        "proposed_evidence": [],
                    }
                    for candidate in payload[
                        "candidates"
                    ]
                ],
            )

        assessment_llm_provider.generate_structured.side_effect = (
            generate_assessments
        )

    return configure


@pytest.fixture
def graph(
    retailer_provider,
    revision_llm_provider,
    embedding_provider,
    assessment_llm_provider,
    configure_assessments,
    substitute_offer,
):

    configure_assessments(
        {
            substitute_offer.product.name: (
                "potential_substitute"
            ),
        }
    )

    return build_ingredient_product_search_graph(
        search_service=IngredientProductSearchService(
            provider=retailer_provider,
        ),
        llm_provider=revision_llm_provider,
        semantic_relevance_service=(
            SemanticProductRelevanceService(
                embedding_provider=embedding_provider,
            )
        ),
        suitability_service=ProductSuitabilityService(
            llm_provider=assessment_llm_provider,
        ),
        max_attempts=1,
        checkpointer=InMemorySaver(serde=PantryPilotCheckpointSerializer()),
    )


# ============================================================
# Test helpers
# ============================================================


def get_interrupt_payload(result):

    assert "__interrupt__" in result

    interrupts = result["__interrupt__"]

    assert len(interrupts) == 1

    return interrupts[0].value


def get_candidate_id(
    payload,
    product_id,
):

    return next(
        candidate["candidate_id"]
        for candidate in payload["candidates"]
        if candidate["product_id"] == product_id
    )


def approve_candidate(
    graph,
    config,
    candidate_id,
):

    return graph.invoke(
        Command(
            resume={
                "candidate_id": candidate_id,
            }
        ),
        config=config,
    )


# ============================================================
# Interrupt behavior
# ============================================================


def test_potential_substitute_interrupts_graph(
    graph,
    initial_state,
    config,
):

    result = graph.invoke(
        initial_state,
        config=config,
    )

    assert result["status"] == "approval_required"

    assert "__interrupt__" in result

    assert "store_basket_result" not in result

    assert result[
        "acceptance_result"
    ].accepted_offers == ()


def test_interrupt_contains_product_information(
    graph,
    initial_state,
    config,
    substitute_offer,
):

    result = graph.invoke(
        initial_state,
        config=config,
    )

    payload = get_interrupt_payload(
        result
    )

    assert payload["type"] == (
        "substitute_approval"
    )

    assert payload["ingredient_name"] == (
        "Long Grain White Rice"
    )

    assert payload["required_quantity"] == "500"

    assert payload["required_unit"] == "gram"

    assert payload["store"] == "Test Store"

    assert len(payload["candidates"]) == 1

    candidate = payload["candidates"][0]

    assert candidate["candidate_id"] == 1

    assert candidate["product_id"] == (
        substitute_offer.product.product_id
    )

    assert candidate["product_name"] == (
        substitute_offer.product.name
    )

    assert candidate["package_size"] == "500 g"

    assert candidate["regular_price"] == "3.99"

    assert candidate["currency"] == "USD"

    assert candidate["reason"]


def test_checkpoint_contains_pending_approval(
    graph,
    initial_state,
    config,
):

    graph.invoke(
        initial_state,
        config=config,
    )

    snapshot = graph.get_state(
        config
    )

    assert snapshot.next == (
        "request_substitute_approval",
    )

    assert snapshot.values["status"] == (
        "approval_required"
    )

    assert snapshot.values["requirement"] == (
        initial_state["requirement"]
    )

    assert snapshot.values["constraint_set"] == (
        initial_state["constraint_set"]
    )


def test_checkpoint_preserves_domain_models(
    graph,
    initial_state,
    config,
):

    graph.invoke(
        initial_state,
        config=config,
    )

    snapshot = graph.get_state(
        config
    )

    acceptance_result = (
        snapshot.values["acceptance_result"]
    )

    assert isinstance(
        acceptance_result,
        ProductAcceptanceBatchResult,
    )

    pending = (
        acceptance_result.approval_required_results[0]
    )

    assert isinstance(
        pending.decision,
        ProductAcceptanceDecision,
    )

    assert isinstance(
        pending.suitability,
        ProductSuitability,
    )

    assert pending.requirement == (
        initial_state["requirement"]
    )

    assert (
        pending.decision
        == ProductAcceptanceDecision.REQUIRES_APPROVAL
    )


# ============================================================
# Human approval
# ============================================================


def test_approve_substitute_and_resume(
    graph,
    initial_state,
    config,
    substitute_offer,
):

    interrupted = graph.invoke(
        initial_state,
        config=config,
    )

    payload = get_interrupt_payload(
        interrupted
    )

    candidate_id = get_candidate_id(
        payload,
        substitute_offer.product.product_id,
    )

    result = approve_candidate(
        graph,
        config,
        candidate_id,
    )

    assert result["status"] == "accepted"

    assert "__interrupt__" not in result

    assert graph.get_state(config).next == ()

    batch = result["acceptance_result"]

    assert len(batch.accepted_results) == 1

    assert (
        batch.accepted_results[0].decision
        == ProductAcceptanceDecision.APPROVED_SUBSTITUTE
    )

    assert batch.accepted_offers == (
        substitute_offer,
    )


def test_approved_substitute_calculates_basket(
    graph,
    initial_state,
    config,
    substitute_offer,
):

    graph.invoke(
        initial_state,
        config=config,
    )

    result = approve_candidate(
        graph,
        config,
        1,
    )

    basket = result["store_basket_result"]

    assert isinstance(
        basket,
        StoreBasketResult,
    )

    assert basket.is_complete is True

    assert len(basket.purchases) == 1

    purchase = basket.purchases[0]

    assert purchase.requirement == (
        initial_state["requirement"]
    )

    assert purchase.offer == substitute_offer

    assert purchase.purchase.package_count == 1

    assert purchase.purchase.total_cost == (
        Decimal("3.99")
    )

    assert basket.total_cost == Decimal("3.99")


def test_approval_does_not_repeat_external_calls(
    graph,
    initial_state,
    config,
    retailer_provider,
    embedding_provider,
    assessment_llm_provider,
    revision_llm_provider,
):

    graph.invoke(
        initial_state,
        config=config,
    )

    retailer_provider.search_products.assert_called_once()

    embedding_provider.embed.assert_called_once()

    assessment_llm_provider.generate_structured.assert_called_once()

    result = approve_candidate(
        graph,
        config,
        1,
    )

    assert result["status"] == "accepted"

    retailer_provider.search_products.assert_called_once()

    embedding_provider.embed.assert_called_once()

    assessment_llm_provider.generate_structured.assert_called_once()

    revision_llm_provider.generate_structured.assert_not_called()


def test_approved_substitute_preserves_assessment(
    graph,
    initial_state,
    config,
):

    initial_result = graph.invoke(
        initial_state,
        config=config,
    )

    original_batch = (
        initial_result["acceptance_result"]
    )

    result = approve_candidate(
        graph,
        config,
        1,
    )

    updated_batch = result["acceptance_result"]

    assert tuple(
        item.assessment
        for item in original_batch.results
    ) == tuple(
        item.assessment
        for item in updated_batch.results
    )

    assert (
        updated_batch.accepted_results[0]
        .suitability
        == ProductSuitability.POTENTIAL_SUBSTITUTE
    )


# ============================================================
# Human rejection
# ============================================================


def test_decline_all_substitutes(
    graph,
    initial_state,
    config,
):

    graph.invoke(
        initial_state,
        config=config,
    )

    result = approve_candidate(
        graph,
        config,
        None,
    )

    assert result["status"] == (
        "no_acceptable_products"
    )

    assert "__interrupt__" not in result

    assert result[
        "acceptance_result"
    ].accepted_offers == ()

    assert result[
        "acceptance_result"
    ].approval_required_results == ()

    assert len(
        result["acceptance_result"].rejected_results
    ) == 1

    assert "store_basket_result" not in result

    assert graph.get_state(config).next == ()


def test_decline_does_not_revise_query(
    graph,
    initial_state,
    config,
    revision_llm_provider,
    retailer_provider,
):

    graph.invoke(
        initial_state,
        config=config,
    )

    approve_candidate(
        graph,
        config,
        None,
    )

    revision_llm_provider.generate_structured.assert_not_called()

    retailer_provider.search_products.assert_called_once()


# ============================================================
# Multiple pending substitutes
# ============================================================


def test_multiple_pending_substitutes(
    graph,
    initial_state,
    config,
    retailer_provider,
    configure_assessments,
    substitute_offer,
    another_substitute_offer,
):

    retailer_provider.search_products.return_value = (
        substitute_offer,
        another_substitute_offer,
    )

    configure_assessments(
        {
            substitute_offer.product.name: (
                "potential_substitute"
            ),
            another_substitute_offer.product.name: (
                "potential_substitute"
            ),
        }
    )

    result = graph.invoke(
        initial_state,
        config=config,
    )

    payload = get_interrupt_payload(
        result
    )

    assert len(payload["candidates"]) == 2

    assert {
        candidate["product_id"]
        for candidate in payload["candidates"]
    } == {
        "101",
        "102",
    }


def test_only_selected_substitute_is_approved(
    graph,
    initial_state,
    config,
    retailer_provider,
    configure_assessments,
    substitute_offer,
    another_substitute_offer,
):

    retailer_provider.search_products.return_value = (
        substitute_offer,
        another_substitute_offer,
    )

    configure_assessments(
        {
            substitute_offer.product.name: (
                "potential_substitute"
            ),
            another_substitute_offer.product.name: (
                "potential_substitute"
            ),
        }
    )

    interrupted = graph.invoke(
        initial_state,
        config=config,
    )

    payload = get_interrupt_payload(
        interrupted
    )

    selected_candidate_id = get_candidate_id(
        payload,
        "102",
    )

    result = approve_candidate(
        graph,
        config,
        selected_candidate_id,
    )

    batch = result["acceptance_result"]

    assert len(batch.accepted_results) == 1

    assert len(batch.rejected_results) == 1

    assert batch.approval_required_results == ()

    assert batch.accepted_offers == (
        another_substitute_offer,
    )

    assert batch.rejected_results[0].offer == (
        substitute_offer
    )

    assert result[
        "store_basket_result"
    ].total_cost == Decimal("4.99")


def test_decline_multiple_substitutes(
    graph,
    initial_state,
    config,
    retailer_provider,
    configure_assessments,
    substitute_offer,
    another_substitute_offer,
):

    retailer_provider.search_products.return_value = (
        substitute_offer,
        another_substitute_offer,
    )

    configure_assessments(
        {
            substitute_offer.product.name: (
                "potential_substitute"
            ),
            another_substitute_offer.product.name: (
                "potential_substitute"
            ),
        }
    )

    graph.invoke(
        initial_state,
        config=config,
    )

    result = approve_candidate(
        graph,
        config,
        None,
    )

    batch = result["acceptance_result"]

    assert batch.accepted_offers == ()

    assert batch.approval_required_results == ()

    assert len(batch.rejected_results) == 2

    assert result["status"] == (
        "no_acceptable_products"
    )


# ============================================================
# Invalid human responses
# ============================================================


@pytest.mark.parametrize(
    "response",
    [
        {"candidate_id": 999},
        {"candidate_id": 0},
        {"candidate_id": -1},
        {"candidate_id": True},
        {"candidate_id": False},
        {"candidate_id": "1"},
        {"candidate_id": 1.0},
        {"candidate_id": []},
        {"candidate_id": {}},
        {},
        {"approved": True},
        {"candidate_id": 1, "approved": True},
        "approve",
        True,
        1,
        [],
    ],
)
def test_invalid_human_response_requests_approval_again(
    graph,
    initial_state,
    config,
    response,
):

    initial_result = graph.invoke(
        initial_state,
        config=config,
    )

    interrupt_id = (
        initial_result["__interrupt__"][0].id
    )

    result = graph.invoke(
        Command(
            resume={
                interrupt_id: response,
            }
        ),
        config=config,
    )

    payload = get_interrupt_payload(
        result
    )

    assert "error" in payload

    assert result["status"] == (
        "approval_required"
    )

    assert result[
        "acceptance_result"
    ].accepted_offers == ()

    assert "store_basket_result" not in result

    assert graph.get_state(config).next == (
        "request_substitute_approval",
    )


def test_valid_response_after_invalid_response(
    graph,
    initial_state,
    config,
):

    graph.invoke(
        initial_state,
        config=config,
    )

    invalid_result = graph.invoke(
        Command(
            resume={
                "candidate_id": 999,
            }
        ),
        config=config,
    )

    assert "__interrupt__" in invalid_result

    result = approve_candidate(
        graph,
        config,
        1,
    )

    assert result["status"] == "accepted"

    assert result[
        "store_basket_result"
    ].is_complete is True


def test_invalid_response_followed_by_decline(
    graph,
    initial_state,
    config,
):

    graph.invoke(
        initial_state,
        config=config,
    )

    graph.invoke(
        Command(
            resume={
                "candidate_id": 999,
            }
        ),
        config=config,
    )

    result = approve_candidate(
        graph,
        config,
        None,
    )

    assert result["status"] == (
        "no_acceptable_products"
    )

    assert "__interrupt__" not in result

    assert result[
        "acceptance_result"
    ].accepted_offers == ()


# ============================================================
# Exact match behavior
# ============================================================


def test_exact_match_does_not_interrupt(
    graph,
    initial_state,
    config,
    retailer_provider,
    configure_assessments,
    exact_offer,
):

    retailer_provider.search_products.return_value = (
        exact_offer,
    )

    configure_assessments(
        {
            exact_offer.product.name: "exact_match",
        }
    )

    result = graph.invoke(
        initial_state,
        config=config,
    )

    assert "__interrupt__" not in result

    assert result["status"] == "accepted"

    assert result[
        "store_basket_result"
    ].is_complete is True

    assert result[
        "acceptance_result"
    ].accepted_offers == (
        exact_offer,
    )

    assert graph.get_state(config).next == ()


def test_exact_match_takes_priority_over_substitute(
    graph,
    initial_state,
    config,
    retailer_provider,
    configure_assessments,
    exact_offer,
    substitute_offer,
):

    retailer_provider.search_products.return_value = (
        substitute_offer,
        exact_offer,
    )

    configure_assessments(
        {
            exact_offer.product.name: "exact_match",
            substitute_offer.product.name: (
                "potential_substitute"
            ),
        }
    )

    result = graph.invoke(
        initial_state,
        config=config,
    )

    assert "__interrupt__" not in result

    assert result["status"] == "accepted"

    assert result[
        "acceptance_result"
    ].accepted_offers == (
        exact_offer,
    )

    assert result[
        "store_basket_result"
    ].purchases[0].offer == exact_offer


# ============================================================
# Mandatory constraint guardrails
# ============================================================


def test_verified_constraint_allows_approval_request(
    graph,
    initial_state,
    config,
    requirement,
):

    initial_state["constraint_set"] = (
        IngredientConstraintSet(
            requirement=requirement,
            constraints=(
                IngredientConstraint(
                    attribute="package_size",
                    expected_value="500 g",
                ),
            ),
            is_confirmed=True,
        )
    )

    result = graph.invoke(
        initial_state,
        config=config,
    )

    assert result["status"] == (
        "approval_required"
    )

    payload = get_interrupt_payload(
        result
    )

    assert len(payload["candidates"]) == 1

    resolved = approve_candidate(
        graph,
        config,
        1,
    )

    assert resolved["status"] == "accepted"

    assert resolved[
        "constraint_set"
    ] == initial_state["constraint_set"]


def test_missing_mandatory_evidence_prevents_approval(
    graph,
    initial_state,
    config,
    requirement,
):

    initial_state["constraint_set"] = (
        IngredientConstraintSet(
            requirement=requirement,
            constraints=(
                IngredientConstraint(
                    attribute="organic",
                    expected_value="true",
                ),
            ),
            is_confirmed=True,
        )
    )

    result = graph.invoke(
        initial_state,
        config=config,
    )

    assert "__interrupt__" not in result

    assert result["status"] == (
        "no_acceptable_products"
    )

    batch = result["acceptance_result"]

    assert batch.accepted_offers == ()

    assert batch.approval_required_results == ()

    assert len(batch.rejected_results) == 1


def test_violated_constraint_prevents_approval(
    graph,
    initial_state,
    config,
    requirement,
):

    initial_state["constraint_set"] = (
        IngredientConstraintSet(
            requirement=requirement,
            constraints=(
                IngredientConstraint(
                    attribute="package_size",
                    expected_value="1 kg",
                ),
            ),
            is_confirmed=True,
        )
    )

    result = graph.invoke(
        initial_state,
        config=config,
    )

    assert "__interrupt__" not in result

    assert result["status"] == (
        "no_acceptable_products"
    )

    assert result[
        "acceptance_result"
    ].approval_required_results == ()


def test_unconfirmed_constraints_prevent_approval(
    graph,
    initial_state,
    config,
    retailer_provider,
):

    initial_state["constraint_set"] = replace(
        initial_state["constraint_set"],
        is_confirmed=False,
    )

    result = graph.invoke(
        initial_state,
        config=config,
    )

    assert "__interrupt__" not in result

    assert result["status"] == (
        "constraints_unconfirmed"
    )

    retailer_provider.search_products.assert_not_called()


def test_incompatible_offer_is_not_presented_for_approval(
    graph,
    initial_state,
    config,
    retailer_provider,
    configure_assessments,
    substitute_offer,
    incompatible_offer,
):

    retailer_provider.search_products.return_value = (
        substitute_offer,
        incompatible_offer,
    )

    configure_assessments(
        {
            substitute_offer.product.name: (
                "potential_substitute"
            ),
            incompatible_offer.product.name: (
                "incompatible"
            ),
        }
    )

    result = graph.invoke(
        initial_state,
        config=config,
    )

    payload = get_interrupt_payload(
        result
    )

    assert {
        candidate["product_id"]
        for candidate in payload["candidates"]
    } == {"101"}


# ============================================================
# Independent workflow threads
# ============================================================


def test_independent_workflow_threads(
    graph,
    initial_state,
):

    first_config = {
        "configurable": {
            "thread_id": str(uuid4()),
        },
    }

    second_config = {
        "configurable": {
            "thread_id": str(uuid4()),
        },
    }

    first_result = graph.invoke(
        initial_state,
        config=first_config,
    )

    second_result = graph.invoke(
        initial_state,
        config=second_config,
    )

    assert "__interrupt__" in first_result

    assert "__interrupt__" in second_result

    approved_result = approve_candidate(
        graph,
        first_config,
        1,
    )

    assert approved_result["status"] == "accepted"

    second_snapshot = graph.get_state(
        second_config
    )

    assert second_snapshot.values["status"] == (
        "approval_required"
    )

    assert second_snapshot.next == (
        "request_substitute_approval",
    )

    declined_result = approve_candidate(
        graph,
        second_config,
        None,
    )

    assert declined_result["status"] == (
        "no_acceptable_products"
    )

    assert graph.get_state(
        first_config
    ).values["status"] == "accepted"

    assert graph.get_state(
        second_config
    ).next == ()


# ============================================================
# Backward compatibility
# ============================================================


def test_graph_without_checkpointer_returns_pending_status(
    initial_state,
    retailer_provider,
    revision_llm_provider,
    embedding_provider,
    assessment_llm_provider,
    configure_assessments,
    substitute_offer,
):

    configure_assessments(
        {
            substitute_offer.product.name: (
                "potential_substitute"
            ),
        }
    )

    graph = build_ingredient_product_search_graph(
        search_service=IngredientProductSearchService(
            provider=retailer_provider,
        ),
        llm_provider=revision_llm_provider,
        semantic_relevance_service=(
            SemanticProductRelevanceService(
                embedding_provider=embedding_provider,
            )
        ),
        suitability_service=ProductSuitabilityService(
            llm_provider=assessment_llm_provider,
        ),
        max_attempts=1,
    )

    result = graph.invoke(
        initial_state
    )

    assert result["status"] == (
        "approval_required"
    )

    assert "__interrupt__" not in result

    assert result[
        "acceptance_result"
    ].accepted_offers == ()

    assert "store_basket_result" not in result