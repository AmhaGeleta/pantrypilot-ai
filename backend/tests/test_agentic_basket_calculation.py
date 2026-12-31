import json

from dataclasses import replace
from datetime import datetime, UTC
from decimal import Decimal
from unittest.mock import Mock

import pytest

from backend.agents.ingredient_product_search import (
    SearchRevisionResponse,
    build_ingredient_product_search_graph,
)

from backend.domain.basket_cost_calculator import (
    BasketRequirement,
    BasketItemPurchase,
    StoreBasketResult,
)

from backend.domain.ingredient_constraint import (
    IngredientConstraint,
    IngredientConstraintSet,
)

from backend.domain.constraint_verification import (
    ConstraintVerificationStatus,
)

from backend.domain.ingredient_product_search import (
    IngredientSearchQuery,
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
def classifications():

    return {}


@pytest.fixture
def assessment_llm_provider(classifications):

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
                    "suitability": classifications.get(
                        candidate["product_name"],
                        "exact_match",
                    ),
                    "reason": "Simulated suitability assessment",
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

    return RetailerOffer(
        product=RetailerProduct(
            retailer="kroger",
            product_id="test-product-1",
            name="Chickpeas",
            package_size="500 g",
        ),
        location=initial_state["location"],
        regular_price=Decimal("2.99"),
        promotional_price=None,
        currency="USD",
        in_stock=True,
        item_id="test-item-1",
        observed_at=datetime(
            2026,
            1,
            1,
            tzinfo=UTC,
        ),
    )


@pytest.fixture
def graph(
    provider,
    llm_provider,
    embedding_provider,
    assessment_llm_provider,
):

    search_service = IngredientProductSearchService(
        provider=provider,
    )

    semantic_relevance_service = (
        SemanticProductRelevanceService(
            embedding_provider=embedding_provider,
        )
    )

    suitability_service = ProductSuitabilityService(
        llm_provider=assessment_llm_provider,
    )

    return build_ingredient_product_search_graph(
        search_service=search_service,
        llm_provider=llm_provider,
        semantic_relevance_service=semantic_relevance_service,
        suitability_service=suitability_service,
        max_attempts=3,
    )


def make_candidate(
    eligible_offer,
    *,
    product_id,
    name,
    price,
):

    return replace(
        eligible_offer,
        product=replace(
            eligible_offer.product,
            product_id=product_id,
            name=name,
        ),
        regular_price=Decimal(price),
        item_id=f"item-{product_id}",
    )


# ============================================================
# Successful basket calculation
# ============================================================


def test_successful_agentic_basket_calculation(
    graph,
    provider,
    initial_state,
    eligible_offer,
    llm_provider,
):

    provider.search_products.return_value = (
        eligible_offer,
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "accepted"

    assert "store_basket_result" in result

    basket = result["store_basket_result"]

    assert isinstance(
        basket,
        StoreBasketResult,
    )

    assert basket.location == initial_state["location"]

    assert basket.currency == "USD"

    assert basket.is_complete is True

    assert basket.unfulfilled_items == ()

    assert len(basket.purchases) == 1

    assert basket.subtotal == Decimal("2.99")

    assert basket.total_cost == Decimal("2.99")

    purchase = basket.purchases[0]

    assert isinstance(
        purchase,
        BasketItemPurchase,
    )

    assert purchase.requirement == (
        initial_state["requirement"]
    )

    assert purchase.offer == eligible_offer

    assert purchase.purchase.package_count == 1

    assert purchase.purchase.purchased_quantity == (
        Decimal("500")
    )

    assert purchase.purchase.surplus_quantity == (
        Decimal("0")
    )

    assert purchase.purchase.total_cost == (
        Decimal("2.99")
    )

    provider.search_products.assert_called_once()

    llm_provider.generate_structured.assert_not_called()


def test_selects_cheapest_accepted_product(
    graph,
    provider,
    initial_state,
    eligible_offer,
):

    expensive_offer = make_candidate(
        eligible_offer,
        product_id="expensive-product",
        name="Chickpeas Brand A",
        price="5.00",
    )

    cheap_offer = make_candidate(
        eligible_offer,
        product_id="cheap-product",
        name="Chickpeas Brand B",
        price="2.00",
    )

    provider.search_products.return_value = (
        expensive_offer,
        eligible_offer,
        cheap_offer,
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "accepted"

    acceptance_result = result["acceptance_result"]

    assert len(
        acceptance_result.accepted_offers
    ) == 3

    basket = result["store_basket_result"]

    assert basket.is_complete is True

    assert len(basket.purchases) == 1

    assert basket.purchases[0].offer == cheap_offer

    assert basket.total_cost == Decimal("2.00")


def test_calculates_multiple_packages(
    graph,
    provider,
    initial_state,
    eligible_offer,
):

    requirement = replace(
        initial_state["requirement"],
        quantity=Decimal("1200"),
    )

    state = {
        **initial_state,
        "requirement": requirement,
        "constraint_set": replace(
            initial_state["constraint_set"],
            requirement=requirement,
        ),
    }

    provider.search_products.return_value = (
        eligible_offer,
    )

    result = graph.invoke(state)

    assert result["status"] == "accepted"

    basket = result["store_basket_result"]

    assert basket.is_complete is True

    purchase = basket.purchases[0]

    assert purchase.requirement == requirement

    assert purchase.purchase.package_count == 3

    assert purchase.purchase.purchased_quantity == (
        Decimal("1500")
    )

    assert purchase.purchase.surplus_quantity == (
        Decimal("300")
    )

    assert purchase.purchase.total_cost == (
        Decimal("8.97")
    )

    assert basket.total_cost == Decimal("8.97")


def test_uses_promotional_price(
    graph,
    provider,
    initial_state,
    eligible_offer,
):

    promotional_offer = replace(
        eligible_offer,
        regular_price=Decimal("4.99"),
        promotional_price=Decimal("2.49"),
    )

    provider.search_products.return_value = (
        promotional_offer,
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "accepted"

    basket = result["store_basket_result"]

    assert basket.is_complete is True

    assert basket.purchases[0].offer == (
        promotional_offer
    )

    assert basket.total_cost == Decimal("2.49")


def test_allows_unknown_stock(
    graph,
    provider,
    initial_state,
    eligible_offer,
):

    unknown_stock_offer = replace(
        eligible_offer,
        in_stock=None,
    )

    provider.search_products.return_value = (
        unknown_stock_offer,
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "accepted"

    basket = result["store_basket_result"]

    assert basket.is_complete is True

    assert basket.purchases[0].offer == (
        unknown_stock_offer
    )

    assert basket.total_cost == Decimal("2.99")


# ============================================================
# Product acceptance guardrails
# ============================================================


def test_cheaper_rejected_product_is_not_selected(
    graph,
    provider,
    initial_state,
    eligible_offer,
    classifications,
):

    rejected_offer = make_candidate(
        eligible_offer,
        product_id="rejected-product",
        name="Chickpea Flour",
        price="0.50",
    )

    classifications[rejected_offer.product.name] = (
        "incompatible"
    )

    provider.search_products.return_value = (
        rejected_offer,
        eligible_offer,
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "accepted"

    batch = result["acceptance_result"]

    assert len(batch.accepted_results) == 1

    assert len(batch.rejected_results) == 1

    assert batch.accepted_offers == (
        eligible_offer,
    )

    assert batch.rejected_results[0].offer == (
        rejected_offer
    )

    basket = result["store_basket_result"]

    assert basket.purchases[0].offer == eligible_offer

    assert basket.total_cost == Decimal("2.99")


def test_cheaper_unapproved_substitute_is_not_selected(
    graph,
    provider,
    initial_state,
    eligible_offer,
    classifications,
):

    substitute_offer = make_candidate(
        eligible_offer,
        product_id="substitute-product",
        name="Chickpeas Alternative",
        price="0.99",
    )

    classifications[substitute_offer.product.name] = (
        "potential_substitute"
    )

    provider.search_products.return_value = (
        substitute_offer,
        eligible_offer,
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "accepted"

    batch = result["acceptance_result"]

    assert len(batch.accepted_results) == 1

    assert len(batch.approval_required_results) == 1

    assert batch.approval_required_results[0].offer == (
        substitute_offer
    )

    basket = result["store_basket_result"]

    assert basket.purchases[0].offer == eligible_offer

    assert basket.total_cost == Decimal("2.99")


def test_mixed_acceptance_calculates_only_accepted_offers(
    graph,
    provider,
    initial_state,
    eligible_offer,
    classifications,
):

    cheaper_accepted_offer = make_candidate(
        eligible_offer,
        product_id="accepted-product",
        name="Chickpeas Brand B",
        price="2.00",
    )

    substitute_offer = make_candidate(
        eligible_offer,
        product_id="substitute-product",
        name="Chickpeas Alternative",
        price="1.00",
    )

    rejected_offer = make_candidate(
        eligible_offer,
        product_id="rejected-product",
        name="Chickpea Flour",
        price="0.50",
    )

    classifications.update({
        substitute_offer.product.name: "potential_substitute",
        rejected_offer.product.name: "incompatible",
    })

    provider.search_products.return_value = (
        rejected_offer,
        substitute_offer,
        eligible_offer,
        cheaper_accepted_offer,
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "accepted"

    batch = result["acceptance_result"]

    assert len(batch.accepted_results) == 2

    assert len(batch.approval_required_results) == 1

    assert len(batch.rejected_results) == 1

    basket = result["store_basket_result"]

    assert basket.is_complete is True

    assert len(basket.purchases) == 1

    assert basket.purchases[0].offer == (
        cheaper_accepted_offer
    )

    assert basket.total_cost == Decimal("2.00")


def test_constraint_violation_prevents_basket_calculation(
    graph,
    provider,
    initial_state,
    eligible_offer,
):

    state = {
        **initial_state,
        "constraint_set": replace(
            initial_state["constraint_set"],
            constraints=(
                IngredientConstraint(
                    attribute="package_size",
                    expected_value="750 g",
                ),
            ),
        ),
    }

    provider.search_products.return_value = (
        eligible_offer,
    )

    result = graph.invoke(state)

    assert result["status"] == (
        "no_acceptable_products"
    )

    assert result["acceptance_result"].accepted_offers == ()

    assert result["verification_results"][0][0].status == (
        ConstraintVerificationStatus.VIOLATED
    )

    assert "store_basket_result" not in result


def test_missing_constraint_evidence_prevents_calculation(
    graph,
    provider,
    initial_state,
    eligible_offer,
):

    state = {
        **initial_state,
        "constraint_set": replace(
            initial_state["constraint_set"],
            constraints=(
                IngredientConstraint(
                    attribute="organic",
                    expected_value="true",
                ),
            ),
        ),
    }

    provider.search_products.return_value = (
        eligible_offer,
    )

    result = graph.invoke(state)

    assert result["status"] == (
        "no_acceptable_products"
    )

    assert result["acceptance_result"].accepted_offers == ()

    assert result["verification_results"][0][0].status == (
        ConstraintVerificationStatus.UNVERIFIED
    )

    assert "store_basket_result" not in result


# ============================================================
# Unsuccessful search and acceptance outcomes
# ============================================================


@pytest.mark.parametrize(
    "suitability, expected_status",
    [
        (
            "potential_substitute",
            "approval_required",
        ),
        (
            "incompatible",
            "no_acceptable_products",
        ),
        (
            "uncertain",
            "no_acceptable_products",
        ),
    ],
)
def test_nonaccepted_products_skip_basket_calculation(
    graph,
    provider,
    initial_state,
    eligible_offer,
    classifications,
    suitability,
    expected_status,
):

    classifications[eligible_offer.product.name] = (
        suitability
    )

    provider.search_products.return_value = (
        eligible_offer,
    )

    result = graph.invoke(initial_state)

    assert result["status"] == expected_status

    assert result["acceptance_result"].accepted_offers == ()

    assert "store_basket_result" not in result


def test_empty_search_skips_basket_calculation(
    graph,
    provider,
    initial_state,
    assessment_llm_provider,
    embedding_provider,
):

    provider.search_products.return_value = ()

    result = graph.invoke(initial_state)

    assert result["status"] == "search_exhausted"

    assert "store_basket_result" not in result

    embedding_provider.embed.assert_not_called()

    assessment_llm_provider.generate_structured.assert_not_called()


def test_retailer_failure_skips_basket_calculation(
    graph,
    provider,
    initial_state,
    assessment_llm_provider,
    embedding_provider,
):

    provider.search_products.side_effect = (
        RetailerProviderError(
            "HTTP 503"
        )
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "search_failed"

    assert "store_basket_result" not in result

    embedding_provider.embed.assert_not_called()

    assessment_llm_provider.generate_structured.assert_not_called()


def test_embedding_failure_skips_basket_calculation(
    graph,
    provider,
    initial_state,
    eligible_offer,
    embedding_provider,
    assessment_llm_provider,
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

    assert "store_basket_result" not in result

    assessment_llm_provider.generate_structured.assert_not_called()


def test_assessment_failure_skips_basket_calculation(
    graph,
    provider,
    initial_state,
    eligible_offer,
    assessment_llm_provider,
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

    assert "store_basket_result" not in result


def test_unconfirmed_constraints_skip_basket_calculation(
    graph,
    provider,
    initial_state,
    embedding_provider,
    assessment_llm_provider,
    llm_provider,
):

    state = {
        **initial_state,
        "constraint_set": replace(
            initial_state["constraint_set"],
            is_confirmed=False,
        ),
    }

    result = graph.invoke(state)

    assert result["status"] == (
        "constraints_unconfirmed"
    )

    assert "store_basket_result" not in result

    provider.search_products.assert_not_called()

    embedding_provider.embed.assert_not_called()

    assessment_llm_provider.generate_structured.assert_not_called()

    llm_provider.generate_structured.assert_not_called()


# ============================================================
# Agentic search recovery and basket calculation
# ============================================================


def test_successful_query_revision_calculates_basket(
    graph,
    provider,
    initial_state,
    eligible_offer,
    llm_provider,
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

    assert result["attempted_queries"] == (
        "Chickpeas",
        "Garbanzo Beans",
    )

    assert result["query"].ingredient_name == "Chickpeas"

    assert result["query"].search_term == "Garbanzo Beans"

    assert result["requirement"] == (
        initial_state["requirement"]
    )

    assert result["constraint_set"] == (
        initial_state["constraint_set"]
    )

    basket = result["store_basket_result"]

    assert basket.is_complete is True

    assert basket.purchases[0].offer == revised_offer

    assert basket.total_cost == Decimal("2.99")

    assert provider.search_products.call_count == 2

    llm_provider.generate_structured.assert_called_once()


def test_recovery_after_rejected_product_calculates_basket(
    graph,
    provider,
    initial_state,
    eligible_offer,
    classifications,
    llm_provider,
):

    rejected_offer = make_candidate(
        eligible_offer,
        product_id="rejected-product",
        name="Chickpea Flour",
        price="0.50",
    )

    revised_offer = make_candidate(
        eligible_offer,
        product_id="accepted-product",
        name="Garbanzo Beans",
        price="2.50",
    )

    classifications[rejected_offer.product.name] = (
        "incompatible"
    )

    provider.search_products.side_effect = [
        (rejected_offer,),
        (revised_offer,),
    ]

    llm_provider.generate_structured.return_value = (
        SearchRevisionResponse(
            search_term="Garbanzo Beans",
            reason="Search for an equivalent ingredient",
        )
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "accepted"

    assert result["attempted_queries"] == (
        "Chickpeas",
        "Garbanzo Beans",
    )

    assert result["acceptance_result"].accepted_offers == (
        revised_offer,
    )

    basket = result["store_basket_result"]

    assert basket.is_complete is True

    assert basket.purchases[0].offer == revised_offer

    assert basket.total_cost == Decimal("2.50")

    assert provider.search_products.call_count == 2

    llm_provider.generate_structured.assert_called_once()


# ============================================================
# State preservation
# ============================================================


def test_calculation_preserves_previous_state(
    graph,
    provider,
    initial_state,
    eligible_offer,
):

    provider.search_products.return_value = (
        eligible_offer,
    )

    result = graph.invoke(initial_state)

    assert result["status"] == "accepted"

    assert result["search_result"] is not None

    assert result["filter_result"] is not None

    assert result["hybrid_result"] is not None

    assert result["suitability_result"] is not None

    assert result["acceptance_result"] is not None

    assert result["verification_results"] is not None

    assert result["store_basket_result"] is not None

    assert result["requirement"] == (
        initial_state["requirement"]
    )

    assert result["constraint_set"] == (
        initial_state["constraint_set"]
    )

    assert result["location"] == (
        initial_state["location"]
    )

    assert result["acceptance_result"].accepted_offers == (
        eligible_offer,
    )

    assert result["verification_results"][0][0].status == (
        ConstraintVerificationStatus.SATISFIED
    )

    basket = result["store_basket_result"]

    assert basket.purchases[0].offer in (
        result["acceptance_result"].accepted_offers
    )


def test_does_not_modify_initial_state(
    graph,
    provider,
    initial_state,
    eligible_offer,
):

    provider.search_products.return_value = (
        eligible_offer,
    )

    original_state = initial_state.copy()

    result = graph.invoke(initial_state)

    assert result["status"] == "accepted"

    assert initial_state == original_state

    assert "store_basket_result" not in initial_state

    assert "acceptance_result" not in initial_state

    assert "attempted_queries" not in initial_state


def test_separate_invocations_do_not_share_basket_results(
    graph,
    provider,
    initial_state,
    eligible_offer,
):

    provider.search_products.return_value = (
        eligible_offer,
    )

    first_result = graph.invoke(initial_state)

    assert first_result["status"] == "accepted"

    assert first_result["store_basket_result"].is_complete

    provider.search_products.return_value = ()

    second_result = graph.invoke(initial_state)

    assert second_result["status"] == "search_exhausted"

    assert "store_basket_result" not in second_result

    assert first_result["store_basket_result"].total_cost == (
        Decimal("2.99")
    )