import json

from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import Mock

import pytest

from pydantic import ValidationError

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
    evaluate_hybrid_product_relevance,
)

from backend.domain.product_suitability import (
    ProductSuitability,
    ProductSuitabilityAssessment,
    ProductSuitabilityResult,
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

from backend.schemas.product_suitability import (
    ProductAssessmentResponse,
    ProductSuitabilityBatchResponse,
)

from backend.services.product_suitability import (
    PRODUCT_SUITABILITY_INSTRUCTIONS,
    ProductSuitabilityService,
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
    brand="Test Brand",
    price="3.69",
):

    return RetailerOffer(
        product=RetailerProduct(
            retailer="kroger",
            product_id=product_id,
            name=name,
            brand=brand,
            package_size="1 L",
        ),
        location=location,
        regular_price=Decimal(price),
        promotional_price=None,
        currency="USD",
        in_stock=True,
        item_id=product_id,
        observed_at=datetime.now(timezone.utc),
    )


@pytest.fixture
def offers(location):

    return (
        make_offer(
            location,
            "400",
            "French Vanilla Coffee Creamer",
            price="1.99",
        ),
        make_offer(
            location,
            "300",
            "Kroger Lactose Free Vitamin D Milk",
            price="3.19",
        ),
        make_offer(
            location,
            "200",
            "Lactaid Lactose Free 2% Milk",
            price="4.99",
        ),
        make_offer(
            location,
            "100",
            "Kroger Lactose Free 2% Milk",
            price="3.29",
        ),
    )


def make_hybrid_result(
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

    filter_result = filter_product_candidates(
        search_result=search_result,
        requirement=requirement,
    )

    lexical_candidates = score_product_candidates(
        filter_result
    )

    semantic_scores = {
        "100": 0.754069,
        "200": 0.753880,
        "300": 0.650296,
        "400": 0.339637,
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
        filter_result=filter_result,
        scored_candidates=semantic_candidates,
        provider_name="test",
        model_name="test-embedding-model",
    )

    return evaluate_hybrid_product_relevance(
        semantic_result,
        lexical_weight=0.3,
    )


@pytest.fixture
def hybrid_result(
    location,
    requirement,
    query,
    offers,
):

    return make_hybrid_result(
        location,
        requirement,
        query,
        offers,
    )


@pytest.fixture
def empty_hybrid_result(
    location,
    requirement,
    query,
):

    return make_hybrid_result(
        location,
        requirement,
        query,
        (),
    )


@pytest.fixture
def hybrid_candidate(hybrid_result):

    return hybrid_result.ranked_candidates[0]


def make_response(
    candidate_id=1,
    suitability=ProductSuitability.EXACT_MATCH,
    reason="Product satisfies the requirement.",
):

    return ProductAssessmentResponse(
        candidate_id=candidate_id,
        suitability=suitability,
        reason=reason,
    )


@pytest.fixture
def batch_response():

    return ProductSuitabilityBatchResponse(
        assessments=[
            make_response(
                1,
                ProductSuitability.EXACT_MATCH,
                "Product is lactose-free 2% milk.",
            ),
            make_response(
                2,
                ProductSuitability.EXACT_MATCH,
                "Product satisfies the milk requirement.",
            ),
            make_response(
                3,
                ProductSuitability.UNCERTAIN,
                "Fat percentage is not specified.",
            ),
            make_response(
                4,
                ProductSuitability.INCOMPATIBLE,
                "Product is coffee creamer.",
            ),
        ]
    )


@pytest.fixture
def llm_provider(batch_response):

    provider = Mock(spec=LLMProvider)

    provider.provider_name = "test"

    provider.model_name = "test-llm"

    provider.generate_structured.return_value = (
        batch_response
    )

    return provider


@pytest.fixture
def service(llm_provider):

    return ProductSuitabilityService(
        llm_provider=llm_provider,
    )


@pytest.fixture
def suitability_result(
    service,
    hybrid_result,
):

    return service.assess(hybrid_result)


# ============================================================
# ProductSuitability enum
# ============================================================


def test_suitability_classifications():

    assert {
        item.value
        for item in ProductSuitability
    } == {
        "exact_match",
        "potential_substitute",
        "incompatible",
        "uncertain",
    }


@pytest.mark.parametrize(
    "value",
    [
        "exact_match",
        "potential_substitute",
        "incompatible",
        "uncertain",
    ],
)
def test_suitability_enum_conversion(value):

    assert ProductSuitability(value).value == value


def test_invalid_suitability_enum_value():

    with pytest.raises(ValueError):

        ProductSuitability("probably_good")


# ============================================================
# ProductSuitabilityAssessment
# ============================================================


def test_create_assessment(hybrid_candidate):

    assessment = ProductSuitabilityAssessment(
        hybrid_candidate=hybrid_candidate,
        suitability=ProductSuitability.EXACT_MATCH,
        reason="Product satisfies the requirement.",
    )

    assert assessment.hybrid_candidate is hybrid_candidate

    assert assessment.suitability is (
        ProductSuitability.EXACT_MATCH
    )


@pytest.mark.parametrize(
    "suitability",
    list(ProductSuitability),
)
def test_all_assessment_classifications(
    hybrid_candidate,
    suitability,
):

    assessment = ProductSuitabilityAssessment(
        hybrid_candidate=hybrid_candidate,
        suitability=suitability,
        reason="Assessment explanation",
    )

    assert assessment.suitability is suitability


@pytest.mark.parametrize(
    "suitability",
    [
        "exact_match",
        "probably_good",
        "",
        None,
        123,
    ],
)
def test_invalid_assessment_classification(
    hybrid_candidate,
    suitability,
):

    with pytest.raises(ValueError):

        ProductSuitabilityAssessment(
            hybrid_candidate=hybrid_candidate,
            suitability=suitability,
            reason="Assessment explanation",
        )


@pytest.mark.parametrize(
    "reason",
    ["", "   ", "\n", "\t"],
)
def test_blank_assessment_reason(
    hybrid_candidate,
    reason,
):

    with pytest.raises(ValueError):

        ProductSuitabilityAssessment(
            hybrid_candidate=hybrid_candidate,
            suitability=ProductSuitability.EXACT_MATCH,
            reason=reason,
        )


def test_assessment_reason_normalization(
    hybrid_candidate,
):

    assessment = ProductSuitabilityAssessment(
        hybrid_candidate=hybrid_candidate,
        suitability=ProductSuitability.EXACT_MATCH,
        reason="  Product matches. \n",
    )

    assert assessment.reason == "Product matches."


def test_assessment_is_immutable(
    hybrid_candidate,
):

    assessment = ProductSuitabilityAssessment(
        hybrid_candidate=hybrid_candidate,
        suitability=ProductSuitability.EXACT_MATCH,
        reason="Product matches.",
    )

    with pytest.raises(FrozenInstanceError):

        assessment.reason = "Changed explanation"


@pytest.mark.parametrize(
    "property_name",
    [
        "requirement",
        "offer",
        "lexical_score",
        "semantic_score",
        "hybrid_score",
    ],
)
def test_assessment_preserves_candidate_properties(
    hybrid_candidate,
    property_name,
):

    assessment = ProductSuitabilityAssessment(
        hybrid_candidate=hybrid_candidate,
        suitability=ProductSuitability.EXACT_MATCH,
        reason="Product matches.",
    )

    assert getattr(
        assessment,
        property_name,
    ) == getattr(
        hybrid_candidate,
        property_name,
    )


# ============================================================
# ProductAssessmentResponse schema
# ============================================================


def test_create_response_schema():

    response = make_response()

    assert response.candidate_id == 1

    assert response.suitability is (
        ProductSuitability.EXACT_MATCH
    )


@pytest.mark.parametrize(
    "candidate_id",
    [
        0,
        -1,
        -100,
        "1",
        1.0,
        True,
        False,
        None,
    ],
)
def test_invalid_response_candidate_id(candidate_id):

    with pytest.raises(ValidationError):

        make_response(candidate_id=candidate_id)


@pytest.mark.parametrize(
    "reason",
    ["", "   ", "\n", "\t"],
)
def test_response_rejects_blank_reason(reason):

    with pytest.raises(ValidationError):

        make_response(reason=reason)


def test_response_normalizes_reason():

    response = make_response(
        reason="  Product matches.\n"
    )

    assert response.reason == "Product matches."


@pytest.mark.parametrize(
    "classification",
    [
        "unknown",
        "probably_good",
        "",
        None,
    ],
)
def test_response_rejects_invalid_classification(
    classification,
):

    with pytest.raises(ValidationError):

        make_response(
            suitability=classification,
        )


def test_response_rejects_extra_fields():

    with pytest.raises(ValidationError):

        ProductAssessmentResponse(
            candidate_id=1,
            suitability="exact_match",
            reason="Product matches.",
            unexpected_field="unexpected",
        )


@pytest.mark.parametrize(
    "field_name",
    [
        "candidate_id",
        "suitability",
        "reason",
    ],
)
def test_response_requires_all_fields(
    field_name,
):

    payload = {
        "candidate_id": 1,
        "suitability": "exact_match",
        "reason": "Product matches.",
    }

    del payload[field_name]

    with pytest.raises(ValidationError):

        ProductAssessmentResponse.model_validate(
            payload
        )


def test_response_json_serialization():

    response = make_response()

    payload = json.loads(
        response.model_dump_json()
    )

    assert payload["candidate_id"] == 1

    assert payload["suitability"] == "exact_match"


# ============================================================
# ProductSuitabilityBatchResponse schema
# ============================================================


def test_create_batch_response(batch_response):

    assert len(batch_response.assessments) == 4


def test_empty_batch_response():

    with pytest.raises(ValidationError):

        ProductSuitabilityBatchResponse(
            assessments=(),
        )


def test_duplicate_candidate_ids():

    with pytest.raises(ValidationError):

        ProductSuitabilityBatchResponse(
            assessments=[
                make_response(1),
                make_response(1),
            ]
        )


def test_batch_preserves_original_response_order():

    response = ProductSuitabilityBatchResponse(
        assessments=[
            make_response(3),
            make_response(1),
            make_response(2),
        ]
    )

    assert [
        assessment.candidate_id
        for assessment in response.assessments
    ] == [3, 1, 2]


def test_batch_rejects_extra_fields():

    with pytest.raises(ValidationError):

        ProductSuitabilityBatchResponse(
            assessments=[make_response()],
            unexpected_field="unexpected",
        )


def test_batch_validates_nested_response():

    with pytest.raises(ValidationError):

        ProductSuitabilityBatchResponse(
            assessments=[
                {
                    "candidate_id": 0,
                    "suitability": "exact_match",
                    "reason": "Product matches.",
                }
            ]
        )


# ============================================================
# ProductSuitabilityResult
# ============================================================


def test_result_preserves_original_hybrid_result(
    suitability_result,
    hybrid_result,
):

    assert suitability_result.hybrid_result is (
        hybrid_result
    )


def test_result_assessments_are_tuple(
    suitability_result,
):

    assert isinstance(
        suitability_result.assessments,
        tuple,
    )


def test_result_provider_information(
    suitability_result,
):

    assert suitability_result.provider_name == "test"

    assert suitability_result.model_name == "test-llm"


def test_result_provider_normalization(
    suitability_result,
):

    result = replace(
        suitability_result,
        provider_name="  TEST  ",
    )

    assert result.provider_name == "test"


def test_result_model_normalization(
    suitability_result,
):

    result = replace(
        suitability_result,
        model_name="  Test-Model  ",
    )

    assert result.model_name == "Test-Model"


@pytest.mark.parametrize(
    "field_name",
    ["provider_name", "model_name"],
)
@pytest.mark.parametrize(
    "value",
    ["", "   ", "\n"],
)
def test_result_rejects_blank_provider_information(
    suitability_result,
    field_name,
    value,
):

    with pytest.raises(ValueError):

        replace(
            suitability_result,
            **{field_name: value},
        )


def test_result_rejects_missing_assessment(
    suitability_result,
):

    with pytest.raises(ValueError):

        replace(
            suitability_result,
            assessments=(
                suitability_result.assessments[:-1]
            ),
        )


def test_result_rejects_additional_assessment(
    suitability_result,
):

    assessments = suitability_result.assessments

    with pytest.raises(ValueError):

        replace(
            suitability_result,
            assessments=(
                assessments + (assessments[0],)
            ),
        )


def test_result_rejects_duplicate_assessment(
    suitability_result,
):

    assessments = suitability_result.assessments

    with pytest.raises(ValueError):

        replace(
            suitability_result,
            assessments=(
                assessments[0],
                assessments[0],
                *assessments[2:],
            ),
        )


def test_result_rejects_incorrect_candidate_order(
    suitability_result,
):

    with pytest.raises(ValueError):

        replace(
            suitability_result,
            assessments=tuple(
                reversed(suitability_result.assessments)
            ),
        )


def test_result_is_immutable(
    suitability_result,
):

    with pytest.raises(FrozenInstanceError):

        suitability_result.model_name = "different-model"


def test_exact_matches(
    suitability_result,
):

    assert len(suitability_result.exact_matches) == 2

    assert all(
        assessment.suitability is (
            ProductSuitability.EXACT_MATCH
        )
        for assessment in suitability_result.exact_matches
    )


def test_uncertain_products(
    suitability_result,
):

    assert len(
        suitability_result.uncertain_products
    ) == 1

    assert (
        suitability_result.uncertain_products[0]
        .offer.product.product_id
    ) == "300"


def test_incompatible_products(
    suitability_result,
):

    assert len(
        suitability_result.incompatible_products
    ) == 1

    assert (
        suitability_result.incompatible_products[0]
        .offer.product.product_id
    ) == "400"


def test_no_potential_substitutes(
    suitability_result,
):

    assert suitability_result.potential_substitutes == ()


def test_potential_substitute_classification(
    suitability_result,
):

    assessments = suitability_result.assessments

    updated = replace(
        assessments[2],
        suitability=ProductSuitability.POTENTIAL_SUBSTITUTE,
    )

    result = replace(
        suitability_result,
        assessments=(
            assessments[0],
            assessments[1],
            updated,
            assessments[3],
        ),
    )

    assert result.potential_substitutes == (updated,)

    assert result.uncertain_products == ()


@pytest.mark.parametrize(
    "classification",
    list(ProductSuitability),
)
def test_get_assessments_by_suitability(
    suitability_result,
    classification,
):

    expected = tuple(
        assessment
        for assessment in suitability_result.assessments
        if assessment.suitability == classification
    )

    assert (
        suitability_result.get_assessments_by_suitability(
            classification
        )
        == expected
    )


# ============================================================
# ProductSuitabilityService initialization
# ============================================================


def test_service_dependency(
    service,
    llm_provider,
):

    assert service.llm_provider is llm_provider


def test_initialization_does_not_call_llm(
    service,
    llm_provider,
):

    llm_provider.generate_structured.assert_not_called()


# ============================================================
# LLM input construction
# ============================================================


def test_build_input_text_contains_ingredient(
    service,
    hybrid_result,
):

    payload = json.loads(
        service._build_input_text(hybrid_result)
    )

    assert payload["ingredient_name"] == (
        "Lactose-free 2% Milk"
    )


def test_build_input_text_candidate_count(
    service,
    hybrid_result,
):

    payload = json.loads(
        service._build_input_text(hybrid_result)
    )

    assert len(payload["candidates"]) == 4


def test_candidate_identifiers_start_at_one(
    service,
    hybrid_result,
):

    payload = json.loads(
        service._build_input_text(hybrid_result)
    )

    assert [
        candidate["candidate_id"]
        for candidate in payload["candidates"]
    ] == [1, 2, 3, 4]


def test_input_preserves_ranked_candidate_order(
    service,
    hybrid_result,
):

    payload = json.loads(
        service._build_input_text(hybrid_result)
    )

    assert [
        candidate["product_name"]
        for candidate in payload["candidates"]
    ] == [
        candidate.offer.product.name
        for candidate in hybrid_result.ranked_candidates
    ]


def test_input_contains_only_selected_product_fields(
    service,
    hybrid_result,
):

    payload = json.loads(
        service._build_input_text(hybrid_result)
    )

    for candidate in payload["candidates"]:

        assert set(candidate.keys()) == {
            "candidate_id",
            "product_name",
            "brand",
            "package_size",
        }


def test_input_preserves_product_attributes(
    service,
    hybrid_result,
):

    payload = json.loads(
        service._build_input_text(hybrid_result)
    )

    for supplied, original in zip(
        payload["candidates"],
        hybrid_result.ranked_candidates,
        strict=True,
    ):

        assert supplied["brand"] == (
            original.offer.product.brand
        )

        assert supplied["package_size"] == (
            original.offer.product.package_size
        )


def test_build_input_without_candidates(
    service,
    empty_hybrid_result,
):

    payload = json.loads(
        service._build_input_text(empty_hybrid_result)
    )

    assert payload["candidates"] == []


# ============================================================
# Response candidate identifier validation
# ============================================================


def test_valid_candidate_identifiers(
    service,
    hybrid_result,
    batch_response,
):

    service._validate_response_candidate_ids(
        hybrid_result,
        batch_response,
    )


def test_unordered_candidate_identifiers(
    service,
    hybrid_result,
    batch_response,
):

    response = ProductSuitabilityBatchResponse(
        assessments=list(
            reversed(batch_response.assessments)
        )
    )

    service._validate_response_candidate_ids(
        hybrid_result,
        response,
    )


@pytest.mark.parametrize(
    "candidate_ids",
    [
        [1, 2, 3],
        [1, 2, 3, 4, 5],
        [1, 2, 3, 999],
        [5, 6, 7, 8],
    ],
    ids=[
        "missing-candidate",
        "additional-candidate",
        "unknown-candidate",
        "all-unknown-candidates",
    ],
)
def test_invalid_candidate_identifiers(
    service,
    hybrid_result,
    candidate_ids,
):

    response = ProductSuitabilityBatchResponse(
        assessments=[
            make_response(candidate_id)
            for candidate_id in candidate_ids
        ]
    )

    with pytest.raises(LLMProviderError):

        service._validate_response_candidate_ids(
            hybrid_result,
            response,
        )


def test_duplicate_identifiers_at_service_boundary(
    service,
    hybrid_result,
):

    # Bypass Pydantic validation intentionally
    # to test the service-level defensive guardrail.

    response = (
        ProductSuitabilityBatchResponse.model_construct(
            assessments=[
                make_response(1),
                make_response(1),
                make_response(3),
                make_response(4),
            ]
        )
    )

    with pytest.raises(
        LLMProviderError,
        match="Duplicate candidate IDs",
    ):

        service._validate_response_candidate_ids(
            hybrid_result,
            response,
        )


# ============================================================
# Domain assessment construction
# ============================================================


def test_build_assessments(
    service,
    hybrid_result,
    batch_response,
):

    assessments = service._build_assessments(
        hybrid_result,
        batch_response,
    )

    assert isinstance(assessments, tuple)

    assert len(assessments) == 4


def test_build_assessments_preserves_original_candidates(
    service,
    hybrid_result,
    batch_response,
):

    assessments = service._build_assessments(
        hybrid_result,
        batch_response,
    )

    for assessment, candidate in zip(
        assessments,
        hybrid_result.ranked_candidates,
        strict=True,
    ):

        assert assessment.hybrid_candidate is candidate


def test_build_assessments_preserves_classifications(
    service,
    hybrid_result,
    batch_response,
):

    assessments = service._build_assessments(
        hybrid_result,
        batch_response,
    )

    assert [
        assessment.suitability
        for assessment in assessments
    ] == [
        ProductSuitability.EXACT_MATCH,
        ProductSuitability.EXACT_MATCH,
        ProductSuitability.UNCERTAIN,
        ProductSuitability.INCOMPATIBLE,
    ]


def test_build_assessments_restores_original_order(
    service,
    hybrid_result,
    batch_response,
):

    reordered = ProductSuitabilityBatchResponse(
        assessments=list(
            reversed(batch_response.assessments)
        )
    )

    assessments = service._build_assessments(
        hybrid_result,
        reordered,
    )

    assert [
        assessment.offer.product.product_id
        for assessment in assessments
    ] == ["100", "200", "300", "400"]

    assert [
        assessment.reason
        for assessment in assessments
    ] == [
        assessment.reason
        for assessment in batch_response.assessments
    ]


def test_build_assessments_rejects_invalid_identifiers(
    service,
    hybrid_result,
):

    response = ProductSuitabilityBatchResponse(
        assessments=[make_response(999)]
    )

    with pytest.raises(LLMProviderError):

        service._build_assessments(
            hybrid_result,
            response,
        )


# ============================================================
# Main assess workflow
# ============================================================


def test_assess_returns_domain_result(
    service,
    hybrid_result,
):

    result = service.assess(hybrid_result)

    assert isinstance(
        result,
        ProductSuitabilityResult,
    )


def test_assess_calls_llm_once(
    service,
    hybrid_result,
    llm_provider,
):

    service.assess(hybrid_result)

    llm_provider.generate_structured.assert_called_once()


def test_assess_uses_production_instructions(
    service,
    hybrid_result,
    llm_provider,
):

    service.assess(hybrid_result)

    kwargs = (
        llm_provider.generate_structured
        .call_args.kwargs
    )

    assert kwargs["instructions"] == (
        PRODUCT_SUITABILITY_INSTRUCTIONS
    )


def test_assess_uses_requested_response_model(
    service,
    hybrid_result,
    llm_provider,
):

    service.assess(hybrid_result)

    kwargs = (
        llm_provider.generate_structured
        .call_args.kwargs
    )

    assert kwargs["response_model"] is (
        ProductSuitabilityBatchResponse
    )


def test_assess_passes_structured_input(
    service,
    hybrid_result,
    llm_provider,
):

    service.assess(hybrid_result)

    kwargs = (
        llm_provider.generate_structured
        .call_args.kwargs
    )

    payload = json.loads(kwargs["input_text"])

    assert payload["ingredient_name"] == (
        "Lactose-free 2% Milk"
    )

    assert len(payload["candidates"]) == 4


def test_assess_empty_result(
    service,
    empty_hybrid_result,
    llm_provider,
):

    result = service.assess(
        empty_hybrid_result
    )

    assert result.assessments == ()

    assert result.exact_matches == ()

    assert result.potential_substitutes == ()

    assert result.incompatible_products == ()

    assert result.uncertain_products == ()

    llm_provider.generate_structured.assert_not_called()


@pytest.mark.parametrize(
    "response",
    [
        None,
        {},
        "Invalid response",
        [],
    ],
)
def test_assess_rejects_invalid_response_type(
    service,
    hybrid_result,
    llm_provider,
    response,
):

    llm_provider.generate_structured.return_value = (
        response
    )

    with pytest.raises(LLMProviderError):

        service.assess(hybrid_result)


def test_assess_rejects_missing_candidate(
    service,
    hybrid_result,
    llm_provider,
):

    llm_provider.generate_structured.return_value = (
        ProductSuitabilityBatchResponse(
            assessments=[make_response(1)]
        )
    )

    with pytest.raises(LLMProviderError):

        service.assess(hybrid_result)


def test_llm_provider_error_propagates(
    service,
    hybrid_result,
    llm_provider,
):

    original_error = LLMProviderError(
        "LLM service unavailable"
    )

    llm_provider.generate_structured.side_effect = (
        original_error
    )

    with pytest.raises(LLMProviderError) as exc:

        service.assess(hybrid_result)

    assert exc.value is original_error


def test_unexpected_error_propagates(
    service,
    hybrid_result,
    llm_provider,
):

    llm_provider.generate_structured.side_effect = (
        RuntimeError("Unexpected programming error")
    )

    with pytest.raises(RuntimeError):

        service.assess(hybrid_result)


def test_service_does_not_retry_failed_llm_requests(
    service,
    hybrid_result,
    llm_provider,
):

    llm_provider.generate_structured.side_effect = (
        LLMProviderError("Temporary failure")
    )

    with pytest.raises(LLMProviderError):

        service.assess(hybrid_result)

    llm_provider.generate_structured.assert_called_once()


def test_complete_suitability_workflow(
    service,
    hybrid_result,
):

    result = service.assess(hybrid_result)

    assert len(result.assessments) == 4

    assert len(result.exact_matches) == 2

    assert len(result.potential_substitutes) == 0

    assert len(result.uncertain_products) == 1

    assert len(result.incompatible_products) == 1

    assert [
        assessment.offer.product.product_id
        for assessment in result.exact_matches
    ] == ["100", "200"]

    assert (
        result.uncertain_products[0]
        .offer.product.product_id
    ) == "300"

    assert (
        result.incompatible_products[0]
        .offer.product.product_id
    ) == "400"