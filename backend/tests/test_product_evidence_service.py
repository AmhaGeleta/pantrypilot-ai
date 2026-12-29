from dataclasses import replace
from datetime import datetime, timezone
from decimal import Decimal
from unittest.mock import Mock

import pytest

from pydantic import ValidationError

from backend.integrations.retailers.models import (
    RetailerProduct,
    RetailerLocation,
    RetailerOffer,
)

from backend.integrations.llm.base import (
    LLMProvider,
    LLMProviderError,
)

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

from backend.domain.product_evidence import (
    ProductEvidence,
    ProductEvidenceSet,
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
    evaluate_product_acceptance_with_evidence,
)

from backend.schemas.product_suitability import (
    ProductEvidenceProposalResponse,
    ProductSuitabilityBatchResponse,
)

from backend.services.product_evidence import (
    collect_product_metadata_evidence,
    is_evidence_proposal_grounded,
)

from backend.services.product_suitability import (
    ProductSuitabilityService,
)


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def offer():

    return RetailerOffer(
        product=RetailerProduct(
            retailer="kroger",
            product_id="100",
            name="Test Product",
            brand="Test Brand",
            package_size="500 g",
            upc="0001234567890",
        ),
        location=RetailerLocation(
            retailer="kroger",
            location_id="100",
            name="Test Store",
            postal_code="87111",
        ),
        regular_price=Decimal("3.99"),
        promotional_price=None,
        currency="USD",
        in_stock=True,
        item_id="100",
        observed_at=datetime.now(timezone.utc),
    )


@pytest.fixture
def requirement():

    return BasketRequirement(
        ingredient_id=1,
        quantity=Decimal("500"),
        unit="gram",
    )


@pytest.fixture
def hybrid_result(offer, requirement):

    search_result = IngredientProductSearchResult(
        query=IngredientSearchQuery(
            ingredient_id=requirement.ingredient_id,
            ingredient_name="Test Product",
        ),
        location=offer.location,
        offers=(offer,),
    )

    filter_result = filter_product_candidates(
        search_result=search_result,
        requirement=requirement,
    )

    lexical_candidates = score_product_candidates(
        filter_result
    )

    semantic_result = SemanticProductRelevanceResult(
        filter_result=filter_result,
        scored_candidates=tuple(
            SemanticProductCandidate(
                lexical_candidate=candidate,
                semantic_score=0.9,
            )
            for candidate in lexical_candidates
        ),
        provider_name="test",
        model_name="test-embedding-model",
    )

    return evaluate_hybrid_product_relevance(
        semantic_result
    )


@pytest.fixture
def evidence_proposal():

    return ProductEvidenceProposalResponse(
        attribute="brand",
        observed_value="test brand",
        source_field="brand",
        evidence_text="Test Brand",
    )


@pytest.fixture
def make_suitability_service():

    def factory(proposals):

        provider = Mock(spec=LLMProvider)

        provider.provider_name = "test"

        provider.model_name = "test-llm"

        provider.generate_structured.return_value = (
            ProductSuitabilityBatchResponse(
                assessments=[
                    {
                        "candidate_id": 1,
                        "suitability": "exact_match",
                        "reason": "Controlled test assessment",
                        "proposed_evidence": proposals,
                    }
                ]
            )
        )

        return ProductSuitabilityService(
            llm_provider=provider,
        )

    return factory


@pytest.fixture
def assessment_with_proposal(
    hybrid_result,
    evidence_proposal,
    make_suitability_service,
):

    service = make_suitability_service(
        [evidence_proposal]
    )

    result = service.assess(hybrid_result)

    return result.assessments[0]


@pytest.fixture
def constraint_set(requirement):

    return IngredientConstraintSet(
        requirement=requirement,
        constraints=(
            IngredientConstraint(
                attribute="brand",
                expected_value="test brand",
            ),
        ),
        is_confirmed=True,
    )


# ============================================================
# Generic product metadata extraction
# ============================================================


@pytest.mark.parametrize(
    "product_name",
    [
        "Lactose Free 2% Milk",
        "Long Grain White Rice",
        "Unsalted Butter",
        "Whole Wheat Flour",
        "Organic Chickpeas",
    ],
)
def test_product_independent_extraction(
    offer,
    product_name,
):

    updated_offer = replace(
        offer,
        product=replace(
            offer.product,
            name=product_name,
        ),
    )

    result = collect_product_metadata_evidence(
        updated_offer
    )

    assert len(result.evidence) == 4

    assert (
        result.get_evidence("product_name")[0]
        .observed_value
        == product_name.casefold()
    )


def test_missing_metadata_is_skipped(offer):

    updated_offer = replace(
        offer,
        product=replace(
            offer.product,
            brand=None,
            package_size=None,
            upc=None,
        ),
    )

    result = collect_product_metadata_evidence(
        updated_offer
    )

    assert len(result.evidence) == 1


def test_evidence_provenance(offer):

    result = collect_product_metadata_evidence(offer)

    for record in result.evidence:

        assert record.retailer == offer.product.retailer

        assert record.product_id == offer.product.product_id

        assert record.source == "retailer_product_metadata"

        assert (
            record.source_reference
            == offer.product.product_id
        )

        assert record.observed_at == offer.observed_at


def test_original_source_text_preserved(offer):

    result = collect_product_metadata_evidence(offer)

    record = result.get_evidence("brand")[0]

    assert record.evidence_text == "Test Brand"

    assert record.observed_value == "test brand"


def test_missing_characteristic_is_not_invented(offer):

    result = collect_product_metadata_evidence(offer)

    assert result.get_evidence("organic") == ()

    assert result.get_evidence("lactose_free") == ()

    assert result.get_evidence("fat_percentage") == ()


# ============================================================
# Evidence grounding validation
# ============================================================


@pytest.mark.parametrize(
    "source_field,evidence_text,expected",
    [
        ("product_name", "Test Product", True),
        ("product_name", "Product", True),
        ("product_name", "Organic", False),
        ("product_name", "test product", False),
        ("brand", "Test Brand", True),
        ("brand", "Test Product", False),
        ("package_size", "500 g", True),
        ("package_size", "1 kg", False),
    ],
)
def test_evidence_grounding(
    offer,
    source_field,
    evidence_text,
    expected,
):

    proposal = ProductEvidenceProposalResponse(
        attribute="test_attribute",
        observed_value="test_value",
        source_field=source_field,
        evidence_text=evidence_text,
    )

    assert is_evidence_proposal_grounded(
        product=offer.product,
        proposal=proposal,
    ) is expected


def test_grounding_with_missing_source(offer):

    product = replace(
        offer.product,
        brand=None,
    )

    proposal = ProductEvidenceProposalResponse(
        attribute="brand",
        observed_value="test brand",
        source_field="brand",
        evidence_text="Test Brand",
    )

    assert not is_evidence_proposal_grounded(
        product=product,
        proposal=proposal,
    )


# ============================================================
# Evidence proposal schema validation
# ============================================================


@pytest.mark.parametrize(
    "field",
    [
        "attribute",
        "observed_value",
        "evidence_text",
    ],
)
def test_schema_rejects_blank_proposal_fields(
    evidence_proposal,
    field,
):

    data = evidence_proposal.model_dump()

    data[field] = "   "

    with pytest.raises(
        ValidationError,
        match="Evidence fields cannot be blank",
    ):

        ProductEvidenceProposalResponse.model_validate(
            data
        )


def test_schema_rejects_unknown_source(
    evidence_proposal,
):

    data = evidence_proposal.model_dump()

    data["source_field"] = "unknown_field"

    with pytest.raises(ValidationError):

        ProductEvidenceProposalResponse.model_validate(
            data
        )


# ============================================================
# Product suitability integration
# ============================================================


def test_preserves_grounded_proposals(
    offer,
    assessment_with_proposal,
):

    assessment = assessment_with_proposal

    assert len(assessment.proposed_evidence) == 1

    evidence = assessment.proposed_evidence[0]

    assert isinstance(evidence, ProductEvidence)

    assert evidence.retailer == offer.product.retailer

    assert evidence.product_id == offer.product.product_id

    assert evidence.attribute == "brand"

    assert evidence.observed_value == "test brand"

    assert evidence.source == "llm_proposal"

    assert evidence.source_reference == "100:brand"

    assert evidence.evidence_text == "Test Brand"

    assert evidence.observed_at == offer.observed_at


def test_rejects_ungrounded_proposal(
    hybrid_result,
    make_suitability_service,
):

    proposal = ProductEvidenceProposalResponse(
        attribute="brand",
        observed_value="invented brand",
        source_field="brand",
        evidence_text="Invented Brand",
    )

    service = make_suitability_service(
        [proposal]
    )

    with pytest.raises(
        LLMProviderError,
        match="Ungrounded evidence for candidate 1",
    ):

        service.assess(hybrid_result)

    service.llm_provider.generate_structured.assert_called_once()


def test_no_proposals_is_valid(
    hybrid_result,
    make_suitability_service,
):

    service = make_suitability_service([])

    result = service.assess(hybrid_result)

    assert len(result.assessments) == 1

    assert result.assessments[0].proposed_evidence == ()

    service.llm_provider.generate_structured.assert_called_once()


# ============================================================
# Constraint verification guardrails
# ============================================================


def test_proposals_cannot_authorize_acceptance(
    offer,
    assessment_with_proposal,
    constraint_set,
):

    evidence_set = ProductEvidenceSet(
        product=offer.product,
        evidence=assessment_with_proposal.proposed_evidence,
    )

    result, verification_results = (
        evaluate_product_acceptance_with_evidence(
            assessment=assessment_with_proposal,
            constraint_set=constraint_set,
            trusted_evidence=evidence_set,
        )
    )

    assert result.decision == (
        ProductAcceptanceDecision.REJECTED
    )

    assert result.is_accepted is False

    assert verification_results[0].status == (
        ConstraintVerificationStatus.UNVERIFIED
    )

    assert verification_results[0].evidence == ()


def test_verified_metadata_can_authorize_acceptance(
    offer,
    assessment_with_proposal,
    constraint_set,
):

    evidence_set = collect_product_metadata_evidence(
        offer
    )

    result, verification_results = (
        evaluate_product_acceptance_with_evidence(
            assessment=assessment_with_proposal,
            constraint_set=constraint_set,
            trusted_evidence=evidence_set,
        )
    )

    assert result.decision == (
        ProductAcceptanceDecision.ACCEPTED
    )

    assert result.is_accepted is True

    assert verification_results[0].status == (
        ConstraintVerificationStatus.SATISFIED
    )


def test_unverified_proposals_do_not_override_verified_metadata(
    offer,
    assessment_with_proposal,
    constraint_set,
):

    metadata_set = collect_product_metadata_evidence(
        offer
    )

    conflicting_proposal = replace(
        assessment_with_proposal.proposed_evidence[0],
        observed_value="invented brand",
    )

    combined_evidence = ProductEvidenceSet(
        product=offer.product,
        evidence=(
            *metadata_set.evidence,
            conflicting_proposal,
        ),
    )

    result, verification_results = (
        evaluate_product_acceptance_with_evidence(
            assessment=assessment_with_proposal,
            constraint_set=constraint_set,
            trusted_evidence=combined_evidence,
        )
    )

    assert result.is_accepted is True

    assert verification_results[0].status == (
        ConstraintVerificationStatus.SATISFIED
    )

    assert all(
        record.source != "llm_proposal"
        for record in verification_results[0].evidence
    )
