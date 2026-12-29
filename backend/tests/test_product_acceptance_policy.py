from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timezone
from decimal import Decimal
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

from backend.domain.hybrid_product_relevance import (
    evaluate_hybrid_product_relevance,
)

from backend.domain.product_suitability import (
    ProductSuitability,
    ProductSuitabilityAssessment,
    ProductSuitabilityResult,
)

from backend.domain.product_acceptance_policy import (
    ProductAcceptanceDecision,
    ProductAcceptanceResult,
    ProductAcceptanceBatchResult,
    evaluate_product_acceptance,
    evaluate_product_acceptance_batch,
)

from backend.integrations.retailers.models import (
    RetailerLocation,
    RetailerProduct,
    RetailerOffer,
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
def make_suitability_result(
    requirement,
    location,
):

    def factory(products):

        offers = tuple(
            RetailerOffer(
                product=RetailerProduct(
                    retailer="kroger",
                    product_id=product_id,
                    name=product_name,
                    package_size="1 lb",
                ),
                location=location,
                regular_price=Decimal("3.99"),
                promotional_price=None,
                currency="USD",
                in_stock=True,
                item_id=product_id,
                observed_at=datetime.now(timezone.utc),
            )
            for product_id, product_name, _ in products
        )

        search_result = IngredientProductSearchResult(
            query=IngredientSearchQuery(
                ingredient_id=1,
                ingredient_name="Long Grain White Rice",
            ),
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

        semantic_result = SemanticProductRelevanceResult(
            filter_result=filter_result,
            scored_candidates=tuple(
                SemanticProductCandidate(
                    lexical_candidate=candidate,
                    semantic_score=0.8,
                )
                for candidate in lexical_candidates
            ),
            provider_name="test",
            model_name="test-embedding-model",
        )

        hybrid_result = evaluate_hybrid_product_relevance(
            semantic_result
        )

        classifications = {
            product_id: suitability
            for product_id, _, suitability in products
        }

        return ProductSuitabilityResult(
            hybrid_result=hybrid_result,
            assessments=tuple(
                ProductSuitabilityAssessment(
                    hybrid_candidate=candidate,
                    suitability=classifications[
                        candidate.offer.product.product_id
                    ],
                    reason="Controlled test assessment",
                )
                for candidate in hybrid_result.ranked_candidates
            ),
            provider_name="test",
            model_name="test-llm",
        )

    return factory


@pytest.fixture
def suitability_result(make_suitability_result):

    return make_suitability_result(
        (
            (
                "101",
                "Long Grain White Rice",
                ProductSuitability.EXACT_MATCH,
            ),
            (
                "102",
                "Premium Long Grain White Rice",
                ProductSuitability.EXACT_MATCH,
            ),
            (
                "103",
                "Medium Grain White Rice",
                ProductSuitability.POTENTIAL_SUBSTITUTE,
            ),
            (
                "104",
                "White Rice Flour",
                ProductSuitability.INCOMPATIBLE,
            ),
            (
                "105",
                "Rice",
                ProductSuitability.UNCERTAIN,
            ),
        )
    )


@pytest.fixture
def exact_assessment(suitability_result):

    return suitability_result.exact_matches[0]


@pytest.fixture
def substitute_assessment(suitability_result):

    return suitability_result.potential_substitutes[0]


@pytest.fixture
def accepted_result(exact_assessment):

    return evaluate_product_acceptance(
        assessment=exact_assessment,
        mandatory_constraints_verified=True,
    )


@pytest.fixture
def constraint_verifier():

    return Mock(
        side_effect=lambda assessment: (
            assessment.offer.product.product_id
            in {"101", "103"}
        )
    )


@pytest.fixture
def batch_result(
    suitability_result,
    constraint_verifier,
):

    return evaluate_product_acceptance_batch(
        suitability_result=suitability_result,
        constraint_verifier=constraint_verifier,
    )


# ============================================================
# ProductAcceptanceDecision
# ============================================================


def test_acceptance_decision_values():

    assert ProductAcceptanceDecision.ACCEPTED.value == (
        "accepted"
    )

    assert (
        ProductAcceptanceDecision.REQUIRES_APPROVAL.value
        == "requires_approval"
    )

    assert ProductAcceptanceDecision.REJECTED.value == (
        "rejected"
    )


# ============================================================
# ProductAcceptanceResult
# ============================================================


def test_create_acceptance_result(exact_assessment):

    result = ProductAcceptanceResult(
        assessment=exact_assessment,
        decision=ProductAcceptanceDecision.ACCEPTED,
        reason="Verified exact match",
    )

    assert result.assessment is exact_assessment
    assert result.decision == ProductAcceptanceDecision.ACCEPTED
    assert result.reason == "Verified exact match"


def test_reason_normalization(exact_assessment):

    result = ProductAcceptanceResult(
        assessment=exact_assessment,
        decision=ProductAcceptanceDecision.ACCEPTED,
        reason="  Verified exact match  ",
    )

    assert result.reason == "Verified exact match"


@pytest.mark.parametrize(
    "reason",
    ["", " ", "   ", "\t", "\n"],
)
def test_blank_reason(exact_assessment, reason):

    with pytest.raises(ValueError, match="cannot be blank"):

        ProductAcceptanceResult(
            assessment=exact_assessment,
            decision=ProductAcceptanceDecision.ACCEPTED,
            reason=reason,
        )


@pytest.mark.parametrize(
    "reason",
    [None, 123, True, [], {}],
)
def test_invalid_reason_type(exact_assessment, reason):

    with pytest.raises(ValueError, match="must be a string"):

        ProductAcceptanceResult(
            assessment=exact_assessment,
            decision=ProductAcceptanceDecision.ACCEPTED,
            reason=reason,
        )


@pytest.mark.parametrize(
    "assessment",
    [None, "invalid", 123, {}],
)
def test_invalid_assessment(assessment):

    with pytest.raises(ValueError, match="Invalid product suitability"):

        ProductAcceptanceResult(
            assessment=assessment,
            decision=ProductAcceptanceDecision.REJECTED,
            reason="Test rejection",
        )


@pytest.mark.parametrize(
    "decision",
    [None, "accepted", "rejected", 123],
)
def test_invalid_decision(exact_assessment, decision):

    with pytest.raises(ValueError, match="Invalid product acceptance"):

        ProductAcceptanceResult(
            assessment=exact_assessment,
            decision=decision,
            reason="Test decision",
        )


@pytest.mark.parametrize("suitability", list(ProductSuitability))
@pytest.mark.parametrize("decision", list(ProductAcceptanceDecision))
def test_decision_consistency(
    exact_assessment,
    suitability,
    decision,
):

    assessment = replace(
        exact_assessment,
        suitability=suitability,
    )

    valid = (
        decision == ProductAcceptanceDecision.REJECTED
        or (
            decision == ProductAcceptanceDecision.ACCEPTED
            and suitability == ProductSuitability.EXACT_MATCH
        )
        or (
            decision == ProductAcceptanceDecision.REQUIRES_APPROVAL
            and suitability == ProductSuitability.POTENTIAL_SUBSTITUTE
        )
    )

    if valid:

        result = ProductAcceptanceResult(
            assessment=assessment,
            decision=decision,
            reason="Controlled test decision",
        )

        assert result.decision == decision

    else:

        with pytest.raises(ValueError):

            ProductAcceptanceResult(
                assessment=assessment,
                decision=decision,
                reason="Invalid decision",
            )


def test_requirement_property(accepted_result):

    assert (
        accepted_result.requirement
        is accepted_result.assessment.requirement
    )


def test_offer_property(accepted_result):

    assert (
        accepted_result.offer
        is accepted_result.assessment.offer
    )


def test_suitability_property(accepted_result):

    assert (
        accepted_result.suitability
        == ProductSuitability.EXACT_MATCH
    )


def test_is_accepted_true(accepted_result):

    assert accepted_result.is_accepted is True


def test_is_accepted_false(exact_assessment):

    result = evaluate_product_acceptance(
        assessment=exact_assessment,
    )

    assert result.is_accepted is False


def test_pending_approval_is_not_accepted(
    substitute_assessment,
):

    result = evaluate_product_acceptance(
        assessment=substitute_assessment,
        mandatory_constraints_verified=True,
    )

    assert result.is_accepted is False


def test_acceptance_result_is_immutable(
    accepted_result,
):

    with pytest.raises(FrozenInstanceError):

        accepted_result.reason = "Modified"


# ============================================================
# Individual acceptance policy
# ============================================================


@pytest.mark.parametrize(
    "suitability,verified,expected_decision",
    [
        (
            ProductSuitability.EXACT_MATCH,
            True,
            ProductAcceptanceDecision.ACCEPTED,
        ),
        (
            ProductSuitability.EXACT_MATCH,
            False,
            ProductAcceptanceDecision.REJECTED,
        ),
        (
            ProductSuitability.POTENTIAL_SUBSTITUTE,
            True,
            ProductAcceptanceDecision.REQUIRES_APPROVAL,
        ),
        (
            ProductSuitability.POTENTIAL_SUBSTITUTE,
            False,
            ProductAcceptanceDecision.REJECTED,
        ),
        (
            ProductSuitability.INCOMPATIBLE,
            True,
            ProductAcceptanceDecision.REJECTED,
        ),
        (
            ProductSuitability.INCOMPATIBLE,
            False,
            ProductAcceptanceDecision.REJECTED,
        ),
        (
            ProductSuitability.UNCERTAIN,
            True,
            ProductAcceptanceDecision.REJECTED,
        ),
        (
            ProductSuitability.UNCERTAIN,
            False,
            ProductAcceptanceDecision.REJECTED,
        ),
    ],
)
def test_evaluate_product_acceptance(
    exact_assessment,
    suitability,
    verified,
    expected_decision,
):

    assessment = replace(
        exact_assessment,
        suitability=suitability,
    )

    result = evaluate_product_acceptance(
        assessment=assessment,
        mandatory_constraints_verified=verified,
    )

    assert result.decision == expected_decision
    assert result.assessment is assessment
    assert result.reason


def test_default_policy_fails_closed(exact_assessment):

    result = evaluate_product_acceptance(
        assessment=exact_assessment,
    )

    assert result.decision == ProductAcceptanceDecision.REJECTED

    assert result.reason == (
        "Mandatory constraints have not been verified"
    )


def test_exact_match_reason(exact_assessment):

    result = evaluate_product_acceptance(
        assessment=exact_assessment,
        mandatory_constraints_verified=True,
    )

    assert result.reason == (
        "Exact match with verified mandatory constraints"
    )


def test_substitute_reason(substitute_assessment):

    result = evaluate_product_acceptance(
        assessment=substitute_assessment,
        mandatory_constraints_verified=True,
    )

    assert result.reason == (
        "Potential substitute requires user approval"
    )


def test_incompatible_reason(suitability_result):

    assessment = suitability_result.incompatible_products[0]

    result = evaluate_product_acceptance(assessment)

    assert result.reason == (
        "Product is incompatible with the requirement"
    )


def test_uncertain_reason(suitability_result):

    assessment = suitability_result.uncertain_products[0]

    result = evaluate_product_acceptance(assessment)

    assert result.reason == (
        "Product suitability could not be established"
    )


@pytest.mark.parametrize(
    "assessment",
    [None, 123, "invalid"],
)
def test_policy_rejects_invalid_assessment(assessment):

    with pytest.raises(ValueError):

        evaluate_product_acceptance(assessment)


@pytest.mark.parametrize(
    "verified",
    [None, 0, 1, "true", "false", [], {}],
)
def test_invalid_verification_value(
    exact_assessment,
    verified,
):

    with pytest.raises(ValueError, match="must be a boolean"):

        evaluate_product_acceptance(
            assessment=exact_assessment,
            mandatory_constraints_verified=verified,
        )


# ============================================================
# ProductAcceptanceBatchResult
# ============================================================


def test_create_batch_result(
    batch_result,
    suitability_result,
):

    assert isinstance(
        batch_result,
        ProductAcceptanceBatchResult,
    )

    assert batch_result.suitability_result is suitability_result
    assert len(batch_result.results) == 5


def test_batch_results_are_tuple(batch_result):

    assert isinstance(batch_result.results, tuple)


def test_batch_preserves_assessment_order(
    batch_result,
    suitability_result,
):

    assert tuple(
        result.assessment
        for result in batch_result.results
    ) == suitability_result.assessments


def test_invalid_batch_suitability_result(batch_result):

    with pytest.raises(ValueError, match="Invalid product suitability"):

        replace(
            batch_result,
            suitability_result=None,
        )


def test_batch_requires_tuple(batch_result):

    with pytest.raises(ValueError, match="must be a tuple"):

        replace(
            batch_result,
            results=list(batch_result.results),
        )


def test_batch_rejects_invalid_result(batch_result):

    with pytest.raises(ValueError, match="Invalid product acceptance result"):

        replace(
            batch_result,
            results=(None,),
        )


def test_batch_rejects_missing_result(batch_result):

    with pytest.raises(ValueError, match="must match suitability"):

        replace(
            batch_result,
            results=batch_result.results[:-1],
        )


def test_batch_rejects_additional_result(batch_result):

    with pytest.raises(ValueError, match="must match suitability"):

        replace(
            batch_result,
            results=(
                batch_result.results
                + (batch_result.results[0],)
            ),
        )


def test_batch_rejects_incorrect_order(batch_result):

    with pytest.raises(ValueError, match="must match suitability"):

        replace(
            batch_result,
            results=tuple(
                reversed(batch_result.results)
            ),
        )


def test_batch_rejects_duplicate_result(batch_result):

    results = (
        batch_result.results[0],
        batch_result.results[0],
        *batch_result.results[2:],
    )

    with pytest.raises(ValueError, match="must match suitability"):

        replace(
            batch_result,
            results=results,
        )


def test_batch_is_immutable(batch_result):

    with pytest.raises(FrozenInstanceError):

        batch_result.results = ()


# ============================================================
# Batch result grouping
# ============================================================


def test_accepted_results(batch_result):

    assert len(batch_result.accepted_results) == 1

    assert (
        batch_result.accepted_results[0]
        .offer.product.product_id
        == "101"
    )


def test_approval_required_results(batch_result):

    assert len(batch_result.approval_required_results) == 1

    assert (
        batch_result.approval_required_results[0]
        .offer.product.product_id
        == "103"
    )


def test_rejected_results(batch_result):

    assert len(batch_result.rejected_results) == 3

    product_ids = {
        result.offer.product.product_id
        for result in batch_result.rejected_results
    }

    assert product_ids == {"102", "104", "105"}


@pytest.mark.parametrize(
    "decision",
    list(ProductAcceptanceDecision),
)
def test_get_results_by_decision(
    batch_result,
    decision,
):

    expected = tuple(
        result
        for result in batch_result.results
        if result.decision == decision
    )

    assert (
        batch_result.get_results_by_decision(decision)
        == expected
    )


def test_all_results_accounted_for(batch_result):

    assert (
        len(batch_result.accepted_results)
        + len(batch_result.approval_required_results)
        + len(batch_result.rejected_results)
    ) == len(batch_result.results)


def test_accepted_offers(batch_result):

    assert len(batch_result.accepted_offers) == 1

    assert (
        batch_result.accepted_offers[0].product.product_id
        == "101"
    )


def test_accepted_offers_preserve_original_offer(
    batch_result,
):

    assert (
        batch_result.accepted_offers[0]
        is batch_result.accepted_results[0].offer
    )


def test_accepted_offers_are_tuple(batch_result):

    assert isinstance(batch_result.accepted_offers, tuple)


def test_accepted_offers_exclude_substitutes(batch_result):

    accepted_ids = {
        offer.product.product_id
        for offer in batch_result.accepted_offers
    }

    assert "103" not in accepted_ids


# ============================================================
# Batch acceptance evaluation
# ============================================================


def test_batch_without_verifier(suitability_result):

    result = evaluate_product_acceptance_batch(
        suitability_result
    )

    assert result.accepted_results == ()
    assert result.approval_required_results == ()
    assert result.accepted_offers == ()
    assert len(result.rejected_results) == 5


def test_batch_with_successful_verification(suitability_result):

    verifier = Mock(return_value=True)

    result = evaluate_product_acceptance_batch(
        suitability_result,
        constraint_verifier=verifier,
    )

    assert len(result.accepted_results) == 2
    assert len(result.approval_required_results) == 1
    assert len(result.rejected_results) == 2


def test_batch_with_failed_verification(suitability_result):

    verifier = Mock(return_value=False)

    result = evaluate_product_acceptance_batch(
        suitability_result,
        constraint_verifier=verifier,
    )

    assert len(result.rejected_results) == 5
    assert result.accepted_results == ()


def test_verifier_called_individually(
    suitability_result,
    constraint_verifier,
):

    evaluate_product_acceptance_batch(
        suitability_result,
        constraint_verifier=constraint_verifier,
    )

    assert constraint_verifier.call_count == 3


def test_verifier_only_evaluates_eligible_classifications(
    suitability_result,
):

    verifier = Mock(return_value=True)

    evaluate_product_acceptance_batch(
        suitability_result,
        constraint_verifier=verifier,
    )

    evaluated = tuple(
        call.args[0]
        for call in verifier.call_args_list
    )

    expected = tuple(
        assessment
        for assessment in suitability_result.assessments
        if assessment.suitability in (
            ProductSuitability.EXACT_MATCH,
            ProductSuitability.POTENTIAL_SUBSTITUTE,
        )
    )

    assert evaluated == expected


def test_verifier_not_called_for_incompatible_products(
    make_suitability_result,
):

    result = make_suitability_result(
        (
            (
                "104",
                "White Rice Flour",
                ProductSuitability.INCOMPATIBLE,
            ),
        )
    )

    verifier = Mock(return_value=True)

    batch = evaluate_product_acceptance_batch(
        result,
        constraint_verifier=verifier,
    )

    verifier.assert_not_called()

    assert len(batch.rejected_results) == 1


def test_verifier_not_called_for_uncertain_products(
    make_suitability_result,
):

    result = make_suitability_result(
        (
            (
                "105",
                "Rice",
                ProductSuitability.UNCERTAIN,
            ),
        )
    )

    verifier = Mock(return_value=True)

    batch = evaluate_product_acceptance_batch(
        result,
        constraint_verifier=verifier,
    )

    verifier.assert_not_called()

    assert len(batch.rejected_results) == 1


def test_empty_suitability_result(make_suitability_result):

    result = make_suitability_result(())

    verifier = Mock(return_value=True)

    batch = evaluate_product_acceptance_batch(
        result,
        constraint_verifier=verifier,
    )

    assert batch.results == ()
    assert batch.accepted_results == ()
    assert batch.rejected_results == ()
    assert batch.approval_required_results == ()
    assert batch.accepted_offers == ()

    verifier.assert_not_called()


@pytest.mark.parametrize(
    "result",
    [None, "invalid", 123, []],
)
def test_invalid_batch_input(result):

    with pytest.raises(ValueError):

        evaluate_product_acceptance_batch(result)


@pytest.mark.parametrize(
    "verifier",
    [True, False, 123, "invalid", []],
)
def test_invalid_constraint_verifier(
    suitability_result,
    verifier,
):

    with pytest.raises(ValueError, match="must be callable"):

        evaluate_product_acceptance_batch(
            suitability_result,
            constraint_verifier=verifier,
        )


@pytest.mark.parametrize(
    "verification_result",
    [None, 1, 0, "true", [], {}],
)
def test_invalid_verifier_response(
    suitability_result,
    verification_result,
):

    verifier = Mock(
        return_value=verification_result,
    )

    with pytest.raises(ValueError, match="must be a boolean"):

        evaluate_product_acceptance_batch(
            suitability_result,
            constraint_verifier=verifier,
        )


def test_verifier_error_propagates(suitability_result):

    verifier = Mock(
        side_effect=RuntimeError(
            "Verification service unavailable"
        )
    )

    with pytest.raises(
        RuntimeError,
        match="Verification service unavailable",
    ):

        evaluate_product_acceptance_batch(
            suitability_result,
            constraint_verifier=verifier,
        )


def test_batch_preserves_original_assessments(
    suitability_result,
    constraint_verifier,
):

    original_assessments = suitability_result.assessments

    evaluate_product_acceptance_batch(
        suitability_result,
        constraint_verifier=constraint_verifier,
    )

    assert (
        suitability_result.assessments
        is original_assessments
    )


# ============================================================
# Complete acceptance workflow
# ============================================================


def test_complete_acceptance_workflow(
    suitability_result,
    constraint_verifier,
):

    result = evaluate_product_acceptance_batch(
        suitability_result,
        constraint_verifier=constraint_verifier,
    )

    assert len(result.results) == 5
    assert len(result.accepted_results) == 1
    assert len(result.approval_required_results) == 1
    assert len(result.rejected_results) == 3

    assert len(result.accepted_offers) == 1

    accepted_offer = result.accepted_offers[0]

    assert accepted_offer.product.product_id == "101"

    assert accepted_offer.product.name == (
        "Long Grain White Rice"
    )