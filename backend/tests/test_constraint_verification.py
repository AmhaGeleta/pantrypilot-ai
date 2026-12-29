from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from backend.domain.basket_cost_calculator import (
    BasketRequirement,
)

from backend.integrations.retailers.models import (
    RetailerProduct,
    RetailerLocation,
    RetailerOffer,
)

from backend.domain.product_relevance_scorer import (
    ScoredProductCandidate,
)

from backend.domain.semantic_product_relevance import (
    SemanticProductCandidate,
)

from backend.domain.hybrid_product_relevance import (
    HybridProductCandidate,
)

from backend.domain.product_suitability import (
    ProductSuitability,
    ProductSuitabilityAssessment,
)

from backend.domain.ingredient_constraint import (
    IngredientConstraint,
    IngredientConstraintSet,
)

from backend.domain.product_evidence import (
    ProductEvidence,
    ProductEvidenceSet,
)

from backend.domain.constraint_verification import (
    ConstraintVerificationStatus,
    ConstraintVerificationResult,
    verify_constraint,
    verify_ingredient_constraints,
)

from backend.domain.product_acceptance_policy import (
    ProductAcceptanceDecision,
    evaluate_product_acceptance_with_evidence,
)


# ============================================================
# Fixtures
# ============================================================


@pytest.fixture
def requirement():

    return BasketRequirement(
        ingredient_id=5,
        quantity=Decimal("1500"),
        unit="milliliter",
    )


@pytest.fixture
def product():

    return RetailerProduct(
        retailer="kroger",
        product_id="100",
        name="Lactose Free 2% Milk",
        package_size="1/2 gal",
    )


@pytest.fixture
def constraint():

    return IngredientConstraint(
        attribute="fat_percentage",
        expected_value="2",
    )


@pytest.fixture
def evidence():

    return ProductEvidence(
        retailer="kroger",
        product_id="100",
        attribute="fat_percentage",
        observed_value="2",
        source="test",
        source_reference="test-product-100",
        evidence_text="2% Reduced Fat Milk",
        observed_at=datetime.now(timezone.utc),
    )


@pytest.fixture
def make_evidence_set(product, evidence):

    def factory(values):

        return ProductEvidenceSet(
            product=product,
            evidence=tuple(
                replace(
                    evidence,
                    observed_value=value,
                    evidence_text=f"Test value: {value}",
                )
                for value in values
            ),
        )

    return factory


@pytest.fixture
def evidence_set(make_evidence_set):

    return make_evidence_set(("2",))


@pytest.fixture
def constraint_set(requirement, constraint):

    return IngredientConstraintSet(
        requirement=requirement,
        constraints=(constraint,),
        is_confirmed=True,
    )


@pytest.fixture
def verification_result(constraint, evidence_set):

    return verify_constraint(
        constraint=constraint,
        trusted_evidence=evidence_set,
    )


@pytest.fixture
def assessment(requirement, product):

    location = RetailerLocation(
        retailer="kroger",
        location_id="100",
        name="Test Store",
        postal_code="87111",
    )

    offer = RetailerOffer(
        product=product,
        location=location,
        regular_price=Decimal("3.69"),
        promotional_price=Decimal("3.29"),
        currency="USD",
        in_stock=True,
        item_id="100",
        observed_at=datetime.now(timezone.utc),
    )

    lexical_candidate = ScoredProductCandidate(
        requirement=requirement,
        offer=offer,
        lexical_score=1.0,
    )

    semantic_candidate = SemanticProductCandidate(
        lexical_candidate=lexical_candidate,
        semantic_score=0.9,
    )

    hybrid_candidate = HybridProductCandidate(
        semantic_candidate=semantic_candidate,
        lexical_weight=0.3,
    )

    return ProductSuitabilityAssessment(
        hybrid_candidate=hybrid_candidate,
        suitability=ProductSuitability.EXACT_MATCH,
        reason="Controlled test assessment",
    )


# ============================================================
# ConstraintVerificationStatus
# ============================================================


def test_verification_status_values():

    assert ConstraintVerificationStatus.SATISFIED.value == (
        "satisfied"
    )

    assert ConstraintVerificationStatus.VIOLATED.value == (
        "violated"
    )

    assert ConstraintVerificationStatus.UNVERIFIED.value == (
        "unverified"
    )


# ============================================================
# ConstraintVerificationResult
# ============================================================


def test_create_verification_result(verification_result):

    assert (
        verification_result.status
        == ConstraintVerificationStatus.SATISFIED
    )

    assert verification_result.reason
    assert len(verification_result.evidence) == 1


def test_reason_normalization(verification_result):

    result = replace(
        verification_result,
        reason="  Verified constraint  ",
    )

    assert result.reason == "Verified constraint"


@pytest.mark.parametrize(
    "reason",
    ["", " ", "\t", "\n"],
)
def test_blank_reason(verification_result, reason):

    with pytest.raises(ValueError, match="cannot be blank"):

        replace(
            verification_result,
            reason=reason,
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("constraint", None),
        ("status", "satisfied"),
        ("reason", None),
        ("reason", 123),
        ("evidence", []),
        ("evidence", (None,)),
    ],
)
def test_invalid_result_fields(
    verification_result,
    field,
    value,
):

    with pytest.raises(ValueError):

        replace(
            verification_result,
            **{field: value},
        )


def test_evidence_attribute_mismatch(
    verification_result,
    evidence,
):

    with pytest.raises(
        ValueError,
        match="Evidence must match the constraint attribute",
    ):

        replace(
            verification_result,
            evidence=(
                replace(evidence, attribute="lactose_free"),
            ),
        )


def test_evidence_from_different_products(
    verification_result,
    evidence,
):

    with pytest.raises(
        ValueError,
        match="Evidence must belong to the same product",
    ):

        replace(
            verification_result,
            evidence=(
                evidence,
                replace(evidence, product_id="200"),
            ),
        )


def test_evidence_from_different_retailers(
    verification_result,
    evidence,
):

    with pytest.raises(
        ValueError,
        match="Evidence must belong to the same product",
    ):

        replace(
            verification_result,
            evidence=(
                evidence,
                replace(evidence, retailer="walmart"),
            ),
        )


@pytest.mark.parametrize(
    "status,values,valid",
    [
        (
            ConstraintVerificationStatus.SATISFIED,
            ("2",),
            True,
        ),
        (
            ConstraintVerificationStatus.SATISFIED,
            ("2", "2"),
            True,
        ),
        (
            ConstraintVerificationStatus.SATISFIED,
            (),
            False,
        ),
        (
            ConstraintVerificationStatus.SATISFIED,
            ("1",),
            False,
        ),
        (
            ConstraintVerificationStatus.SATISFIED,
            ("1", "2"),
            False,
        ),
        (
            ConstraintVerificationStatus.VIOLATED,
            ("1",),
            True,
        ),
        (
            ConstraintVerificationStatus.VIOLATED,
            ("1", "1"),
            True,
        ),
        (
            ConstraintVerificationStatus.VIOLATED,
            (),
            False,
        ),
        (
            ConstraintVerificationStatus.VIOLATED,
            ("2",),
            False,
        ),
        (
            ConstraintVerificationStatus.VIOLATED,
            ("1", "2"),
            False,
        ),
        (
            ConstraintVerificationStatus.UNVERIFIED,
            (),
            True,
        ),
        (
            ConstraintVerificationStatus.UNVERIFIED,
            ("2",),
            True,
        ),
        (
            ConstraintVerificationStatus.UNVERIFIED,
            ("1",),
            True,
        ),
        (
            ConstraintVerificationStatus.UNVERIFIED,
            ("1", "2"),
            True,
        ),
    ],
)
def test_verification_result_consistency(
    constraint,
    make_evidence_set,
    status,
    values,
    valid,
):

    records = make_evidence_set(values).evidence

    if valid:

        result = ConstraintVerificationResult(
            constraint=constraint,
            status=status,
            evidence=records,
            reason="Controlled verification result",
        )

        assert result.status == status

    else:

        with pytest.raises(ValueError):

            ConstraintVerificationResult(
                constraint=constraint,
                status=status,
                evidence=records,
                reason="Invalid verification result",
            )


def test_verification_result_is_immutable(
    verification_result,
):

    with pytest.raises(FrozenInstanceError):

        verification_result.status = (
            ConstraintVerificationStatus.VIOLATED
        )


# ============================================================
# Individual constraint verification
# ============================================================


@pytest.mark.parametrize(
    "values,expected_status,expected_reason",
    [
        (
            ("2",),
            ConstraintVerificationStatus.SATISFIED,
            "Observed value matches expected value",
        ),
        (
            ("2", "2"),
            ConstraintVerificationStatus.SATISFIED,
            "Observed value matches expected value",
        ),
        (
            ("1",),
            ConstraintVerificationStatus.VIOLATED,
            "Observed value differs from expected value",
        ),
        (
            ("1", "1"),
            ConstraintVerificationStatus.VIOLATED,
            "Observed value differs from expected value",
        ),
        (
            (),
            ConstraintVerificationStatus.UNVERIFIED,
            "No supporting evidence available",
        ),
        (
            ("1", "2"),
            ConstraintVerificationStatus.UNVERIFIED,
            "Conflicting product evidence",
        ),
        (
            ("1", "3"),
            ConstraintVerificationStatus.UNVERIFIED,
            "Conflicting product evidence",
        ),
    ],
)
def test_verify_constraint(
    constraint,
    make_evidence_set,
    values,
    expected_status,
    expected_reason,
):

    result = verify_constraint(
        constraint=constraint,
        trusted_evidence=make_evidence_set(values),
    )

    assert result.status == expected_status
    assert result.reason == expected_reason
    assert result.constraint is constraint


def test_unrelated_evidence_is_ignored(
    constraint,
    evidence_set,
):

    unrelated = ProductEvidenceSet(
        product=evidence_set.product,
        evidence=(
            replace(
                evidence_set.evidence[0],
                attribute="lactose_free",
                observed_value="true",
            ),
        ),
    )

    result = verify_constraint(
        constraint,
        unrelated,
    )

    assert result.status == ConstraintVerificationStatus.UNVERIFIED
    assert result.evidence == ()


def test_verify_constraint_preserves_evidence(
    constraint,
    evidence_set,
):

    result = verify_constraint(
        constraint,
        evidence_set,
    )

    assert result.evidence[0] is evidence_set.evidence[0]


def test_verify_invalid_constraint(evidence_set):

    with pytest.raises(ValueError):

        verify_constraint(None, evidence_set)


def test_verify_invalid_evidence_set(constraint):

    with pytest.raises(ValueError):

        verify_constraint(constraint, None)


# ============================================================
# Verify all ingredient constraints
# ============================================================


@pytest.mark.parametrize(
    "confirmed,values,expected",
    [
        (True, ("2",), True),
        (False, ("2",), False),
        (True, ("1",), False),
        (True, (), False),
        (True, ("1", "2"), False),
    ],
)
def test_verify_ingredient_constraints(
    constraint_set,
    make_evidence_set,
    confirmed,
    values,
    expected,
):

    verified, results = verify_ingredient_constraints(
        constraint_set=replace(
            constraint_set,
            is_confirmed=confirmed,
        ),
        trusted_evidence=make_evidence_set(values),
    )

    assert verified is expected
    assert len(results) == 1


@pytest.mark.parametrize(
    "confirmed",
    [True, False],
)
def test_verify_empty_constraint_set(
    constraint_set,
    evidence_set,
    confirmed,
):

    verified, results = verify_ingredient_constraints(
        constraint_set=replace(
            constraint_set,
            constraints=(),
            is_confirmed=confirmed,
        ),
        trusted_evidence=evidence_set,
    )

    assert verified is confirmed
    assert results == ()


def test_verify_multiple_constraints(
    constraint_set,
    evidence_set,
    evidence,
):

    constraints = (
        IngredientConstraint("lactose_free", "true"),
        IngredientConstraint("fat_percentage", "2"),
    )

    verified, results = verify_ingredient_constraints(
        constraint_set=replace(
            constraint_set,
            constraints=constraints,
        ),
        trusted_evidence=replace(
            evidence_set,
            evidence=(
                evidence,
                replace(
                    evidence,
                    attribute="lactose_free",
                    observed_value="true",
                    evidence_text="Lactose Free",
                ),
            ),
        ),
    )

    assert verified is True
    assert len(results) == 2

    assert tuple(
        result.constraint
        for result in results
    ) == constraints


def test_one_unverified_constraint_prevents_verification(
    constraint_set,
    evidence_set,
):

    constraints = (
        IngredientConstraint("fat_percentage", "2"),
        IngredientConstraint("lactose_free", "true"),
    )

    verified, results = verify_ingredient_constraints(
        constraint_set=replace(
            constraint_set,
            constraints=constraints,
        ),
        trusted_evidence=evidence_set,
    )

    assert verified is False

    assert results[0].status == (
        ConstraintVerificationStatus.SATISFIED
    )

    assert results[1].status == (
        ConstraintVerificationStatus.UNVERIFIED
    )


def test_invalid_constraint_set(evidence_set):

    with pytest.raises(ValueError):

        verify_ingredient_constraints(
            None,
            evidence_set,
        )


def test_invalid_batch_evidence_set(constraint_set):

    with pytest.raises(ValueError):

        verify_ingredient_constraints(
            constraint_set,
            None,
        )


# ============================================================
# Integration with product acceptance policy
# ============================================================


@pytest.mark.parametrize(
    "suitability,confirmed,values,expected_decision",
    [
        (
            ProductSuitability.EXACT_MATCH,
            True,
            ("2",),
            ProductAcceptanceDecision.ACCEPTED,
        ),
        (
            ProductSuitability.EXACT_MATCH,
            True,
            ("1",),
            ProductAcceptanceDecision.REJECTED,
        ),
        (
            ProductSuitability.EXACT_MATCH,
            True,
            (),
            ProductAcceptanceDecision.REJECTED,
        ),
        (
            ProductSuitability.EXACT_MATCH,
            True,
            ("1", "2"),
            ProductAcceptanceDecision.REJECTED,
        ),
        (
            ProductSuitability.EXACT_MATCH,
            False,
            ("2",),
            ProductAcceptanceDecision.REJECTED,
        ),
        (
            ProductSuitability.POTENTIAL_SUBSTITUTE,
            True,
            ("2",),
            ProductAcceptanceDecision.REQUIRES_APPROVAL,
        ),
        (
            ProductSuitability.POTENTIAL_SUBSTITUTE,
            True,
            ("1",),
            ProductAcceptanceDecision.REJECTED,
        ),
        (
            ProductSuitability.INCOMPATIBLE,
            True,
            ("2",),
            ProductAcceptanceDecision.REJECTED,
        ),
        (
            ProductSuitability.UNCERTAIN,
            True,
            ("2",),
            ProductAcceptanceDecision.REJECTED,
        ),
    ],
)
def test_acceptance_with_evidence(
    assessment,
    constraint_set,
    make_evidence_set,
    suitability,
    confirmed,
    values,
    expected_decision,
):

    result, verification_results = (
        evaluate_product_acceptance_with_evidence(
            assessment=replace(
                assessment,
                suitability=suitability,
            ),
            constraint_set=replace(
                constraint_set,
                is_confirmed=confirmed,
            ),
            trusted_evidence=make_evidence_set(values),
        )
    )

    assert result.decision == expected_decision
    assert len(verification_results) == 1

    assert result.is_accepted == (
        expected_decision == ProductAcceptanceDecision.ACCEPTED
    )


@pytest.mark.parametrize(
    "parameter",
    [
        "assessment",
        "constraint_set",
        "trusted_evidence",
    ],
)
def test_invalid_acceptance_input(
    assessment,
    constraint_set,
    evidence_set,
    parameter,
):

    arguments = {
        "assessment": assessment,
        "constraint_set": constraint_set,
        "trusted_evidence": evidence_set,
    }

    arguments[parameter] = None

    with pytest.raises(ValueError):

        evaluate_product_acceptance_with_evidence(
            **arguments
        )


def test_acceptance_requirement_mismatch(
    assessment,
    constraint_set,
    evidence_set,
):

    different_requirement = replace(
        constraint_set.requirement,
        ingredient_id=99,
    )

    with pytest.raises(
        ValueError,
        match="Constraint set must match",
    ):

        evaluate_product_acceptance_with_evidence(
            assessment=assessment,
            constraint_set=replace(
                constraint_set,
                requirement=different_requirement,
            ),
            trusted_evidence=evidence_set,
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"retailer": "walmart"},
        {"product_id": "200"},
    ],
)
def test_acceptance_product_mismatch(
    assessment,
    constraint_set,
    evidence_set,
    changes,
):

    different_product = replace(
        evidence_set.product,
        **changes,
    )

    different_evidence_set = ProductEvidenceSet(
        product=different_product,
        evidence=(),
    )

    with pytest.raises(
        ValueError,
        match="Evidence must belong to the assessed product",
    ):

        evaluate_product_acceptance_with_evidence(
            assessment,
            constraint_set,
            different_evidence_set,
        )


def test_acceptance_normalizes_product_identity(
    assessment,
    constraint_set,
    evidence_set,
):

    normalized_evidence_set = replace(
        evidence_set,
        product=replace(
            evidence_set.product,
            retailer=" KROGER ",
            product_id=" 100 ",
        ),
    )

    result, _ = evaluate_product_acceptance_with_evidence(
        assessment,
        constraint_set,
        normalized_evidence_set,
    )

    assert result.is_accepted is True


def test_acceptance_preserves_verification_details(
    assessment,
    constraint_set,
    evidence_set,
):

    result, verification_results = (
        evaluate_product_acceptance_with_evidence(
            assessment,
            constraint_set,
            evidence_set,
        )
    )

    assert result.assessment is assessment

    assert verification_results[0].constraint is (
        constraint_set.constraints[0]
    )

    assert verification_results[0].evidence[0] is (
        evidence_set.evidence[0]
    )