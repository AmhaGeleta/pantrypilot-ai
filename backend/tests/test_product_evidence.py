from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone

import pytest

from backend.integrations.retailers.models import (
    RetailerProduct,
)

from backend.domain.product_evidence import (
    ProductEvidence,
    ProductEvidenceSet,
)


@pytest.fixture
def product():

    return RetailerProduct(
        retailer="kroger",
        product_id="ABC123",
        name="Lactose Free 2% Milk",
    )


@pytest.fixture
def evidence():

    return ProductEvidence(
        retailer="kroger",
        product_id="ABC123",
        attribute="lactose_free",
        observed_value="true",
        source="retailer_product_name",
        source_reference="Product-ABC123",
        evidence_text="Lactose Free 2% Reduced Fat Milk",
        observed_at=datetime.now(timezone.utc),
    )


@pytest.fixture
def fat_evidence(evidence):

    return replace(
        evidence,
        attribute="fat_percentage",
        observed_value="2",
    )


@pytest.fixture
def evidence_set(product, evidence, fat_evidence):

    return ProductEvidenceSet(
        product=product,
        evidence=(evidence, fat_evidence),
    )


# ============================================================
# ProductEvidence
# ============================================================


def test_create_product_evidence(evidence):

    assert evidence.retailer == "kroger"
    assert evidence.product_id == "ABC123"
    assert evidence.attribute == "lactose_free"
    assert evidence.observed_value == "true"
    assert evidence.source == "retailer_product_name"
    assert evidence.source_reference == "Product-ABC123"
    assert evidence.evidence_text == (
        "Lactose Free 2% Reduced Fat Milk"
    )


@pytest.mark.parametrize(
    "field,value,expected",
    [
        ("retailer", "  KROGER  ", "kroger"),
        ("product_id", "  ABC123  ", "ABC123"),
        ("attribute", "  LACTOSE_FREE  ", "lactose_free"),
        ("observed_value", "  TRUE  ", "true"),
        (
            "source",
            " RETAILER_PRODUCT_NAME ",
            "retailer_product_name",
        ),
        (
            "source_reference",
            " Product-ABC123 ",
            "Product-ABC123",
        ),
    ],
)
def test_field_normalization(
    evidence,
    field,
    value,
    expected,
):

    result = replace(
        evidence,
        **{field: value},
    )

    assert getattr(result, field) == expected


def test_product_id_preserves_leading_zeros(evidence):

    result = replace(
        evidence,
        product_id="  0001111082556  ",
    )

    assert result.product_id == "0001111082556"


def test_evidence_text_is_preserved(evidence):

    original_text = "  Lactose Free\n2% Reduced Fat Milk  "

    result = replace(
        evidence,
        evidence_text=original_text,
    )

    assert result.evidence_text == original_text


@pytest.mark.parametrize(
    "field",
    [
        "retailer",
        "product_id",
        "attribute",
        "observed_value",
        "source",
        "source_reference",
        "evidence_text",
    ],
)
@pytest.mark.parametrize("value", [None, 123, True])
def test_invalid_field_type(
    evidence,
    field,
    value,
):

    with pytest.raises(ValueError, match="must be a string"):

        replace(
            evidence,
            **{field: value},
        )


@pytest.mark.parametrize(
    "field",
    [
        "retailer",
        "product_id",
        "attribute",
        "observed_value",
        "source",
        "source_reference",
        "evidence_text",
    ],
)
@pytest.mark.parametrize("value", ["", " ", "\t\n"])
def test_blank_field(
    evidence,
    field,
    value,
):

    with pytest.raises(ValueError, match="cannot be blank"):

        replace(
            evidence,
            **{field: value},
        )


def test_utc_timestamp_preserved(evidence):

    timestamp = datetime(
        2026,
        1,
        1,
        12,
        0,
        tzinfo=timezone.utc,
    )

    result = replace(
        evidence,
        observed_at=timestamp,
    )

    assert result.observed_at == timestamp
    assert result.observed_at.tzinfo == timezone.utc


def test_timestamp_conversion_to_utc(evidence):

    local_timestamp = datetime(
        2026,
        1,
        1,
        8,
        0,
        tzinfo=timezone(timedelta(hours=-7)),
    )

    result = replace(
        evidence,
        observed_at=local_timestamp,
    )

    assert result.observed_at == datetime(
        2026,
        1,
        1,
        15,
        0,
        tzinfo=timezone.utc,
    )

    assert result.observed_at.tzinfo == timezone.utc


@pytest.mark.parametrize(
    "timestamp",
    [None, "2026-01-01", 123],
)
def test_invalid_timestamp(
    evidence,
    timestamp,
):

    with pytest.raises(ValueError, match="must be a datetime"):

        replace(
            evidence,
            observed_at=timestamp,
        )


def test_naive_timestamp_rejected(evidence):

    with pytest.raises(
        ValueError,
        match="must be timezone-aware",
    ):

        replace(
            evidence,
            observed_at=datetime(2026, 1, 1),
        )


def test_evidence_is_immutable(evidence):

    with pytest.raises(FrozenInstanceError):

        evidence.observed_value = "false"


# ============================================================
# ProductEvidenceSet
# ============================================================


def test_create_evidence_set(
    evidence_set,
    product,
    evidence,
    fat_evidence,
):

    assert evidence_set.product is product

    assert evidence_set.evidence == (
        evidence,
        fat_evidence,
    )


def test_empty_evidence_set(product):

    result = ProductEvidenceSet(
        product=product,
        evidence=(),
    )

    assert result.evidence == ()


def test_invalid_product(evidence):

    with pytest.raises(ValueError, match="Invalid retailer product"):

        ProductEvidenceSet(
            product=None,
            evidence=(evidence,),
        )


def test_evidence_must_be_tuple(product, evidence):

    with pytest.raises(ValueError, match="must be a tuple"):

        ProductEvidenceSet(
            product=product,
            evidence=[evidence],
        )


def test_blank_product_retailer(product):

    with pytest.raises(ValueError, match="retailer cannot be blank"):

        ProductEvidenceSet(
            product=replace(product, retailer=" "),
            evidence=(),
        )


def test_blank_product_id(product):

    with pytest.raises(ValueError, match="Product ID cannot be blank"):

        ProductEvidenceSet(
            product=replace(product, product_id=" "),
            evidence=(),
        )


def test_invalid_evidence_record(product):

    with pytest.raises(ValueError, match="Invalid product evidence record"):

        ProductEvidenceSet(
            product=product,
            evidence=(None,),
        )


def test_evidence_retailer_mismatch(
    product,
    evidence,
):

    with pytest.raises(
        ValueError,
        match="Evidence retailer must match product retailer",
    ):

        ProductEvidenceSet(
            product=product,
            evidence=(
                replace(evidence, retailer="walmart"),
            ),
        )


def test_evidence_product_id_mismatch(
    product,
    evidence,
):

    with pytest.raises(
        ValueError,
        match="Evidence product ID must match product ID",
    ):

        ProductEvidenceSet(
            product=product,
            evidence=(
                replace(evidence, product_id="200"),
            ),
        )


def test_retailer_normalization(
    product,
    evidence,
):

    result = ProductEvidenceSet(
        product=replace(product, retailer=" KROGER "),
        evidence=(evidence,),
    )

    assert result.evidence == (evidence,)


def test_product_id_whitespace_normalization(
    product,
    evidence,
):

    result = ProductEvidenceSet(
        product=replace(product, product_id=" ABC123 "),
        evidence=(evidence,),
    )

    assert result.evidence == (evidence,)


def test_product_id_is_case_sensitive(
    product,
    evidence,
):

    with pytest.raises(
        ValueError,
        match="Evidence product ID must match product ID",
    ):

        ProductEvidenceSet(
            product=product,
            evidence=(
                replace(evidence, product_id="abc123"),
            ),
        )


def test_conflicting_evidence_is_preserved(
    product,
    evidence,
):

    conflicting = replace(
        evidence,
        observed_value="false",
    )

    result = ProductEvidenceSet(
        product=product,
        evidence=(evidence, conflicting),
    )

    assert len(result.evidence) == 2

    assert {
        record.observed_value
        for record in result.evidence
    } == {"true", "false"}


def test_evidence_set_is_immutable(evidence_set):

    with pytest.raises(FrozenInstanceError):

        evidence_set.evidence = ()


# ============================================================
# Evidence lookup
# ============================================================


@pytest.mark.parametrize(
    "attribute",
    [
        "lactose_free",
        "LACTOSE_FREE",
        "  Lactose_Free  ",
        "\tlactose_free\n",
    ],
)
def test_get_evidence(
    evidence_set,
    evidence,
    attribute,
):

    assert evidence_set.get_evidence(attribute) == (
        evidence,
    )


def test_get_multiple_evidence_records(
    product,
    evidence,
    fat_evidence,
):

    additional = replace(
        evidence,
        source="manufacturer_metadata",
        source_reference="Test-Manufacturer-ABC123",
    )

    result = ProductEvidenceSet(
        product=product,
        evidence=(
            evidence,
            fat_evidence,
            additional,
        ),
    )

    assert result.get_evidence("lactose_free") == (
        evidence,
        additional,
    )


def test_missing_evidence(evidence_set):

    assert evidence_set.get_evidence("organic") == ()


def test_lookup_empty_evidence_set(product):

    result = ProductEvidenceSet(
        product=product,
        evidence=(),
    )

    assert result.get_evidence("lactose_free") == ()


def test_lookup_preserves_original_object(
    evidence_set,
    evidence,
):

    assert (
        evidence_set.get_evidence("lactose_free")[0]
        is evidence
    )


@pytest.mark.parametrize(
    "attribute",
    [None, 123, True, []],
)
def test_invalid_lookup_attribute(
    evidence_set,
    attribute,
):

    with pytest.raises(ValueError, match="must be a string"):

        evidence_set.get_evidence(attribute)


@pytest.mark.parametrize(
    "attribute",
    ["", " ", "\t", "\n"],
)
def test_blank_lookup_attribute(
    evidence_set,
    attribute,
):

    with pytest.raises(ValueError, match="cannot be blank"):

        evidence_set.get_evidence(attribute)