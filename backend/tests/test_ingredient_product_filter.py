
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
    ExcludedProductCandidate,
    ProductCandidateFilterResult,
    filter_product_candidates,
)

from backend.integrations.retailers.models import (
    RetailerLocation,
    RetailerProduct,
    RetailerOffer,
)


# ============================================================
# FIXTURES
# ============================================================


@pytest.fixture
def query():

    return IngredientSearchQuery(
        ingredient_id=5,
        ingredient_name="Lactose-free 2% Milk",
    )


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

    def _make_offer(
        *,
        product_id="1001",
        name="Lactose-Free 2% Milk",
        package_size="1/2 gal",
        regular_price=Decimal("3.69"),
        promotional_price=None,
        currency="USD",
        in_stock=True,
        product_retailer="kroger",
        location_retailer="kroger",
        location_id="100",
    ):

        product = RetailerProduct(
            retailer=product_retailer,
            product_id=product_id,
            name=name,
            package_size=package_size,
        )

        offer_location = replace(
            location,
            retailer=location_retailer,
            location_id=location_id,
        )

        return RetailerOffer(
            product=product,
            location=offer_location,
            regular_price=regular_price,
            promotional_price=promotional_price,
            currency=currency,
            in_stock=in_stock,
            observed_at=datetime(
                2026, 12, 26,
                tzinfo=timezone.utc,
            ),
        )

    return _make_offer


@pytest.fixture
def make_search_result(query, location):

    def _make_search_result(
        *offers,
        failure_reason=None,
    ):

        return IngredientProductSearchResult(
            query=query,
            location=location,
            offers=tuple(offers),
            failure_reason=failure_reason,
        )

    return _make_search_result


# ============================================================
# RESULT MODELS
# ============================================================


def test_create_excluded_product_candidate(make_offer):

    offer = make_offer()

    candidate = ExcludedProductCandidate(
        offer=offer,
        reason="Product is out of stock",
    )

    assert candidate.offer == offer

    assert candidate.reason == (
        "Product is out of stock"
    )


def test_excluded_candidate_is_immutable(make_offer):

    candidate = ExcludedProductCandidate(
        offer=make_offer(),
        reason="Invalid price",
    )

    with pytest.raises(FrozenInstanceError):

        candidate.reason = "Another reason"


def test_create_filter_result(
    make_offer,
    make_search_result,
):

    offer = make_offer()

    search_result = make_search_result(offer)

    result = ProductCandidateFilterResult(
        requirement=requirement,
        search_result=search_result,
        eligible_offers=(offer,),
        excluded_candidates=(),
    )

    assert result.requirement == requirement
    assert result.search_result == search_result
    assert result.eligible_offers == (offer,)
    assert result.excluded_candidates == ()


def test_filter_result_is_immutable(
    make_search_result,
):

    result = ProductCandidateFilterResult(
        requirement=requirement,
        search_result=make_search_result(),
        eligible_offers=(),
        excluded_candidates=(),
    )

    with pytest.raises(FrozenInstanceError):

        result.eligible_offers = ()


# ============================================================
# SUCCESSFUL FILTERING
# ============================================================


def test_filter_valid_offer(
    make_offer,
    make_search_result,
    requirement,
):

    offer = make_offer()

    search_result = make_search_result(offer)

    result = filter_product_candidates(
        search_result=search_result,
        requirement=requirement,
    )

    assert isinstance(
        result,
        ProductCandidateFilterResult,
    )

    assert result.search_result == search_result
    assert result.eligible_offers == (offer,)
    assert result.excluded_candidates == ()


def test_multiple_eligible_offers(
    make_offer,
    make_search_result,
    requirement,
):

    offers = (
        make_offer(
            product_id="1001",
            package_size="1/2 gal",
        ),
        make_offer(
            product_id="1002",
            package_size="1 L",
        ),
        make_offer(
            product_id="1003",
            package_size="96 fl oz",
        ),
    )

    result = filter_product_candidates(
        search_result=make_search_result(*offers),
        requirement=requirement,
    )

    assert result.eligible_offers == offers
    assert result.excluded_candidates == ()


def test_mixed_eligible_and_excluded_offers(
    make_offer,
    make_search_result,
    requirement,
):

    valid_offer = make_offer(
        product_id="1001",
    )

    missing_price = make_offer(
        product_id="1002",
        regular_price=None,
        promotional_price=None,
    )

    incompatible_size = make_offer(
        product_id="1003",
        package_size="500 g",
    )

    out_of_stock = make_offer(
        product_id="1004",
        in_stock=False,
    )

    another_valid_offer = make_offer(
        product_id="1005",
        name="Lactose-Free Whole Milk",
    )

    search_result = make_search_result(
        valid_offer,
        missing_price,
        incompatible_size,
        out_of_stock,
        another_valid_offer,
    )

    result = filter_product_candidates(
        search_result=search_result,
        requirement=requirement,
    )

    assert result.eligible_offers == (
        valid_offer,
        another_valid_offer,
    )

    assert len(result.excluded_candidates) == 3

    assert result.excluded_candidates[0].offer == (
        missing_price
    )

    assert result.excluded_candidates[0].reason == (
        "Price or package size unavailable"
    )

    assert result.excluded_candidates[1].offer == (
        incompatible_size
    )

    assert "incompatible units" in (
        result.excluded_candidates[1].reason
    )

    assert result.excluded_candidates[2].offer == (
        out_of_stock
    )

    assert result.excluded_candidates[2].reason == (
        "Product is out of stock"
    )


def test_all_offers_excluded(
    make_offer,
    make_search_result,
    requirement,
):

    offers = (
        make_offer(
            product_id="1001",
            in_stock=False,
        ),
        make_offer(
            product_id="1002",
            regular_price=None,
            promotional_price=None,
        ),
    )

    result = filter_product_candidates(
        search_result=make_search_result(*offers),
        requirement=requirement,
    )

    assert result.eligible_offers == ()
    assert len(result.excluded_candidates) == 2


def test_empty_search_result(
    make_search_result,
    requirement,
):

    result = filter_product_candidates(
        search_result=make_search_result(),
        requirement=requirement,
    )

    assert result.eligible_offers == ()
    assert result.excluded_candidates == ()


def test_preserves_search_failure(
    make_search_result,
    requirement,
):

    search_result = make_search_result(
        failure_reason="HTTP 503",
    )

    result = filter_product_candidates(
        search_result=search_result,
        requirement=requirement,
    )

    assert result.search_result.failure_reason == (
        "HTTP 503"
    )

    assert result.eligible_offers == ()
    assert result.excluded_candidates == ()


# ============================================================
# REQUIREMENT VALIDATION
# ============================================================


def test_requirement_ingredient_id_mismatch(
    make_search_result,
    requirement,
):

    invalid_requirement = replace(
        requirement,
        ingredient_id=99,
    )

    with pytest.raises(
        ValueError,
        match=(
            "Search result and requirement "
            "ingredient IDs must match"
        ),
    ):

        filter_product_candidates(
            search_result=make_search_result(),
            requirement=invalid_requirement,
        )


@pytest.mark.parametrize(
    "quantity",
    [
        Decimal("0"),
        Decimal("-1"),
        Decimal("-0.01"),
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ],
)
def test_invalid_requirement_quantity(
    make_search_result,
    requirement,
    quantity,
):

    invalid_requirement = replace(
        requirement,
        quantity=quantity,
    )

    with pytest.raises(
        ValueError,
        match="Required quantity must be finite and positive",
    ):

        filter_product_candidates(
            search_result=make_search_result(),
            requirement=invalid_requirement,
        )


@pytest.mark.parametrize(
    "unit",
    ["", "   ", "xyz", "buckets"],
)
def test_invalid_requirement_unit(
    make_search_result,
    requirement,
    unit,
):

    invalid_requirement = replace(
        requirement,
        unit=unit,
    )

    with pytest.raises(ValueError):

        filter_product_candidates(
            search_result=make_search_result(),
            requirement=invalid_requirement,
        )


@pytest.mark.parametrize(
    "currency",
    ["", "   ", "\t"],
)
def test_blank_currency(
    make_search_result,
    requirement,
    currency,
):

    with pytest.raises(
        ValueError,
        match="Currency cannot be blank",
    ):

        filter_product_candidates(
            search_result=make_search_result(),
            requirement=requirement,
            currency=currency,
        )


def test_requirement_unit_normalization(
    make_offer,
    make_search_result,
    requirement,
):

    offer = make_offer()

    requirement_with_alias = replace(
        requirement,
        unit="ml",
    )

    result = filter_product_candidates(
        search_result=make_search_result(offer),
        requirement=requirement_with_alias,
    )

    assert result.eligible_offers == (offer,)


# ============================================================
# RETAILER AND STORE VALIDATION
# ============================================================


@pytest.mark.parametrize(
    "offer_kwargs",
    [
        {"product_retailer": "walmart"},
        {"location_retailer": "walmart"},
        {
            "product_retailer": "target",
            "location_retailer": "target",
        },
    ],
)
def test_retailer_mismatch(
    make_offer,
    make_search_result,
    requirement,
    offer_kwargs,
):

    offer = make_offer(**offer_kwargs)

    result = filter_product_candidates(
        search_result=make_search_result(offer),
        requirement=requirement,
    )

    assert result.eligible_offers == ()

    assert len(result.excluded_candidates) == 1

    assert result.excluded_candidates[0].reason == (
        "Retailer mismatch"
    )


def test_store_location_mismatch(
    make_offer,
    make_search_result,
    requirement,
):

    offer = make_offer(
        location_id="999",
    )

    result = filter_product_candidates(
        search_result=make_search_result(offer),
        requirement=requirement,
    )

    assert result.eligible_offers == ()

    assert result.excluded_candidates[0].reason == (
        "Store location mismatch"
    )


@pytest.mark.parametrize(
    "retailer",
    [
        "kroger",
        "KROGER",
        "Kroger",
        "  KROGER  ",
    ],
)
def test_retailer_normalization(
    make_offer,
    make_search_result,
    requirement,
    retailer,
):

    offer = make_offer(
        product_retailer=retailer,
        location_retailer=retailer,
    )

    result = filter_product_candidates(
        search_result=make_search_result(offer),
        requirement=requirement,
    )

    assert result.eligible_offers == (offer,)


# ============================================================
# CURRENCY FILTERING
# ============================================================


@pytest.mark.parametrize(
    "currency",
    ["EUR", "CAD", "GBP"],
)
def test_currency_mismatch(
    make_offer,
    make_search_result,
    requirement,
    currency,
):

    offer = make_offer(
        currency=currency,
    )

    result = filter_product_candidates(
        search_result=make_search_result(offer),
        requirement=requirement,
        currency="USD",
    )

    assert result.eligible_offers == ()

    assert result.excluded_candidates[0].reason == (
        "Currency mismatch"
    )


@pytest.mark.parametrize(
    "currency",
    ["USD", "usd", "  usd  "],
)
def test_requested_currency_normalization(
    make_offer,
    make_search_result,
    requirement,
    currency,
):

    offer = make_offer()

    result = filter_product_candidates(
        search_result=make_search_result(offer),
        requirement=requirement,
        currency=currency,
    )

    assert result.eligible_offers == (offer,)


def test_offer_currency_normalization(
    make_offer,
    make_search_result,
    requirement,
):

    offer = make_offer(
        currency="  usd  ",
    )

    result = filter_product_candidates(
        search_result=make_search_result(offer),
        requirement=requirement,
        currency="USD",
    )

    assert result.eligible_offers == (offer,)


def test_matching_non_usd_currency(
    make_offer,
    make_search_result,
    requirement,
):

    offer = make_offer(
        currency="EUR",
    )

    result = filter_product_candidates(
        search_result=make_search_result(offer),
        requirement=requirement,
        currency="EUR",
    )

    assert result.eligible_offers == (offer,)


# ============================================================
# STOCK AVAILABILITY
# ============================================================


@pytest.mark.parametrize(
    "in_stock,allow_unknown_stock,expected_eligible",
    [
        (True, True, True),
        (True, False, True),
        (False, True, False),
        (False, False, False),
        (None, True, True),
        (None, False, False),
    ],
)
def test_stock_availability(
    make_offer,
    make_search_result,
    requirement,
    in_stock,
    allow_unknown_stock,
    expected_eligible,
):

    offer = make_offer(
        in_stock=in_stock,
    )

    result = filter_product_candidates(
        search_result=make_search_result(offer),
        requirement=requirement,
        allow_unknown_stock=allow_unknown_stock,
    )

    if expected_eligible:

        assert result.eligible_offers == (offer,)
        assert result.excluded_candidates == ()

    else:

        assert result.eligible_offers == ()
        assert len(result.excluded_candidates) == 1

        reason = result.excluded_candidates[0].reason

        if in_stock is False:

            assert reason == "Product is out of stock"

        else:

            assert reason == "Stock status is unknown"


# ============================================================
# PRICE VALIDATION
# ============================================================


@pytest.mark.parametrize(
    "regular_price,promotional_price,allow_promotional,"
    "expected_eligible",
    [
        (Decimal("3.69"), None, True, True),
        (Decimal("3.69"), None, False, True),
        (None, Decimal("3.29"), True, True),
        (None, Decimal("3.29"), False, False),
        (
            Decimal("3.69"),
            Decimal("3.29"),
            True,
            True,
        ),
        (
            Decimal("3.69"),
            Decimal("3.29"),
            False,
            True,
        ),
        (None, None, True, False),
        (None, None, False, False),
        (Decimal("0"), None, True, True),
    ],
)
def test_price_eligibility(
    make_offer,
    make_search_result,
    requirement,
    regular_price,
    promotional_price,
    allow_promotional,
    expected_eligible,
):

    offer = make_offer(
        regular_price=regular_price,
        promotional_price=promotional_price,
    )

    result = filter_product_candidates(
        search_result=make_search_result(offer),
        requirement=requirement,
        allow_promotional=allow_promotional,
    )

    if expected_eligible:

        assert result.eligible_offers == (offer,)
        assert result.excluded_candidates == ()

    else:

        assert result.eligible_offers == ()

        assert result.excluded_candidates[0].reason == (
            "Price or package size unavailable"
        )


@pytest.mark.parametrize(
    "invalid_price",
    [
        Decimal("-1"),
        Decimal("NaN"),
        Decimal("sNaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ],
)
def test_invalid_price(
    make_offer,
    make_search_result,
    requirement,
    invalid_price,
):

    offer = make_offer(
        regular_price=invalid_price,
        promotional_price=None,
    )

    result = filter_product_candidates(
        search_result=make_search_result(offer),
        requirement=requirement,
    )

    assert result.eligible_offers == ()

    assert len(result.excluded_candidates) == 1

    assert result.excluded_candidates[0].reason


# ============================================================
# PACKAGE SIZE AND UNIT COMPATIBILITY
# ============================================================


@pytest.mark.parametrize(
    "package_size",
    [
        "1/2 gal",
        "1 L",
        "500 ml",
        "96 fl oz",
        "6 x 12 fl oz",
        "1 1/2 qt",
    ],
)
def test_compatible_volume_packages(
    make_offer,
    make_search_result,
    requirement,
    package_size,
):

    offer = make_offer(
        package_size=package_size,
    )

    result = filter_product_candidates(
        search_result=make_search_result(offer),
        requirement=requirement,
    )

    assert result.eligible_offers == (offer,)
    assert result.excluded_candidates == ()


@pytest.mark.parametrize(
    "package_size",
    [
        "500 g",
        "1 kg",
        "16 oz",
        "2 lb",
        "12 ct",
    ],
)
def test_incompatible_package_units(
    make_offer,
    make_search_result,
    requirement,
    package_size,
):

    offer = make_offer(
        package_size=package_size,
    )

    result = filter_product_candidates(
        search_result=make_search_result(offer),
        requirement=requirement,
    )

    assert result.eligible_offers == ()

    assert len(result.excluded_candidates) == 1

    assert "incompatible units" in (
        result.excluded_candidates[0].reason
    )


@pytest.mark.parametrize(
    "package_size",
    [
        "",
        "family pack",
        "0 ml",
        "-1 L",
        "1/0 gal",
        "500 xyz",
    ],
)
def test_invalid_package_size(
    make_offer,
    make_search_result,
    requirement,
    package_size,
):

    offer = make_offer(
        package_size=package_size,
    )

    result = filter_product_candidates(
        search_result=make_search_result(offer),
        requirement=requirement,
    )

    assert result.eligible_offers == ()

    assert len(result.excluded_candidates) == 1

    assert result.excluded_candidates[0].reason


def test_missing_package_size(
    make_offer,
    make_search_result,
    requirement,
):

    offer = make_offer(
        package_size=None,
    )

    result = filter_product_candidates(
        search_result=make_search_result(offer),
        requirement=requirement,
    )

    assert result.eligible_offers == ()

    assert result.excluded_candidates[0].reason == (
        "Price or package size unavailable"
    )


@pytest.mark.parametrize(
    "quantity,unit,package_size",
    [
        ("750", "gram", "1 kg"),
        ("8", "piece", "12 ct"),
        ("6", "piece", "1 dozen"),
        ("1500", "milliliter", "1/2 gal"),
    ],
)
def test_different_requirement_dimensions(
    make_offer,
    make_search_result,
    requirement,
    quantity,
    unit,
    package_size,
):

    updated_requirement = replace(
        requirement,
        quantity=Decimal(quantity),
        unit=unit,
    )

    offer = make_offer(
        package_size=package_size,
    )

    result = filter_product_candidates(
        search_result=make_search_result(offer),
        requirement=updated_requirement,
    )

    assert result.eligible_offers == (offer,)


# ============================================================
# RESULT INTEGRITY
# ============================================================


def test_preserves_original_offer_order(
    make_offer,
    make_search_result,
    requirement,
):

    first = make_offer(product_id="300")
    second = make_offer(product_id="100")
    third = make_offer(product_id="200")

    result = filter_product_candidates(
        search_result=make_search_result(
            first,
            second,
            third,
        ),
        requirement=requirement,
    )

    assert result.eligible_offers == (
        first,
        second,
        third,
    )


def test_preserves_excluded_offer_order(
    make_offer,
    make_search_result,
    requirement,
):

    first = make_offer(
        product_id="300",
        in_stock=False,
    )

    second = make_offer(
        product_id="100",
        regular_price=None,
    )

    result = filter_product_candidates(
        search_result=make_search_result(
            first,
            second,
        ),
        requirement=requirement,
    )

    assert tuple(
        candidate.offer
        for candidate in result.excluded_candidates
    ) == (first, second)


def test_all_offers_are_accounted_for(
    make_offer,
    make_search_result,
    requirement,
):

    offers = (
        make_offer(product_id="1001"),
        make_offer(
            product_id="1002",
            in_stock=False,
        ),
        make_offer(
            product_id="1003",
            package_size="500 g",
        ),
    )

    result = filter_product_candidates(
        search_result=make_search_result(*offers),
        requirement=requirement,
    )

    assert (
        len(result.eligible_offers)
        + len(result.excluded_candidates)
        == len(offers)
    )


def test_does_not_modify_original_search_result(
    make_offer,
    make_search_result,
    requirement,
):

    offers = (
        make_offer(product_id="1001"),
        make_offer(
            product_id="1002",
            in_stock=False,
        ),
    )

    search_result = make_search_result(*offers)

    filter_product_candidates(
        search_result=search_result,
        requirement=requirement,
    )

    assert search_result.offers == offers

    assert len(search_result.offers) == 2


def test_result_collections_are_tuples(
    make_offer,
    make_search_result,
    requirement,
):

    result = filter_product_candidates(
        search_result=make_search_result(
            make_offer(),
        ),
        requirement=requirement,
    )

    assert isinstance(result.eligible_offers, tuple)

    assert isinstance(
        result.excluded_candidates,
        tuple,
    )


def test_first_failure_reason_is_preserved(
    make_offer,
    make_search_result,
    requirement,
):

    offer = make_offer(
        product_retailer="walmart",
        currency="EUR",
        in_stock=False,
        regular_price=None,
    )

    result = filter_product_candidates(
        search_result=make_search_result(offer),
        requirement=requirement,
    )

    assert len(result.excluded_candidates) == 1

    assert result.excluded_candidates[0].reason == (
        "Retailer mismatch"
    )


# ============================================================
# SEMANTIC MATCHING BOUNDARY
# ============================================================


def test_deterministic_filter_does_not_match_semantics(
    make_offer,
    make_search_result,
    requirement,
):

    two_percent_milk = make_offer(
        product_id="1001",
        name="Lactose-Free 2% Milk",
    )

    whole_milk = make_offer(
        product_id="1002",
        name="Lactose-Free Whole Milk",
    )

    result = filter_product_candidates(
        search_result=make_search_result(
            two_percent_milk,
            whole_milk,
        ),
        requirement=requirement,
    )

    assert result.eligible_offers == (
        two_percent_milk,
        whole_milk,
    )

    assert result.excluded_candidates == ()
