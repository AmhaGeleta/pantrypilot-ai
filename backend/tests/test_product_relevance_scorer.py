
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
    filter_product_candidates,
)

from backend.domain.product_relevance_scorer import (
    ScoredProductCandidate,
    tokenize_product_text,
    calculate_lexical_relevance,
    score_product_candidates,
    rank_product_candidates,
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
        price=Decimal("3.29"),
        package_size="1/2 gal",
        retailer="kroger",
        location_id="100",
        item_id=None,
        in_stock=True,
    ):

        product = RetailerProduct(
            retailer=retailer,
            product_id=product_id,
            name=name,
            package_size=package_size,
        )

        offer_location = replace(
            location,
            retailer=retailer,
            location_id=location_id,
        )

        return RetailerOffer(
            product=product,
            location=offer_location,
            regular_price=price,
            promotional_price=None,
            currency="USD",
            in_stock=in_stock,
            item_id=item_id,
            observed_at=datetime(
                2026, 12, 26,
                tzinfo=timezone.utc,
            ),
        )

    return _make_offer


@pytest.fixture
def make_filter_result(
    query,
    requirement,
    location,
):

    def _make_filter_result(
        *offers,
        failure_reason=None,
    ):

        search_result = IngredientProductSearchResult(
            query=query,
            location=location,
            offers=tuple(offers),
            failure_reason=failure_reason,
        )

        return filter_product_candidates(
            search_result=search_result,
            requirement=requirement,
        )

    return _make_filter_result


@pytest.fixture
def make_candidate(
    requirement,
    make_offer,
):

    def _make_candidate(
        *,
        score=1.0,
        **offer_kwargs,
    ):

        return ScoredProductCandidate(
            requirement=requirement,
            offer=make_offer(**offer_kwargs),
            lexical_score=score,
        )

    return _make_candidate


# ============================================================
# TOKENIZATION
# ============================================================


@pytest.mark.parametrize(
    "text,expected",
    [
        (
            "Milk",
            {"milk"},
        ),
        (
            "MILK",
            {"milk"},
        ),
        (
            "  Milk  ",
            {"milk"},
        ),
        (
            "Lactose-free 2% Milk",
            {"lactose", "free", "2%", "milk"},
        ),
        (
            "Lactose Free 2.5% Milk",
            {"lactose", "free", "2.5%", "milk"},
        ),
        (
            "Milk 2 %",
            {"milk", "2%"},
        ),
        (
            "Milk 2.5 %",
            {"milk", "2.5%"},
        ),
        (
            "Milk\t2\t%",
            {"milk", "2%"},
        ),
        (
            "Extra-Virgin Olive Oil",
            {"extra", "virgin", "olive", "oil"},
        ),
        (
            "milk_500ml",
            {"milk", "500ml"},
        ),
        (
            "Kroger® Milk",
            {"kroger", "milk"},
        ),
        (
            "Milk, Eggs & Rice!",
            {"milk", "eggs", "rice"},
        ),
        (
            "Milk Milk MILK",
            {"milk"},
        ),
        (
            "Straße",
            {"strasse"},
        ),
        (
            "Café",
            {"café"},
        ),
        (
            "123",
            {"123"},
        ),
        (
            "2%",
            {"2%"},
        ),
        (
            "",
            set(),
        ),
        (
            "   ",
            set(),
        ),
        (
            "!@#$",
            set(),
        ),
        (
            "_-",
            set(),
        ),
    ],
)
def test_tokenize_product_text(
    text,
    expected,
):

    result = tokenize_product_text(text)

    assert result == frozenset(expected)

    assert isinstance(result, frozenset)


def test_tokenizer_preserves_percentage_distinctions():

    first = tokenize_product_text("2% Milk")
    second = tokenize_product_text("1% Milk")

    assert first != second

    assert first & second == frozenset(
        {"milk"}
    )


def test_tokenizer_removes_duplicates():

    result = tokenize_product_text(
        "Milk Milk milk MILK"
    )

    assert len(result) == 1


def test_tokenizer_returns_immutable_collection():

    result = tokenize_product_text(
        "Lactose-free 2% Milk"
    )

    assert isinstance(result, frozenset)

    with pytest.raises(AttributeError):

        result.add("whole")


# ============================================================
# LEXICAL RELEVANCE SCORING
# ============================================================


@pytest.mark.parametrize(
    "ingredient,product,expected_score",
    [
        (
            "Milk",
            "Milk",
            1.0,
        ),
        (
            "milk",
            "MILK",
            1.0,
        ),
        (
            "Milk",
            "Kroger Organic Whole Milk",
            1.0,
        ),
        (
            "Lactose-free 2% Milk",
            "Kroger Lactose Free 2% Reduced Fat Milk",
            1.0,
        ),
        (
            "Lactose-free 2% Milk",
            "Lactose Free Whole Milk",
            0.75,
        ),
        (
            "Lactose-free 2% Milk",
            "Chocolate Milk",
            0.25,
        ),
        (
            "Lactose-free 2% Milk",
            "Organic Rice",
            0.0,
        ),
        (
            "2% Milk",
            "1% Milk",
            0.5,
        ),
        (
            "2% Milk",
            "Milk 2 %",
            1.0,
        ),
        (
            "Extra Virgin Olive Oil",
            "Olive Oil",
            0.5,
        ),
        (
            "Milk Milk",
            "Milk",
            1.0,
        ),
        (
            "Whole Milk",
            "Milk Whole",
            1.0,
        ),
        (
            "Milk",
            "",
            0.0,
        ),
        (
            "Milk",
            "   ",
            0.0,
        ),
        (
            "Milk",
            "!@#$",
            0.0,
        ),
    ],
)
def test_calculate_lexical_relevance(
    ingredient,
    product,
    expected_score,
):

    score = calculate_lexical_relevance(
        ingredient_name=ingredient,
        product_name=product,
    )

    assert score == pytest.approx(
        expected_score
    )

    assert isinstance(score, float)

    assert 0 <= score <= 1


@pytest.mark.parametrize(
    "ingredient_name",
    [
        "",
        "   ",
        "\t",
        "\n",
        "!@#$",
        "_-",
    ],
)
def test_invalid_ingredient_tokens(
    ingredient_name,
):

    with pytest.raises(
        ValueError,
        match=(
            "Ingredient name must contain "
            "searchable tokens"
        ),
    ):

        calculate_lexical_relevance(
            ingredient_name=ingredient_name,
            product_name="Milk",
        )


def test_lexical_score_is_asymmetric():

    first = calculate_lexical_relevance(
        ingredient_name="Milk",
        product_name="Whole Milk",
    )

    second = calculate_lexical_relevance(
        ingredient_name="Whole Milk",
        product_name="Milk",
    )

    assert first == 1.0

    assert second == 0.5


def test_extra_product_words_do_not_reduce_score():

    score = calculate_lexical_relevance(
        ingredient_name="Whole Milk",
        product_name=(
            "Kroger Organic Fresh Whole Milk Half Gallon"
        ),
    )

    assert score == 1.0


def test_lexical_score_decimal_precision():

    score = calculate_lexical_relevance(
        ingredient_name="Organic Whole Milk",
        product_name="Whole Milk",
    )

    assert score == pytest.approx(2 / 3)


def test_lexical_score_is_not_semantic_approval():

    score = calculate_lexical_relevance(
        ingredient_name="Lactose-free 2% Milk",
        product_name="Not Lactose-free 2% Milk",
    )

    # Documents a limitation of lexical scoring:
    # the algorithm does not understand negation.

    assert score == 1.0


# ============================================================
# SCORED PRODUCT CANDIDATE MODEL
# ============================================================


def test_create_scored_candidate(
    requirement,
    make_offer,
):

    offer = make_offer()

    candidate = ScoredProductCandidate(
        requirement=requirement,
        offer=offer,
        lexical_score=0.75,
    )

    assert candidate.requirement == requirement
    assert candidate.offer == offer
    assert candidate.lexical_score == 0.75


@pytest.mark.parametrize(
    "score",
    [
        0.0,
        0.25,
        0.5,
        0.75,
        1.0,
    ],
)
def test_valid_candidate_score(
    make_candidate,
    score,
):

    candidate = make_candidate(
        score=score,
    )

    assert candidate.lexical_score == score


@pytest.mark.parametrize(
    "score",
    [
        -0.01,
        -1.0,
        1.01,
        2.0,
        float("nan"),
        float("inf"),
        float("-inf"),
    ],
)
def test_invalid_candidate_score(
    make_candidate,
    score,
):

    with pytest.raises(
        ValueError,
        match=(
            "Lexical score must be finite "
            "and between 0 and 1"
        ),
    ):

        make_candidate(
            score=score,
        )


def test_scored_candidate_is_immutable(
    make_candidate,
):

    candidate = make_candidate(
        score=0.75,
    )

    with pytest.raises(FrozenInstanceError):

        candidate.lexical_score = 1.0


# ============================================================
# SCORE PRODUCT CANDIDATES
# ============================================================


def test_score_single_eligible_offer(
    make_offer,
    make_filter_result,
    requirement,
):

    offer = make_offer(
        name="Lactose-Free 2% Milk",
    )

    filter_result = make_filter_result(offer)

    candidates = score_product_candidates(
        filter_result=filter_result,
    )

    assert len(candidates) == 1

    candidate = candidates[0]

    assert isinstance(
        candidate,
        ScoredProductCandidate,
    )

    assert candidate.requirement == requirement
    assert candidate.offer == offer
    assert candidate.lexical_score == 1.0


def test_score_multiple_candidates(
    make_offer,
    make_filter_result,
):

    first = make_offer(
        product_id="1001",
        name="Chocolate Milk",
    )

    second = make_offer(
        product_id="1002",
        name="Lactose-Free Whole Milk",
    )

    third = make_offer(
        product_id="1003",
        name="Lactose-Free 2% Milk",
    )

    filter_result = make_filter_result(
        first,
        second,
        third,
    )

    candidates = score_product_candidates(
        filter_result=filter_result,
    )

    assert len(candidates) == 3

    assert tuple(
        candidate.lexical_score
        for candidate in candidates
    ) == (0.25, 0.75, 1.0)


def test_scoring_preserves_original_offer_order(
    make_offer,
    make_filter_result,
):

    offers = (
        make_offer(
            product_id="300",
            name="Chocolate Milk",
        ),
        make_offer(
            product_id="100",
            name="Lactose-Free 2% Milk",
        ),
        make_offer(
            product_id="200",
            name="Lactose-Free Whole Milk",
        ),
    )

    candidates = score_product_candidates(
        filter_result=make_filter_result(*offers),
    )

    assert tuple(
        candidate.offer
        for candidate in candidates
    ) == offers


def test_scoring_preserves_requirement(
    make_offer,
    make_filter_result,
    requirement,
):

    filter_result = make_filter_result(
        make_offer(product_id="1001"),
        make_offer(product_id="1002"),
    )

    candidates = score_product_candidates(
        filter_result=filter_result,
    )

    for candidate in candidates:

        assert candidate.requirement == requirement

        assert candidate.requirement is (
            filter_result.requirement
        )


def test_excluded_offers_are_not_scored(
    make_offer,
    make_filter_result,
):

    valid_offer = make_offer(
        product_id="1001",
    )

    missing_price = make_offer(
        product_id="1002",
        price=None,
    )

    out_of_stock = make_offer(
        product_id="1003",
        in_stock=False,
    )

    filter_result = make_filter_result(
        valid_offer,
        missing_price,
        out_of_stock,
    )

    candidates = score_product_candidates(
        filter_result=filter_result,
    )

    assert len(filter_result.excluded_candidates) == 2

    assert len(candidates) == 1

    assert candidates[0].offer == valid_offer


def test_score_empty_filter_result(
    make_filter_result,
):

    filter_result = make_filter_result()

    candidates = score_product_candidates(
        filter_result=filter_result,
    )

    assert candidates == ()


def test_score_all_excluded_offers(
    make_offer,
    make_filter_result,
):

    filter_result = make_filter_result(
        make_offer(
            product_id="1001",
            price=None,
        ),
        make_offer(
            product_id="1002",
            in_stock=False,
        ),
    )

    assert filter_result.eligible_offers == ()

    candidates = score_product_candidates(
        filter_result=filter_result,
    )

    assert candidates == ()


def test_score_failed_search(
    make_filter_result,
):

    filter_result = make_filter_result(
        failure_reason="HTTP 503",
    )

    candidates = score_product_candidates(
        filter_result=filter_result,
    )

    assert candidates == ()

    assert (
        filter_result.search_result.failure_reason
        == "HTTP 503"
    )


def test_score_requirement_mismatch(
    requirement,
    make_offer,
    make_filter_result,
):

    filter_result = make_filter_result(
        make_offer(),
    )

    invalid_result = replace(
        filter_result,
        requirement=replace(
            requirement,
            ingredient_id=99,
        ),
    )

    with pytest.raises(
        ValueError,
        match=(
            "Search result and requirement "
            "ingredient IDs must match"
        ),
    ):

        score_product_candidates(
            filter_result=invalid_result,
        )


def test_zero_score_candidate_is_preserved(
    make_offer,
    make_filter_result,
):

    offer = make_offer(
        name="Orange Juice",
        package_size="1 L",
    )

    candidates = score_product_candidates(
        filter_result=make_filter_result(offer),
    )

    assert len(candidates) == 1

    assert candidates[0].lexical_score == 0.0


def test_score_result_is_tuple(
    make_offer,
    make_filter_result,
):

    candidates = score_product_candidates(
        filter_result=make_filter_result(
            make_offer(),
        ),
    )

    assert isinstance(candidates, tuple)


# ============================================================
# RANK PRODUCT CANDIDATES
# ============================================================


def test_rank_descending_lexical_scores(
    make_candidate,
):

    first = make_candidate(
        product_id="1001",
        score=0.25,
    )

    second = make_candidate(
        product_id="1002",
        score=0.75,
    )

    third = make_candidate(
        product_id="1003",
        score=1.0,
    )

    result = rank_product_candidates(
        candidates=(first, second, third),
    )

    assert result == (
        third,
        second,
        first,
    )


def test_rank_empty_candidates():

    assert rank_product_candidates(
        candidates=(),
    ) == ()


def test_rank_single_candidate(
    make_candidate,
):

    candidate = make_candidate(
        score=0.5,
    )

    result = rank_product_candidates(
        candidates=(candidate,),
    )

    assert result == (candidate,)


def test_rank_different_requirements_rejected(
    make_candidate,
    requirement,
):

    first = make_candidate(
        product_id="1001",
    )

    second = replace(
        first,
        requirement=replace(
            requirement,
            ingredient_id=99,
        ),
    )

    with pytest.raises(
        ValueError,
        match=(
            "Candidates must belong "
            "to the same requirement"
        ),
    ):

        rank_product_candidates(
            candidates=(first, second),
        )


def test_rank_different_quantities_rejected(
    make_candidate,
    requirement,
):

    first = make_candidate()

    second = replace(
        first,
        requirement=replace(
            requirement,
            quantity=Decimal("2500"),
        ),
    )

    with pytest.raises(
        ValueError,
        match=(
            "Candidates must belong "
            "to the same requirement"
        ),
    ):

        rank_product_candidates(
            candidates=(first, second),
        )


def test_rank_equal_requirements_allowed(
    make_candidate,
    requirement,
):

    first = make_candidate(
        score=0.5,
    )

    second = replace(
        first,
        requirement=replace(requirement),
        lexical_score=1.0,
    )

    result = rank_product_candidates(
        candidates=(first, second),
    )

    assert result == (
        second,
        first,
    )


# ============================================================
# RANKING TIE-BREAKERS
# ============================================================


@pytest.mark.parametrize(
    "first_kwargs,second_kwargs",
    [
        (
            {"retailer": "kroger"},
            {"retailer": "walmart"},
        ),
        (
            {"product_id": "100"},
            {"product_id": "200"},
        ),
        (
            {"location_id": "100"},
            {"location_id": "200"},
        ),
        (
            {"item_id": "100"},
            {"item_id": "200"},
        ),
        (
            {"item_id": None},
            {"item_id": "100"},
        ),
        (
            {"product_id": "000100"},
            {"product_id": "000200"},
        ),
    ],
)
def test_ranking_tie_breakers(
    make_candidate,
    first_kwargs,
    second_kwargs,
):

    first = make_candidate(
        score=0.75,
        **first_kwargs,
    )

    second = make_candidate(
        score=0.75,
        **second_kwargs,
    )

    result = rank_product_candidates(
        candidates=(second, first),
    )

    assert result == (
        first,
        second,
    )


def test_ranking_normalizes_retailer(
    make_candidate,
):

    first = make_candidate(
        retailer="  KROGER  ",
        product_id="100",
        score=0.75,
    )

    second = make_candidate(
        retailer="kroger",
        product_id="200",
        score=0.75,
    )

    result = rank_product_candidates(
        candidates=(second, first),
    )

    assert result == (
        first,
        second,
    )


def test_relevance_takes_priority_over_product_id(
    make_candidate,
):

    low_score = make_candidate(
        product_id="100",
        score=0.25,
    )

    high_score = make_candidate(
        product_id="999",
        score=1.0,
    )

    result = rank_product_candidates(
        candidates=(low_score, high_score),
    )

    assert result[0] == high_score


def test_relevance_takes_priority_over_price(
    make_candidate,
):

    cheap_offer = make_candidate(
        product_id="100",
        score=0.25,
        price=Decimal("1.00"),
    )

    expensive_offer = make_candidate(
        product_id="200",
        score=1.0,
        price=Decimal("5.00"),
    )

    result = rank_product_candidates(
        candidates=(cheap_offer, expensive_offer),
    )

    assert result[0] == expensive_offer


def test_rank_does_not_use_price_as_tie_breaker(
    make_candidate,
):

    first = make_candidate(
        product_id="100",
        score=1.0,
        price=Decimal("10.00"),
    )

    second = make_candidate(
        product_id="200",
        score=1.0,
        price=Decimal("2.00"),
    )

    result = rank_product_candidates(
        candidates=(second, first),
    )

    assert result == (
        first,
        second,
    )


def test_rank_is_deterministic(
    make_candidate,
):

    candidates = (
        make_candidate(
            product_id="300",
            score=0.75,
        ),
        make_candidate(
            product_id="100",
            score=0.75,
        ),
        make_candidate(
            product_id="200",
            score=0.75,
        ),
    )

    first_result = rank_product_candidates(
        candidates=candidates,
    )

    second_result = rank_product_candidates(
        candidates=tuple(reversed(candidates)),
    )

    assert first_result == second_result


def test_rank_preserves_original_candidates(
    make_candidate,
):

    first = make_candidate(
        product_id="100",
        score=0.25,
    )

    second = make_candidate(
        product_id="200",
        score=1.0,
    )

    candidates = (first, second)

    result = rank_product_candidates(
        candidates=candidates,
    )

    assert candidates == (
        first,
        second,
    )

    assert result == (
        second,
        first,
    )


def test_rank_preserves_all_candidates(
    make_candidate,
):

    candidates = (
        make_candidate(
            product_id="100",
            score=0.0,
        ),
        make_candidate(
            product_id="200",
            score=0.25,
        ),
        make_candidate(
            product_id="300",
            score=1.0,
        ),
    )

    ranked = rank_product_candidates(
        candidates=candidates,
    )

    assert len(ranked) == len(candidates)

    for candidate in candidates:

        assert candidate in ranked


def test_rank_returns_tuple(
    make_candidate,
):

    result = rank_product_candidates(
        candidates=(make_candidate(),),
    )

    assert isinstance(result, tuple)


# ============================================================
# INTEGRATED FILTERING, SCORING AND RANKING
# ============================================================


def test_complete_relevance_workflow(
    make_offer,
    make_filter_result,
    requirement,
):

    chocolate_milk = make_offer(
        product_id="1001",
        name="Chocolate Milk",
        price=Decimal("2.99"),
    )

    whole_milk = make_offer(
        product_id="1002",
        name="Lactose-Free Whole Milk",
        price=Decimal("3.19"),
    )

    two_percent_milk = make_offer(
        product_id="1003",
        name=(
            "Kroger Lactose Free 2% Reduced Fat Milk"
        ),
        price=Decimal("3.29"),
    )

    missing_price = make_offer(
        product_id="1004",
        name="Lactaid Lactose Free 2% Milk",
        price=None,
    )

    filter_result = make_filter_result(
        chocolate_milk,
        whole_milk,
        two_percent_milk,
        missing_price,
    )

    assert len(
        filter_result.search_result.offers
    ) == 4

    assert len(
        filter_result.eligible_offers
    ) == 3

    assert len(
        filter_result.excluded_candidates
    ) == 1

    scored = score_product_candidates(
        filter_result=filter_result,
    )

    ranked = rank_product_candidates(
        candidates=scored,
    )

    assert len(ranked) == 3

    assert ranked[0].offer == two_percent_milk
    assert ranked[0].lexical_score == 1.0

    assert ranked[1].offer == whole_milk
    assert ranked[1].lexical_score == 0.75

    assert ranked[2].offer == chocolate_milk
    assert ranked[2].lexical_score == 0.25

    for candidate in ranked:

        assert candidate.requirement == requirement

    assert (
        filter_result.excluded_candidates[0].offer
        == missing_price
    )
