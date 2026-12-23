import pytest

from backend.domain.ingredient_product_matcher import (
    IngredientProductMapping,
    InMemoryIngredientProductMatcher,
)


@pytest.fixture
def matcher():
    return InMemoryIngredientProductMatcher(
        mappings=[
            IngredientProductMapping(
                1, "kroger", "0001111082556"
            ),
            IngredientProductMapping(
                1, "kroger", "0004138309072"
            ),
            IngredientProductMapping(
                1, "walmart", "walmart-product-1"
            ),
            IngredientProductMapping(
                2, "kroger", "0001111085333"
            ),
        ]
    )


def test_find_single_product(matcher):
    assert matcher.find_product_ids(2, "kroger") == (
        "0001111085333",
    )


def test_find_multiple_products(matcher):
    assert matcher.find_product_ids(1, "kroger") == (
        "0001111082556",
        "0004138309072",
    )


def test_find_products_by_retailer(matcher):
    assert matcher.find_product_ids(1, "walmart") == (
        "walmart-product-1",
    )


def test_unknown_ingredient(matcher):
    assert matcher.find_product_ids(999, "kroger") == ()


def test_unknown_retailer(matcher):
    assert matcher.find_product_ids(1, "target") == ()


@pytest.mark.parametrize(
    "retailer",
    [
        "kroger",
        "KROGER",
        "Kroger",
        "  kroger  ",
    ],
)
def test_retailer_normalization(matcher, retailer):
    assert matcher.find_product_ids(1, retailer) == (
        "0001111082556",
        "0004138309072",
    )


def test_empty_mappings():
    matcher = InMemoryIngredientProductMatcher(
        mappings=[]
    )

    assert matcher.find_product_ids(1, "kroger") == ()


def test_duplicate_mappings():
    matcher = InMemoryIngredientProductMatcher(
        mappings=[
            IngredientProductMapping(1, "kroger", "100"),
            IngredientProductMapping(1, "kroger", "100"),
            IngredientProductMapping(1, "KROGER", "100"),
            IngredientProductMapping(1, "kroger", "200"),
        ]
    )

    assert matcher.find_product_ids(1, "kroger") == (
        "100",
        "200",
    )


def test_mapping_normalization():
    matcher = InMemoryIngredientProductMatcher(
        mappings=[
            IngredientProductMapping(
                1, "  KROGER  ", "  100  "
            ),
        ]
    )

    assert matcher.find_product_ids(1, "kroger") == (
        "100",
    )


def test_preserves_product_order():
    matcher = InMemoryIngredientProductMatcher(
        mappings=[
            IngredientProductMapping(1, "kroger", "300"),
            IngredientProductMapping(1, "kroger", "100"),
            IngredientProductMapping(1, "kroger", "200"),
        ]
    )

    assert matcher.find_product_ids(1, "kroger") == (
        "300",
        "100",
        "200",
    )


def test_products_are_separated_by_ingredient():
    matcher = InMemoryIngredientProductMatcher(
        mappings=[
            IngredientProductMapping(1, "kroger", "100"),
            IngredientProductMapping(2, "kroger", "200"),
        ]
    )

    assert matcher.find_product_ids(1, "kroger") == ("100",)
    assert matcher.find_product_ids(2, "kroger") == ("200",)


@pytest.mark.parametrize(
    "ingredient_id",
    [0, -1],
)
def test_invalid_mapping_ingredient_id(ingredient_id):
    with pytest.raises(
        ValueError,
        match="Ingredient ID must be greater than zero",
    ):
        InMemoryIngredientProductMatcher(
            mappings=[
                IngredientProductMapping(
                    ingredient_id, "kroger", "100"
                ),
            ]
        )


@pytest.mark.parametrize(
    "retailer",
    ["", "   "],
)
def test_invalid_mapping_retailer(retailer):
    with pytest.raises(
        ValueError,
        match="Retailer cannot be blank",
    ):
        InMemoryIngredientProductMatcher(
            mappings=[
                IngredientProductMapping(
                    1, retailer, "100"
                ),
            ]
        )


@pytest.mark.parametrize(
    "product_id",
    ["", "   "],
)
def test_invalid_mapping_product_id(product_id):
    with pytest.raises(
        ValueError,
        match="Product ID cannot be blank",
    ):
        InMemoryIngredientProductMatcher(
            mappings=[
                IngredientProductMapping(
                    1, "kroger", product_id
                ),
            ]
        )


@pytest.mark.parametrize(
    "ingredient_id",
    [0, -1],
)
def test_invalid_lookup_ingredient_id(
    matcher,
    ingredient_id,
):
    with pytest.raises(
        ValueError,
        match="Ingredient ID must be greater than zero",
    ):
        matcher.find_product_ids(
            ingredient_id,
            "kroger",
        )


@pytest.mark.parametrize(
    "retailer",
    ["", "   "],
)
def test_invalid_lookup_retailer(matcher, retailer):
    with pytest.raises(
        ValueError,
        match="Retailer cannot be blank",
    ):
        matcher.find_product_ids(1, retailer)


def test_returns_immutable_tuple(matcher):
    result = matcher.find_product_ids(1, "kroger")

    assert isinstance(result, tuple)


def test_preserves_leading_zeros():
    matcher = InMemoryIngredientProductMatcher(
        mappings=[
            IngredientProductMapping(
                1, "kroger", "0001111082556"
            ),
        ]
    )

    assert matcher.find_product_ids(1, "kroger") == (
        "0001111082556",
    )