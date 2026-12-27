from math import isfinite, sqrt

import pytest

from backend.domain.semantic_similarity import (
    _validate_vector,
    _dot_product,
    _vector_magnitude,
    calculate_cosine_similarity,
)


# ==================================================
# VECTOR VALIDATION
# ==================================================


@pytest.mark.parametrize(
    "vector",
    [
        [1.0, 2.0],
        [0.9, 0.8],
        [-1.0, -2.0],
        [-1.0, 2.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [5.0],
        [-5.0],
        (1.0, 2.0),
        [1e-300, 1e-300],
        [1e300, 1e300],
    ],
)
def test_validate_valid_vector(vector):

    assert _validate_vector(vector) is None


@pytest.mark.parametrize(
    "vector",
    [
        [],
        (),
    ],
)
def test_validate_empty_vector(vector):

    with pytest.raises(
        ValueError,
        match="Vector cannot be empty",
    ):
        _validate_vector(vector)


@pytest.mark.parametrize(
    "vector",
    [
        [0.0],
        [0.0, 0.0],
        [0.0, 0.0, 0.0],
        [-0.0, 0.0],
        (0.0, 0.0),
    ],
)
def test_validate_zero_vector(vector):

    with pytest.raises(
        ValueError,
        match="Vector cannot have zero magnitude",
    ):
        _validate_vector(vector)


@pytest.mark.parametrize(
    "vector",
    [
        [float("nan"), 1.0],
        [1.0, float("nan")],
        [float("inf"), 1.0],
        [1.0, float("inf")],
        [float("-inf"), 1.0],
        [float("inf"), float("-inf")],
    ],
)
def test_validate_non_finite_vector(vector):

    with pytest.raises(
        ValueError,
        match="Vector values must be finite",
    ):
        _validate_vector(vector)


# ==================================================
# DOT PRODUCT
# ==================================================


@pytest.mark.parametrize(
    "vector_a,vector_b,expected",
    [
        ([1, 2], [3, 4], 11),
        ([3, 4], [3, 4], 25),
        ([1, 0], [0, 1], 0),
        ([1, 0], [-1, 0], -1),
        ([-1, -2], [-3, -4], 11),
        ([-1, 2], [3, -4], -11),
        ([0, 0], [3, 4], 0),
        ([1, 2, 3], [4, 5, 6], 32),
        ([0.9, 0.8], [0.85, 0.75], 1.365),
        ((1, 2), (3, 4), 11),
        ([2], [3], 6),
    ],
)
def test_dot_product(
    vector_a,
    vector_b,
    expected,
):

    result = _dot_product(
        vector_a,
        vector_b,
    )

    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "vector_a,vector_b",
    [
        ([1, 2], [1]),
        ([1], [1, 2]),
        ([1, 2, 3], [1, 2]),
    ],
)
def test_dot_product_dimension_mismatch(
    vector_a,
    vector_b,
):

    with pytest.raises(ValueError):
        _dot_product(
            vector_a,
            vector_b,
        )


def test_dot_product_is_symmetric():

    vector_a = [1.0, 2.0, 3.0]
    vector_b = [4.0, 5.0, 6.0]

    assert _dot_product(
        vector_a,
        vector_b,
    ) == pytest.approx(
        _dot_product(vector_b, vector_a)
    )


# ==================================================
# VECTOR MAGNITUDE
# ==================================================


@pytest.mark.parametrize(
    "vector,expected",
    [
        ([3, 4], 5.0),
        ([5, 12], 13.0),
        ([0, 5], 5.0),
        ([5, 0], 5.0),
        ([-3, -4], 5.0),
        ([-3, 4], 5.0),
        ([1, 1], sqrt(2)),
        ([1, 2, 2], 3.0),
        ([1], 1.0),
        ([-5], 5.0),
        ([0, 0], 0.0),
        ((3, 4), 5.0),
        ([0.9, 0.8], sqrt(1.45)),
    ],
)
def test_vector_magnitude(
    vector,
    expected,
):

    result = _vector_magnitude(vector)

    assert result == pytest.approx(expected)


def test_vector_magnitude_returns_float():

    result = _vector_magnitude([3, 4])

    assert isinstance(result, float)


# ==================================================
# COSINE SIMILARITY
# ==================================================


@pytest.mark.parametrize(
    "vector_a,vector_b,expected",
    [
        (
            [1, 0],
            [1, 0],
            1.0,
        ),
        (
            [1, 0],
            [0, 1],
            0.0,
        ),
        (
            [1, 0],
            [-1, 0],
            -1.0,
        ),
        (
            [0, 1],
            [0, 1],
            1.0,
        ),
        (
            [1, 1],
            [1, 0],
            1 / sqrt(2),
        ),
        (
            [1, 1],
            [-1, 0],
            -1 / sqrt(2),
        ),
        (
            [3, 4],
            [6, 8],
            1.0,
        ),
        (
            [3, 4],
            [-6, -8],
            -1.0,
        ),
        (
            [1, 1],
            [1, -1],
            0.0,
        ),
        (
            [1, 2, 3],
            [2, 4, 6],
            1.0,
        ),
        (
            [1, 2, 3],
            [-2, -4, -6],
            -1.0,
        ),
        (
            [1, 0, 0],
            [0, 0, 1],
            0.0,
        ),
        (
            [1, 2, 3],
            [4, 5, 6],
            32 / (sqrt(14) * sqrt(77)),
        ),
        (
            [0.9, 0.8],
            [0.85, 0.75],
            1.365 / (sqrt(1.45) * sqrt(1.285)),
        ),
        (
            (3, 4),
            (6, 8),
            1.0,
        ),
        (
            [5],
            [10],
            1.0,
        ),
        (
            [5],
            [-10],
            -1.0,
        ),
        (
            [-5],
            [-10],
            1.0,
        ),
    ],
)
def test_calculate_cosine_similarity(
    vector_a,
    vector_b,
    expected,
):

    result = calculate_cosine_similarity(
        vector_a,
        vector_b,
    )

    assert result == pytest.approx(
        expected,
        abs=1e-12,
    )


# ==================================================
# INVALID INPUTS
# ==================================================


@pytest.mark.parametrize(
    "invalid_vector",
    [
        [],
        (),
        [0, 0],
        [float("nan"), 1],
        [float("inf"), 1],
        [float("-inf"), 1],
    ],
)
def test_invalid_first_vector(invalid_vector):

    with pytest.raises(ValueError):
        calculate_cosine_similarity(
            invalid_vector,
            [1, 2],
        )


@pytest.mark.parametrize(
    "invalid_vector",
    [
        [],
        (),
        [0, 0],
        [float("nan"), 1],
        [float("inf"), 1],
        [float("-inf"), 1],
    ],
)
def test_invalid_second_vector(invalid_vector):

    with pytest.raises(ValueError):
        calculate_cosine_similarity(
            [1, 2],
            invalid_vector,
        )


@pytest.mark.parametrize(
    "vector_a,vector_b",
    [
        ([1], [1, 2]),
        ([1, 2], [1]),
        ([1, 2, 3], [1, 2]),
        ([1, 2], [1, 2, 3]),
    ],
)
def test_cosine_similarity_dimension_mismatch(
    vector_a,
    vector_b,
):

    with pytest.raises(
        ValueError,
        match="Vectors must have the same dimensions",
    ):
        calculate_cosine_similarity(
            vector_a,
            vector_b,
        )


# ==================================================
# MATHEMATICAL PROPERTIES
# ==================================================


@pytest.mark.parametrize(
    "vector_a,vector_b",
    [
        ([1, 2], [3, 4]),
        ([1, 0], [0, 1]),
        ([1, 2], [-3, -4]),
        ([0.9, 0.8], [0.85, 0.75]),
        ([1, 2, 3], [4, 5, 6]),
    ],
)
def test_cosine_similarity_is_symmetric(
    vector_a,
    vector_b,
):

    forward = calculate_cosine_similarity(
        vector_a,
        vector_b,
    )

    backward = calculate_cosine_similarity(
        vector_b,
        vector_a,
    )

    assert forward == pytest.approx(backward)


@pytest.mark.parametrize(
    "vector",
    [
        [1, 2],
        [3, 4],
        [-1, -2],
        [0.9, 0.8],
        [1, 2, 3, 4, 5],
    ],
)
def test_vector_similarity_with_itself(vector):

    result = calculate_cosine_similarity(
        vector,
        vector,
    )

    assert result == pytest.approx(1.0)


@pytest.mark.parametrize(
    "scale_a,scale_b",
    [
        (2.0, 3.0),
        (0.5, 0.25),
        (100.0, 0.01),
        (1e100, 1e-100),
        (1e-100, 1e100),
    ],
)
def test_positive_scaling_preserves_similarity(
    scale_a,
    scale_b,
):

    vector_a = [1.0, 2.0]
    vector_b = [3.0, 4.0]

    original = calculate_cosine_similarity(
        vector_a,
        vector_b,
    )

    scaled = calculate_cosine_similarity(
        [value * scale_a for value in vector_a],
        [value * scale_b for value in vector_b],
    )

    assert scaled == pytest.approx(original)


def test_negative_scaling_reverses_similarity():

    vector_a = [1.0, 2.0]
    vector_b = [3.0, 4.0]

    original = calculate_cosine_similarity(
        vector_a,
        vector_b,
    )

    reversed_result = calculate_cosine_similarity(
        [-value for value in vector_a],
        vector_b,
    )

    assert reversed_result == pytest.approx(
        -original
    )


@pytest.mark.parametrize(
    "vector_a,vector_b",
    [
        ([1, 2], [1, 2]),
        ([1, 2], [-1, -2]),
        ([0.1, 0.2, 0.3], [0.1, 0.2, 0.3]),
        ([1, 0], [0, 1]),
        ([0.9, 0.8], [0.85, 0.75]),
    ],
)
def test_similarity_is_within_valid_range(
    vector_a,
    vector_b,
):

    result = calculate_cosine_similarity(
        vector_a,
        vector_b,
    )

    assert -1.0 <= result <= 1.0


# ==================================================
# NUMERICAL STABILITY
# ==================================================


@pytest.mark.parametrize(
    "vector_a,vector_b,expected",
    [
        pytest.param(
            [1e300, 1e300],
            [1e300, 1e300],
            1.0,
            id="very-large-values",
        ),
        pytest.param(
            [1e-300, 1e-300],
            [1e-300, 1e-300],
            1.0,
            id="very-small-values",
        ),
        pytest.param(
            [1e300, 1e300],
            [1e-300, 1e-300],
            1.0,
            id="different-scales",
        ),
        pytest.param(
            [1e300, 0],
            [0, 1e300],
            0.0,
            id="large-perpendicular-vectors",
        ),
        pytest.param(
            [1e-300, 0],
            [0, 1e-300],
            0.0,
            id="small-perpendicular-vectors",
        ),
        pytest.param(
            [1e300, 1e300],
            [-1e300, -1e300],
            -1.0,
            id="large-opposite-vectors",
        ),
        pytest.param(
            [1e-300, 1e-300],
            [-1e-300, -1e-300],
            -1.0,
            id="small-opposite-vectors",
        ),
        pytest.param(
            [1e300, 1e-300],
            [1.0, 0.0],
            1.0,
            id="mixed-component-scales",
        ),
        pytest.param(
            [5e-324, 5e-324],
            [5e-324, 5e-324],
            1.0,
            id="subnormal-floating-point-values",
        ),
        pytest.param(
            [1.7e308, 1.7e308],
            [1.7e308, 1.7e308],
            1.0,
            id="near-maximum-float",
        ),
    ],
)
def test_numerical_stability(
    vector_a,
    vector_b,
    expected,
):

    result = calculate_cosine_similarity(
        vector_a,
        vector_b,
    )

    assert isfinite(result)

    assert result == pytest.approx(
        expected,
        abs=1e-12,
    )

    assert -1.0 <= result <= 1.0


# ==================================================
# HIGH-DIMENSIONAL EMBEDDINGS
# ==================================================


@pytest.mark.parametrize(
    "dimensions",
    [
        128,
        384,
        768,
        1536,
        3072,
    ],
)
def test_high_dimensional_identical_vectors(
    dimensions,
):

    vector_a = [0.5] * dimensions
    vector_b = [0.5] * dimensions

    result = calculate_cosine_similarity(
        vector_a,
        vector_b,
    )

    assert result == pytest.approx(1.0)


@pytest.mark.parametrize(
    "dimensions",
    [
        128,
        768,
        1536,
    ],
)
def test_high_dimensional_perpendicular_vectors(
    dimensions,
):

    vector_a = [0.0] * dimensions
    vector_b = [0.0] * dimensions

    vector_a[0] = 1.0
    vector_b[-1] = 1.0

    result = calculate_cosine_similarity(
        vector_a,
        vector_b,
    )

    assert result == pytest.approx(0.0)


def test_high_dimensional_opposite_vectors():

    vector_a = [0.5] * 1536
    vector_b = [-0.5] * 1536

    result = calculate_cosine_similarity(
        vector_a,
        vector_b,
    )

    assert result == pytest.approx(-1.0)


# ==================================================
# ADDITIONAL BEHAVIOR
# ==================================================


def test_similarity_returns_float():

    result = calculate_cosine_similarity(
        [1, 2],
        [3, 4],
    )

    assert isinstance(result, float)


def test_original_vectors_are_not_modified():

    vector_a = [3.0, 4.0]
    vector_b = [6.0, 8.0]

    original_a = vector_a.copy()
    original_b = vector_b.copy()

    calculate_cosine_similarity(
        vector_a,
        vector_b,
    )

    assert vector_a == original_a
    assert vector_b == original_b


def test_similarity_is_deterministic():

    vector_a = [0.9, 0.8, 0.2]
    vector_b = [0.85, 0.75, 0.1]

    first = calculate_cosine_similarity(
        vector_a,
        vector_b,
    )

    second = calculate_cosine_similarity(
        vector_a,
        vector_b,
    )

    assert first == second


# ==================================================
# PANTRYPILOT BUSINESS SCENARIO
# ==================================================


def test_semantic_candidate_similarity_ranking():

    ingredient_embedding = [0.9, 0.8]

    chickpeas_embedding = [0.9, 0.8]

    garbanzo_beans_embedding = [0.85, 0.75]

    chocolate_milk_embedding = [0.1, 0.9]

    chickpeas_score = calculate_cosine_similarity(
        ingredient_embedding,
        chickpeas_embedding,
    )

    garbanzo_score = calculate_cosine_similarity(
        ingredient_embedding,
        garbanzo_beans_embedding,
    )

    chocolate_milk_score = (
        calculate_cosine_similarity(
            ingredient_embedding,
            chocolate_milk_embedding,
        )
    )

    assert (
        chickpeas_score
        > garbanzo_score
        > chocolate_milk_score
    )

    assert chickpeas_score == pytest.approx(1.0)

    assert garbanzo_score > 0.99