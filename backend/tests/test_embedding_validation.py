import pytest

from backend.integrations.embeddings.base import (
    EmbeddingProviderError,
)

from backend.integrations.embeddings.validation import (
    validate_embedding_inputs,
    validate_embedding_vector,
    validate_embedding_batch,
)


# ==================================================
# EMBEDDING INPUT VALIDATION
# ==================================================


@pytest.mark.parametrize(
    "texts,expected",
    [
        (
            ["Milk"],
            ("Milk",),
        ),
        (
            ["Chickpeas", "Garbanzo Beans"],
            ("Chickpeas", "Garbanzo Beans"),
        ),
        (
            ("Rice", "Eggs"),
            ("Rice", "Eggs"),
        ),
        (
            ["  Milk  "],
            ("Milk",),
        ),
        (
            ["\tMilk\n"],
            ("Milk",),
        ),
        (
            ["  Rice  ", "  Eggs  "],
            ("Rice", "Eggs"),
        ),
        (
            ["MILK", "Milk", "milk"],
            ("MILK", "Milk", "milk"),
        ),
        (
            ["Lactose-free 2% Milk"],
            ("Lactose-free 2% Milk",),
        ),
        (
            ["Whole  Milk"],
            ("Whole  Milk",),
        ),
        (
            ["Milk", "Milk"],
            ("Milk", "Milk"),
        ),
        (
            ["Café", "Bérbéré", "ሽሮ"],
            ("Café", "Bérbéré", "ሽሮ"),
        ),
    ],
)
def test_validate_embedding_inputs(
    texts,
    expected,
):

    result = validate_embedding_inputs(texts)

    assert result == expected


@pytest.mark.parametrize(
    "texts",
    [
        [],
        (),
    ],
)
def test_empty_embedding_inputs(texts):

    with pytest.raises(
        ValueError,
        match="Embedding inputs cannot be empty",
    ):
        validate_embedding_inputs(texts)


@pytest.mark.parametrize(
    "texts",
    [
        "",
        "Milk",
        b"Milk",
        b"",
        {"Milk", "Rice"},
        {"ingredient": "Milk"},
        123,
        None,
    ],
)
def test_invalid_input_collection(texts):

    with pytest.raises(
        ValueError,
        match="Embedding inputs must be a sequence of strings",
    ):
        validate_embedding_inputs(texts)


def test_generator_input_rejected():

    texts = (
        text for text in ["Milk", "Rice"]
    )

    with pytest.raises(
        ValueError,
        match="Embedding inputs must be a sequence of strings",
    ):
        validate_embedding_inputs(texts)


@pytest.mark.parametrize(
    "texts",
    [
        [""],
        ["   "],
        ["\t"],
        ["\n"],
        ["\t \n"],
        ["Milk", ""],
        ["Milk", "   "],
        ["", "Milk"],
    ],
)
def test_blank_embedding_input(texts):

    with pytest.raises(
        ValueError,
        match="Embedding input cannot be blank",
    ):
        validate_embedding_inputs(texts)


@pytest.mark.parametrize(
    "texts",
    [
        [123],
        [1.5],
        [True],
        [None],
        [b"Milk"],
        [["Milk"]],
        [{"name": "Milk"}],
        ["Milk", 123],
        ["Milk", None],
    ],
)
def test_non_string_embedding_input(texts):

    with pytest.raises(
        ValueError,
        match="Embedding input must be a string",
    ):
        validate_embedding_inputs(texts)


def test_input_order_is_preserved():

    texts = [
        "Eggs",
        "Milk",
        "Rice",
    ]

    result = validate_embedding_inputs(texts)

    assert result == tuple(texts)


def test_duplicate_inputs_are_preserved():

    result = validate_embedding_inputs(
        ["Milk", "Rice", "Milk"]
    )

    assert result == (
        "Milk",
        "Rice",
        "Milk",
    )


def test_input_returns_tuple():

    result = validate_embedding_inputs(
        ["Milk", "Rice"]
    )

    assert isinstance(result, tuple)


def test_original_inputs_are_not_modified():

    texts = ["  Milk  ", "Rice "]

    original = texts.copy()

    validate_embedding_inputs(texts)

    assert texts == original


# ==================================================
# INDIVIDUAL EMBEDDING VECTOR VALIDATION
# ==================================================


@pytest.mark.parametrize(
    "vector,expected",
    [
        (
            [0.9, 0.8],
            (0.9, 0.8),
        ),
        (
            [-0.5, 0.8],
            (-0.5, 0.8),
        ),
        (
            [1, 2, 3],
            (1.0, 2.0, 3.0),
        ),
        (
            [1, 0.8, -0.5],
            (1.0, 0.8, -0.5),
        ),
        (
            [0, 1],
            (0.0, 1.0),
        ),
        (
            [1, 0],
            (1.0, 0.0),
        ),
        (
            [-1, -2],
            (-1.0, -2.0),
        ),
        (
            [0.5],
            (0.5,),
        ),
        (
            [-0.5],
            (-0.5,),
        ),
        (
            (0.9, 0.8),
            (0.9, 0.8),
        ),
        (
            [1e300, 1e300],
            (1e300, 1e300),
        ),
        (
            [1e-300, 1e-300],
            (1e-300, 1e-300),
        ),
    ],
)
def test_validate_embedding_vector(
    vector,
    expected,
):

    result = validate_embedding_vector(vector)

    assert result == expected


@pytest.mark.parametrize(
    "vector",
    [
        [],
        (),
        "",
        "0.9",
        b"0.9",
        None,
        1.5,
        {"x": 0.9, "y": 0.8},
        {0.9, 0.8},
    ],
)
def test_invalid_vector_collection(vector):

    with pytest.raises(
        EmbeddingProviderError,
        match="Embedding vector must be a non-empty sequence",
    ):
        validate_embedding_vector(vector)


@pytest.mark.parametrize(
    "vector",
    [
        ["0.9"],
        [0.9, "0.8"],
        [True, 0.8],
        [False, 0.8],
        [None, 0.8],
        [b"0.9", 0.8],
        [[0.9], 0.8],
        [{"value": 0.9}, 0.8],
        [complex(1, 2), 0.8],
    ],
)
def test_non_numerical_vector_components(vector):

    with pytest.raises(
        EmbeddingProviderError,
        match="Embedding values must be numerical",
    ):
        validate_embedding_vector(vector)


@pytest.mark.parametrize(
    "vector",
    [
        [float("nan")],
        [float("nan"), 0.8],
        [0.9, float("nan")],
        [float("inf"), 0.8],
        [0.9, float("inf")],
        [float("-inf"), 0.8],
        [float("inf"), float("-inf")],
        [10**400, 0.8],
        [-(10**400), 0.8],
    ],
)
def test_non_finite_vector_components(vector):

    with pytest.raises(
        EmbeddingProviderError,
        match="Embedding values must be finite",
    ):
        validate_embedding_vector(vector)


@pytest.mark.parametrize(
    "vector",
    [
        [0],
        [0.0],
        [0, 0],
        [0.0, 0.0, 0.0],
        [-0.0, 0.0],
        (0, 0),
    ],
)
def test_zero_magnitude_vector(vector):

    with pytest.raises(
        EmbeddingProviderError,
        match="Embedding vector cannot have zero magnitude",
    ):
        validate_embedding_vector(vector)


def test_vector_returns_tuple():

    result = validate_embedding_vector(
        [0.9, 0.8]
    )

    assert isinstance(result, tuple)


def test_all_vector_components_are_floats():

    result = validate_embedding_vector(
        [1, 2, 3]
    )

    assert all(
        isinstance(value, float)
        for value in result
    )


def test_vector_order_is_preserved():

    result = validate_embedding_vector(
        [0.5, -0.9, 0.1]
    )

    assert result == (
        0.5,
        -0.9,
        0.1,
    )


def test_original_vector_is_not_modified():

    vector = [1, 0.8, -0.5]

    original = vector.copy()

    validate_embedding_vector(vector)

    assert vector == original

    assert isinstance(vector[0], int)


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
def test_high_dimensional_embedding_vector(
    dimensions,
):

    vector = [0.5] * dimensions

    result = validate_embedding_vector(vector)

    assert len(result) == dimensions

    assert result == tuple(vector)


# ==================================================
# EMBEDDING BATCH VALIDATION
# ==================================================


@pytest.mark.parametrize(
    "embeddings,expected_count,expected",
    [
        (
            [[0.9, 0.8]],
            1,
            ((0.9, 0.8),),
        ),
        (
            [
                [0.9, 0.8],
                [0.85, 0.75],
            ],
            2,
            (
                (0.9, 0.8),
                (0.85, 0.75),
            ),
        ),
        (
            [
                [0.9, 0.8, 0.2],
                [0.85, 0.75, 0.21],
                [0.1, 0.9, 0.7],
            ],
            3,
            (
                (0.9, 0.8, 0.2),
                (0.85, 0.75, 0.21),
                (0.1, 0.9, 0.7),
            ),
        ),
        (
            [
                [1, 2],
                [3, 4],
            ],
            2,
            (
                (1.0, 2.0),
                (3.0, 4.0),
            ),
        ),
        (
            (
                (0.9, 0.8),
                (0.85, 0.75),
            ),
            2,
            (
                (0.9, 0.8),
                (0.85, 0.75),
            ),
        ),
        (
            [[0.9], [0.8]],
            2,
            ((0.9,), (0.8,)),
        ),
    ],
)
def test_validate_embedding_batch(
    embeddings,
    expected_count,
    expected,
):

    result = validate_embedding_batch(
        embeddings,
        expected_count=expected_count,
    )

    assert result == expected


@pytest.mark.parametrize(
    "expected_count",
    [
        0,
        -1,
        -100,
    ],
)
def test_invalid_expected_embedding_count(
    expected_count,
):

    with pytest.raises(
        ValueError,
        match="Expected embedding count must be positive",
    ):
        validate_embedding_batch(
            [[0.9, 0.8]],
            expected_count=expected_count,
        )


@pytest.mark.parametrize(
    "embeddings",
    [
        None,
        "embeddings",
        b"embeddings",
        123,
        {"vector": [0.9, 0.8]},
        {0.9, 0.8},
    ],
)
def test_invalid_embedding_batch_collection(
    embeddings,
):

    with pytest.raises(
        EmbeddingProviderError,
        match="Embedding batch must be a sequence",
    ):
        validate_embedding_batch(
            embeddings,
            expected_count=1,
        )


@pytest.mark.parametrize(
    "embeddings,expected_count",
    [
        (
            [],
            1,
        ),
        (
            [[0.9, 0.8]],
            2,
        ),
        (
            [[0.9, 0.8], [0.1, 0.2]],
            1,
        ),
        (
            [[0.9], [0.8], [0.7]],
            2,
        ),
    ],
)
def test_embedding_count_mismatch(
    embeddings,
    expected_count,
):

    with pytest.raises(
        EmbeddingProviderError,
        match="Embedding count does not match input count",
    ):
        validate_embedding_batch(
            embeddings,
            expected_count=expected_count,
        )


@pytest.mark.parametrize(
    "embeddings",
    [
        [
            [0.9, 0.8],
            [0.85],
        ],
        [
            [0.9],
            [0.85, 0.75],
        ],
        [
            [0.9, 0.8],
            [0.85, 0.75, 0.2],
        ],
        [
            [0.9, 0.8, 0.2],
            [0.85, 0.75, 0.21],
            [0.1, 0.9],
        ],
    ],
)
def test_inconsistent_embedding_dimensions(
    embeddings,
):

    with pytest.raises(
        EmbeddingProviderError,
        match="Embedding vectors must have consistent dimensions",
    ):
        validate_embedding_batch(
            embeddings,
            expected_count=len(embeddings),
        )


@pytest.mark.parametrize(
    "invalid_vector",
    [
        [],
        [0, 0],
        [float("nan"), 0.8],
        [float("inf"), 0.8],
        [float("-inf"), 0.8],
        [True, 0.8],
        ["0.9", 0.8],
        [None, 0.8],
        None,
        "invalid-vector",
    ],
)
def test_batch_contains_invalid_vector(
    invalid_vector,
):

    embeddings = [
        [0.9, 0.8],
        invalid_vector,
    ]

    with pytest.raises(EmbeddingProviderError):
        validate_embedding_batch(
            embeddings,
            expected_count=2,
        )


def test_invalid_first_vector_in_batch():

    with pytest.raises(EmbeddingProviderError):
        validate_embedding_batch(
            [
                [0, 0],
                [0.9, 0.8],
            ],
            expected_count=2,
        )


def test_batch_preserves_vector_order():

    embeddings = [
        [0.1, 0.2],
        [0.3, 0.4],
        [0.5, 0.6],
    ]

    result = validate_embedding_batch(
        embeddings,
        expected_count=3,
    )

    assert result == (
        (0.1, 0.2),
        (0.3, 0.4),
        (0.5, 0.6),
    )


def test_batch_preserves_duplicate_vectors():

    embeddings = [
        [0.9, 0.8],
        [0.9, 0.8],
    ]

    result = validate_embedding_batch(
        embeddings,
        expected_count=2,
    )

    assert result == (
        (0.9, 0.8),
        (0.9, 0.8),
    )


def test_batch_returns_nested_tuples():

    result = validate_embedding_batch(
        [
            [0.9, 0.8],
            [0.85, 0.75],
        ],
        expected_count=2,
    )

    assert isinstance(result, tuple)

    assert all(
        isinstance(vector, tuple)
        for vector in result
    )


def test_batch_is_immutable():

    result = validate_embedding_batch(
        [
            [0.9, 0.8],
            [0.85, 0.75],
        ],
        expected_count=2,
    )

    with pytest.raises(TypeError):
        result[0][0] = 1.0


def test_original_batch_is_not_modified():

    embeddings = [
        [1, 2],
        [3, 4],
    ]

    original = [
        vector.copy()
        for vector in embeddings
    ]

    validate_embedding_batch(
        embeddings,
        expected_count=2,
    )

    assert embeddings == original

    assert isinstance(embeddings[0][0], int)


def test_validated_batch_is_independent_of_source():

    embeddings = [
        [0.9, 0.8],
        [0.85, 0.75],
    ]

    result = validate_embedding_batch(
        embeddings,
        expected_count=2,
    )

    embeddings[0][0] = 0.1

    assert result[0][0] == 0.9


@pytest.mark.parametrize(
    "dimensions",
    [
        128,
        768,
        1536,
        3072,
    ],
)
def test_high_dimensional_embedding_batch(
    dimensions,
):

    embeddings = [
        [0.5] * dimensions,
        [0.8] * dimensions,
    ]

    result = validate_embedding_batch(
        embeddings,
        expected_count=2,
    )

    assert len(result) == 2

    assert all(
        len(vector) == dimensions
        for vector in result
    )


# ==================================================
# COMPLETE VALIDATION WORKFLOW
# ==================================================


def test_complete_embedding_validation_workflow():

    texts = [
        "  Chickpeas  ",
        "Garbanzo Beans",
        "Chocolate Milk",
    ]

    validated_texts = validate_embedding_inputs(
        texts
    )

    embeddings = [
        [0.9, 0.8, 0.2],
        [0.85, 0.75, 0.21],
        [0.1, 0.9, 0.7],
    ]

    validated_embeddings = validate_embedding_batch(
        embeddings,
        expected_count=len(validated_texts),
    )

    result = dict(
        zip(
            validated_texts,
            validated_embeddings,
            strict=True,
        )
    )

    assert result == {
        "Chickpeas": (0.9, 0.8, 0.2),
        "Garbanzo Beans": (0.85, 0.75, 0.21),
        "Chocolate Milk": (0.1, 0.9, 0.7),
    }