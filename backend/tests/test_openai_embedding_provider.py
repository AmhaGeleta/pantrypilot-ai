from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from openai import APIError

from backend.integrations.embeddings.base import (
    EmbeddingProvider,
    EmbeddingProviderError,
)

from backend.integrations.embeddings.openai import (
    OpenAIEmbeddingProvider,
)


MODEL_NAME = "text-embedding-3-small"


# ==================================================
# TEST HELPERS
# ==================================================


def make_embedding(
    index: int,
    embedding: list[float],
):

    return SimpleNamespace(
        index=index,
        embedding=embedding,
    )


def make_response(
    data,
    model: str = MODEL_NAME,
):

    return SimpleNamespace(
        model=model,
        data=data,
    )


@pytest.fixture
def client():

    return Mock()


@pytest.fixture
def provider(client):

    return OpenAIEmbeddingProvider(
        client=client,
        model_name=MODEL_NAME,
    )


# ==================================================
# PROVIDER CONSTRUCTION
# ==================================================


def test_provider_implements_abstract_interface(
    provider,
):

    assert isinstance(
        provider,
        EmbeddingProvider,
    )


def test_provider_name(provider):

    assert provider.provider_name == "openai"


def test_model_name(provider):

    assert provider.model_name == MODEL_NAME


def test_custom_model_name(client):

    provider = OpenAIEmbeddingProvider(
        client=client,
        model_name="text-embedding-3-large",
    )

    assert (
        provider.model_name
        == "text-embedding-3-large"
    )


def test_model_name_normalization(client):

    provider = OpenAIEmbeddingProvider(
        client=client,
        model_name="  text-embedding-3-small  ",
    )

    assert provider.model_name == MODEL_NAME


@pytest.mark.parametrize(
    "model_name",
    [
        "",
        "   ",
        "\t",
        "\n",
    ],
)
def test_blank_model_name(
    client,
    model_name,
):

    with pytest.raises(
        ValueError,
        match="Embedding model name cannot be blank",
    ):
        OpenAIEmbeddingProvider(
            client=client,
            model_name=model_name,
        )


def test_initialization_does_not_call_api(
    client,
):

    OpenAIEmbeddingProvider(
        client=client,
        model_name=MODEL_NAME,
    )

    client.embeddings.create.assert_not_called()


# ==================================================
# SUCCESSFUL EMBEDDING REQUESTS
# ==================================================


def test_embed_single_text(
    client,
    provider,
):

    client.embeddings.create.return_value = (
        make_response(
            [
                make_embedding(
                    0,
                    [0.9, 0.8],
                )
            ]
        )
    )

    result = provider.embed(["Chickpeas"])

    assert result == ((0.9, 0.8),)

    client.embeddings.create.assert_called_once_with(
        model=MODEL_NAME,
        input=["Chickpeas"],
        encoding_format="float",
    )


def test_embed_multiple_texts(
    client,
    provider,
):

    client.embeddings.create.return_value = (
        make_response(
            [
                make_embedding(0, [0.9, 0.8]),
                make_embedding(1, [0.85, 0.75]),
                make_embedding(2, [0.1, 0.9]),
            ]
        )
    )

    result = provider.embed(
        [
            "Chickpeas",
            "Garbanzo Beans",
            "Chocolate Milk",
        ]
    )

    assert result == (
        (0.9, 0.8),
        (0.85, 0.75),
        (0.1, 0.9),
    )

    client.embeddings.create.assert_called_once_with(
        model=MODEL_NAME,
        input=[
            "Chickpeas",
            "Garbanzo Beans",
            "Chocolate Milk",
        ],
        encoding_format="float",
    )


def test_embed_normalizes_input_text(
    client,
    provider,
):

    client.embeddings.create.return_value = (
        make_response(
            [
                make_embedding(0, [0.9, 0.8]),
                make_embedding(1, [0.85, 0.75]),
            ]
        )
    )

    provider.embed(
        [
            "  Chickpeas  ",
            "\tGarbanzo Beans\n",
        ]
    )

    client.embeddings.create.assert_called_once_with(
        model=MODEL_NAME,
        input=[
            "Chickpeas",
            "Garbanzo Beans",
        ],
        encoding_format="float",
    )


def test_embed_accepts_tuple_inputs(
    client,
    provider,
):

    client.embeddings.create.return_value = (
        make_response(
            [
                make_embedding(0, [0.9, 0.8]),
                make_embedding(1, [0.85, 0.75]),
            ]
        )
    )

    result = provider.embed(
        ("Chickpeas", "Garbanzo Beans")
    )

    assert result == (
        (0.9, 0.8),
        (0.85, 0.75),
    )

    client.embeddings.create.assert_called_once_with(
        model=MODEL_NAME,
        input=[
            "Chickpeas",
            "Garbanzo Beans",
        ],
        encoding_format="float",
    )


def test_embed_uses_configured_model(client):

    custom_model = "text-embedding-3-large"

    provider = OpenAIEmbeddingProvider(
        client=client,
        model_name=custom_model,
    )

    client.embeddings.create.return_value = (
        make_response(
            [
                make_embedding(0, [0.9, 0.8])
            ],
            model=custom_model,
        )
    )

    provider.embed(["Chickpeas"])

    client.embeddings.create.assert_called_once_with(
        model=custom_model,
        input=["Chickpeas"],
        encoding_format="float",
    )


def test_embed_returns_nested_tuples(
    client,
    provider,
):

    client.embeddings.create.return_value = (
        make_response(
            [
                make_embedding(0, [0.9, 0.8]),
                make_embedding(1, [0.85, 0.75]),
            ]
        )
    )

    result = provider.embed(
        ["Chickpeas", "Garbanzo Beans"]
    )

    assert isinstance(result, tuple)

    assert all(
        isinstance(vector, tuple)
        for vector in result
    )


def test_embed_preserves_duplicate_texts(
    client,
    provider,
):

    client.embeddings.create.return_value = (
        make_response(
            [
                make_embedding(0, [0.9, 0.8]),
                make_embedding(1, [0.9, 0.8]),
            ]
        )
    )

    result = provider.embed(
        ["Chickpeas", "Chickpeas"]
    )

    assert result == (
        (0.9, 0.8),
        (0.9, 0.8),
    )

    client.embeddings.create.assert_called_once_with(
        model=MODEL_NAME,
        input=["Chickpeas", "Chickpeas"],
        encoding_format="float",
    )


def test_original_texts_are_not_modified(
    client,
    provider,
):

    texts = [
        "  Chickpeas  ",
        "Garbanzo Beans",
    ]

    original = texts.copy()

    client.embeddings.create.return_value = (
        make_response(
            [
                make_embedding(0, [0.9, 0.8]),
                make_embedding(1, [0.85, 0.75]),
            ]
        )
    )

    provider.embed(texts)

    assert texts == original


# ==================================================
# REQUEST VALIDATION
# ==================================================


@pytest.mark.parametrize(
    "texts",
    [
        [],
        (),
        "",
        "Chickpeas",
        [" "],
        [""],
        ["Chickpeas", ""],
        [123],
        [None],
        {"Chickpeas", "Milk"},
        None,
    ],
)
def test_invalid_inputs_prevent_api_request(
    client,
    provider,
    texts,
):

    with pytest.raises(ValueError):
        provider.embed(texts)

    client.embeddings.create.assert_not_called()


def test_embedding_batch_limit_exceeded(
    client,
    provider,
):

    texts = ["Milk"] * 2049

    with pytest.raises(
        ValueError,
        match="Embedding batch cannot exceed 2048 inputs",
    ):
        provider.embed(texts)

    client.embeddings.create.assert_not_called()


def test_maximum_embedding_batch_allowed(
    client,
    provider,
):

    texts = ["Milk"] * 2048

    client.embeddings.create.return_value = (
        make_response(
            [
                make_embedding(index, [0.9])
                for index in range(2048)
            ]
        )
    )

    result = provider.embed(texts)

    assert len(result) == 2048

    client.embeddings.create.assert_called_once()


# ==================================================
# RESPONSE ORDERING
# ==================================================


def test_embed_restores_original_input_order(
    client,
    provider,
):

    client.embeddings.create.return_value = (
        make_response(
            [
                make_embedding(2, [0.1, 0.9]),
                make_embedding(0, [0.9, 0.8]),
                make_embedding(1, [0.85, 0.75]),
            ]
        )
    )

    result = provider.embed(
        [
            "Chickpeas",
            "Garbanzo Beans",
            "Chocolate Milk",
        ]
    )

    assert result == (
        (0.9, 0.8),
        (0.85, 0.75),
        (0.1, 0.9),
    )


def test_response_data_is_not_modified(
    client,
    provider,
):

    data = [
        make_embedding(1, [0.85, 0.75]),
        make_embedding(0, [0.9, 0.8]),
    ]

    client.embeddings.create.return_value = (
        make_response(data)
    )

    provider.embed(
        ["Chickpeas", "Garbanzo Beans"]
    )

    assert [
        item.index for item in data
    ] == [1, 0]


@pytest.mark.parametrize(
    "indices",
    [
        pytest.param(
            [0, 2],
            id="missing-index",
        ),
        pytest.param(
            [0, 1, 1],
            id="duplicate-index",
        ),
        pytest.param(
            [0, 1, 3],
            id="out-of-range-index",
        ),
        pytest.param(
            [-1, 0, 1],
            id="negative-index",
        ),
        pytest.param(
            [1, 2, 3],
            id="missing-zero-index",
        ),
        pytest.param(
            [0, 1, 2, 3],
            id="too-many-embeddings",
        ),
        pytest.param(
            [],
            id="empty-response",
        ),
    ],
)
def test_invalid_response_indices(
    client,
    provider,
    indices,
):

    client.embeddings.create.return_value = (
        make_response(
            [
                make_embedding(index, [0.9, 0.8])
                for index in indices
            ]
        )
    )

    with pytest.raises(
        EmbeddingProviderError,
        match="Invalid embedding response indices",
    ):
        provider.embed(
            [
                "Chickpeas",
                "Garbanzo Beans",
                "Chocolate Milk",
            ]
        )


# ==================================================
# RESPONSE MODEL VALIDATION
# ==================================================


@pytest.mark.parametrize(
    "response_model",
    [
        "text-embedding-3-large",
        "unexpected-model",
        "",
    ],
)
def test_response_model_mismatch(
    client,
    provider,
    response_model,
):

    client.embeddings.create.return_value = (
        make_response(
            [
                make_embedding(0, [0.9, 0.8])
            ],
            model=response_model,
        )
    )

    with pytest.raises(
        EmbeddingProviderError,
        match="Embedding response model mismatch",
    ):
        provider.embed(["Chickpeas"])


# ==================================================
# EMBEDDING RESPONSE VALIDATION
# ==================================================


@pytest.mark.parametrize(
    "invalid_vector",
    [
        [],
        [0, 0],
        [float("nan"), 0.8],
        [float("inf"), 0.8],
        [float("-inf"), 0.8],
        ["0.9", 0.8],
        [True, 0.8],
        [None, 0.8],
    ],
)
def test_embed_rejects_invalid_vector(
    client,
    provider,
    invalid_vector,
):

    client.embeddings.create.return_value = (
        make_response(
            [
                make_embedding(
                    0,
                    invalid_vector,
                )
            ]
        )
    )

    with pytest.raises(EmbeddingProviderError):
        provider.embed(["Chickpeas"])


def test_embed_rejects_inconsistent_dimensions(
    client,
    provider,
):

    client.embeddings.create.return_value = (
        make_response(
            [
                make_embedding(0, [0.9, 0.8]),
                make_embedding(1, [0.85]),
            ]
        )
    )

    with pytest.raises(
        EmbeddingProviderError,
        match="Embedding vectors must have consistent dimensions",
    ):
        provider.embed(
            ["Chickpeas", "Garbanzo Beans"]
        )


def test_embed_normalizes_integer_components(
    client,
    provider,
):

    client.embeddings.create.return_value = (
        make_response(
            [
                make_embedding(0, [1, 2, 3])
            ]
        )
    )

    result = provider.embed(["Chickpeas"])

    assert result == ((1.0, 2.0, 3.0),)

    assert all(
        isinstance(value, float)
        for value in result[0]
    )


def test_embed_high_dimensional_vectors(
    client,
    provider,
):

    client.embeddings.create.return_value = (
        make_response(
            [
                make_embedding(0, [0.5] * 1536),
                make_embedding(1, [0.8] * 1536),
            ]
        )
    )

    result = provider.embed(
        ["Chickpeas", "Garbanzo Beans"]
    )

    assert len(result) == 2

    assert all(
        len(vector) == 1536
        for vector in result
    )


# ==================================================
# ERROR HANDLING
# ==================================================


def test_api_error_is_translated(
    client,
    provider,
):

    original_error = APIError(
        "Service unavailable",
         request=Mock(headers={}),
        body=None,
    )

    client.embeddings.create.side_effect = (
        original_error
    )

    with pytest.raises(
        EmbeddingProviderError,
        match="OpenAI embedding request failed",
    ) as exc_info:

        provider.embed(["Chickpeas"])

    assert exc_info.value.__cause__ is original_error


def test_unexpected_error_propagates(
    client,
    provider,
):

    client.embeddings.create.side_effect = (
        RuntimeError("Unexpected programming error")
    )

    with pytest.raises(
        RuntimeError,
        match="Unexpected programming error",
    ):
        provider.embed(["Chickpeas"])


def test_provider_does_not_implement_extra_retries(
    client,
    provider,
):

    client.embeddings.create.side_effect = APIError(
        "Temporary API failure",
         request=Mock(headers={}),
        body=None,
    )

    with pytest.raises(EmbeddingProviderError):
        provider.embed(["Chickpeas"])

    client.embeddings.create.assert_called_once()