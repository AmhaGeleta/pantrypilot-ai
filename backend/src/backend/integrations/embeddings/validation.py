from collections.abc import Sequence

from math import isfinite

from backend.integrations.embeddings.base import (
    EmbeddingProviderError,
)

def validate_embedding_inputs(
    texts: Sequence[str],
) -> tuple[str, ...]:

    if (
        not isinstance(texts, Sequence)
        or isinstance(texts, (str, bytes))
    ):
        raise ValueError(
            "Embedding inputs must be a sequence of strings"
        )

    if len(texts) == 0:
        raise ValueError(
            "Embedding inputs cannot be empty"
        )

    normalized_texts: list[str] = []

    for text in texts:

        if not isinstance(text, str):
            raise ValueError(
                "Embedding input must be a string"
            )

        normalized_text = text.strip()

        if not normalized_text:
            raise ValueError(
                "Embedding input cannot be blank"
            )

        normalized_texts.append(normalized_text)

    return tuple(normalized_texts)


def validate_embedding_vector(
    vector: Sequence[float],
) -> tuple[float, ...]:

    if (
        not isinstance(vector, Sequence)
        or isinstance(vector, (str, bytes))
        or len(vector) == 0
    ):
        raise EmbeddingProviderError(
            "Embedding vector must be a non-empty sequence"
        )

    normalized_vector: list[float] = []

    for value in vector:

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
        ):
            raise EmbeddingProviderError(
                "Embedding values must be numerical"
            )

        try:
            normalized_value = float(value)

        except OverflowError as exc:
            raise EmbeddingProviderError(
                "Embedding values must be finite"
            ) from exc

        if not isfinite(normalized_value):
            raise EmbeddingProviderError(
                "Embedding values must be finite"
            )

        normalized_vector.append(normalized_value)

    if all(value == 0 for value in normalized_vector):
        raise EmbeddingProviderError(
            "Embedding vector cannot have zero magnitude"
        )

    return tuple(normalized_vector)


def validate_embedding_batch(
    embeddings: Sequence[Sequence[float]],
    expected_count: int,
) -> tuple[tuple[float, ...], ...]:

    if expected_count <= 0:
        raise ValueError(
            "Expected embedding count must be positive"
        )

    if (
        not isinstance(embeddings, Sequence)
        or isinstance(embeddings, (str, bytes))
    ):
        raise EmbeddingProviderError(
            "Embedding batch must be a sequence"
        )

    if len(embeddings) != expected_count:
        raise EmbeddingProviderError(
            "Embedding count does not match input count"
        )

    validated_embeddings = tuple(
        validate_embedding_vector(vector)
        for vector in embeddings
    )

    expected_dimensions = len(
        validated_embeddings[0]
    )

    if any(
        len(vector) != expected_dimensions
        for vector in validated_embeddings
    ):
        raise EmbeddingProviderError(
            "Embedding vectors must have consistent dimensions"
        )

    return validated_embeddings