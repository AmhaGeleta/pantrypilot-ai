from math import sqrt, isfinite
from collections.abc import Sequence


def _validate_vector(
    vector: Sequence[float],
) -> None:

    if len(vector) == 0:
        raise ValueError(
            "Vector cannot be empty"
        )

    if not all(isfinite(value) for value in vector):
        raise ValueError(
            "Vector values must be finite"
        )

    if all(value == 0 for value in vector):
        raise ValueError(
            "Vector cannot have zero magnitude"
        )


def _dot_product(
    vector_a: Sequence[float],
    vector_b: Sequence[float],
) -> float:

    return sum(
        a * b
        for a, b in zip(
            vector_a,
            vector_b,
            strict=True,
        )
    )


def _vector_magnitude(
    vector: Sequence[float],
) -> float:

    return sqrt(
        sum(
            value ** 2
            for value in vector
        )
    )


def calculate_cosine_similarity(
    vector_a: Sequence[float],
    vector_b: Sequence[float],
) -> float:

    _validate_vector(vector_a)
    _validate_vector(vector_b)

    if len(vector_a) != len(vector_b):
        raise ValueError(
            "Vectors must have the same dimensions"
        )

    scale_a = max(abs(value) for value in vector_a)
    scale_b = max(abs(value) for value in vector_b)

    scaled_a = tuple(
        value / scale_a for value in vector_a
    )

    scaled_b = tuple(
        value / scale_b for value in vector_b
    )

    dot_product = _dot_product(scaled_a, scaled_b)

    magnitude_a = _vector_magnitude(scaled_a)
    magnitude_b = _vector_magnitude(scaled_b)

    similarity = dot_product / (
        magnitude_a * magnitude_b
    )

    return max(-1.0, min(1.0, similarity))