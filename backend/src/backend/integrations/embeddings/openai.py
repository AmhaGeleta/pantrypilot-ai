from openai import OpenAI

from backend.integrations.embeddings.base import (
    EmbeddingProvider,
)

from collections.abc import Sequence

from openai import OpenAI, APIError

from backend.integrations.embeddings.base import (
    EmbeddingProvider,
    EmbeddingProviderError,
)

from backend.integrations.embeddings.validation import (
    validate_embedding_inputs,
    validate_embedding_batch,
)

class OpenAIEmbeddingProvider(EmbeddingProvider):

    @property
    def provider_name(self) -> str:

        return "openai"

    @property
    def model_name(self) -> str:

        return self._model_name

    def __init__(
        self,
        client: OpenAI,
        *,
        model_name: str,
    ):

        model_name = model_name.strip()

        if not model_name:
            raise ValueError(
                "Embedding model name cannot be blank"
            )

        self._client = client
        self._model_name = model_name
        

    def embed(
        self,
        texts: Sequence[str],
    ) -> tuple[tuple[float, ...], ...]:

        normalized_texts = validate_embedding_inputs(
            texts
        )

        if len(normalized_texts) > 2048:
            raise ValueError(
                "Embedding batch cannot exceed 2048 inputs"
            )

        try:
            response = self._client.embeddings.create(
                model=self._model_name,
                input=list(normalized_texts),
                encoding_format="float",
            )

        except APIError as exc:
            raise EmbeddingProviderError(
                "OpenAI embedding request failed"
            ) from exc

        if response.model != self._model_name:
            raise EmbeddingProviderError(
                "Embedding response model mismatch"
            )

        ordered_data = sorted(
            response.data,
            key=lambda item: item.index,
        )

        received_indices = [
            item.index
            for item in ordered_data
        ]

        expected_indices = list(
            range(len(normalized_texts))
        )

        if received_indices != expected_indices:
            raise EmbeddingProviderError(
                "Invalid embedding response indices"
            )

        embeddings = [
            item.embedding
            for item in ordered_data
        ]

        return validate_embedding_batch(
            embeddings,
            expected_count=len(normalized_texts),
        )