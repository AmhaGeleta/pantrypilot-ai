from abc import ABC, abstractmethod
from collections.abc import Sequence

class EmbeddingProviderError(Exception):
    """Raised when an embedding provider fails."""

    pass

class EmbeddingProvider(ABC):

    @property
    @abstractmethod
    def provider_name(self) -> str:

        raise NotImplementedError

    @property
    @abstractmethod
    def model_name(self) -> str:

        raise NotImplementedError

    @abstractmethod
    def embed(
        self,
        texts: Sequence[str],
    ) -> tuple[tuple[float, ...], ...]:
        raise NotImplementedError