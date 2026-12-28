from abc import ABC, abstractmethod

from typing import TypeVar

from pydantic import BaseModel


ResponseT = TypeVar(
    "ResponseT",
    bound=BaseModel,
)


class LLMProviderError(Exception):
    pass


class LLMProvider(ABC):

    @property
    @abstractmethod
    def provider_name(self) -> str:

        raise NotImplementedError

    @property
    @abstractmethod
    def model_name(self) -> str:

        raise NotImplementedError

    @abstractmethod
    def generate_structured(
        self,
        *,
        instructions: str,
        input_text: str,
        response_model: type[ResponseT],
    ) -> ResponseT:

        raise NotImplementedError
