from pydantic import BaseModel

from backend.integrations.llm.base import (
    ResponseT,
    LLMProviderError,
)

def validate_llm_text_input(
    text: str,
    field_name: str,
) -> str:

    if not isinstance(text, str):
        raise ValueError(
            f"{field_name} must be a string"
        )

    normalized_text = text.strip()

    if not normalized_text:
        raise ValueError(
            f"{field_name} cannot be blank"
        )

    return normalized_text


def validate_response_model(
    response_model: type[BaseModel],
) -> None:

    if (
        not isinstance(response_model, type)
        or not issubclass(response_model, BaseModel)
        or response_model is BaseModel
    ):
        raise ValueError(
            "Response model must be a Pydantic model subclass"
        )


def validate_structured_response(
    response: object,
    response_model: type[ResponseT],
) -> ResponseT:

    validate_response_model(response_model)

    if not isinstance(response, response_model):
        raise LLMProviderError(
            "LLM response does not match the expected model"
        )

    return response