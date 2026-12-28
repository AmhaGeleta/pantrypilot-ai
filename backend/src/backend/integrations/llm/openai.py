from openai import APIError, OpenAI

from backend.integrations.llm.base import (
    LLMProvider,
    LLMProviderError,
    ResponseT,
)

from backend.integrations.llm.validation import (
    validate_llm_text_input,
    validate_response_model,
    validate_structured_response,
)

from pydantic import ValidationError

class OpenAILLMProvider(LLMProvider):

    def __init__(
        self,
        client: OpenAI,
        *,
        model_name: str,
    ):

        model_name = model_name.strip()

        if not model_name:
            raise ValueError(
                "Model name cannot be blank"
            )

        self._client = client
        self._model_name = model_name

    @property
    def provider_name(self) -> str:

        return "openai"

    @property
    def model_name(self) -> str:

        return self._model_name


    def generate_structured(
        self,
        *,
        instructions: str,
        input_text: str,
        response_model: type[ResponseT],
    ) -> ResponseT:

        normalized_instructions = validate_llm_text_input(
            instructions,
            "Instructions",
        )

        normalized_input = validate_llm_text_input(
            input_text,
            "Input text",
        )

        validate_response_model(
            response_model
        )

        try:

            response = self._client.responses.parse(
                model=self._model_name,
                instructions=normalized_instructions,
                input=normalized_input,
                text_format=response_model,
                store=False,
            )

        except APIError as exc:

            raise LLMProviderError(
                "OpenAI structured generation request failed"
            ) from exc

        except ValidationError as exc:

            raise LLMProviderError(
                "OpenAI structured response validation failed"
            ) from exc

        if response.status != "completed":

            raise LLMProviderError(
                "OpenAI did not return a completed response"
            )

        return validate_structured_response(
            response.output_parsed,
            response_model,
        )
