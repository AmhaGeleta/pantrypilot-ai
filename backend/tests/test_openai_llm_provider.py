from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from openai import APIError

from pydantic import BaseModel, ValidationError

from backend.domain.product_suitability import (
    ProductSuitability,
)

from backend.integrations.llm.base import (
    LLMProvider,
    LLMProviderError,
)

from backend.integrations.llm.openai import (
    OpenAILLMProvider,
)

from backend.schemas.product_suitability import (
    ProductAssessmentResponse,
    ProductSuitabilityBatchResponse,
)


# ============================================================
# Test response models
# ============================================================


class SampleResponse(BaseModel):

    message: str


class AlternativeResponse(BaseModel):

    value: int


class ExtendedResponse(SampleResponse):

    description: str


# ============================================================
# Fixtures and helpers
# ============================================================


@pytest.fixture
def client():

    return Mock()


@pytest.fixture
def provider(client):

    return OpenAILLMProvider(
        client=client,
        model_name="gpt-6-luna",
    )


@pytest.fixture
def response():

    return SampleResponse(
        message="Product assessment successful"
    )


def make_sdk_response(
    parsed_response,
    *,
    status="completed",
):

    return SimpleNamespace(
        status=status,
        output_parsed=parsed_response,
    )


def make_api_error(
    message="OpenAI service unavailable",
):

    request = httpx.Request(
        method="POST",
        url="https://api.openai.com/v1/responses",
    )

    return APIError(
        message,
        request=request,
        body=None,
    )


@pytest.fixture
def successful_client(
    client,
    response,
):

    client.responses.parse.return_value = (
        make_sdk_response(response)
    )

    return client


def generate_response(provider):

    return provider.generate_structured(
        instructions="Assess the grocery product.",
        input_text="Product: Lactose-free 2% Milk",
        response_model=SampleResponse,
    )


# ============================================================
# Provider initialization
# ============================================================


def test_provider_implements_abstract_interface(
    provider,
):

    assert isinstance(
        provider,
        LLMProvider,
    )

    assert not (
        OpenAILLMProvider.__abstractmethods__
    )


def test_provider_name(provider):

    assert provider.provider_name == "openai"


def test_model_name(provider):

    assert provider.model_name == "gpt-6-luna"


@pytest.mark.parametrize(
    "model_name",
    [
        "gpt-6-luna",
        "gpt-6.1-terra",
        "gpt-6.2-sol",
        "gpt-6.3-astra",
        "custom-test-model",
    ],
)
def test_custom_model_name(
    client,
    model_name,
):

    provider = OpenAILLMProvider(
        client=client,
        model_name=model_name,
    )

    assert provider.model_name == model_name


def test_model_name_normalization(client):

    provider = OpenAILLMProvider(
        client=client,
        model_name="  gpt-6-luna  ",
    )

    assert provider.model_name == "gpt-6-luna"


@pytest.mark.parametrize(
    "model_name",
    [
        "",
        " ",
        "   ",
        "\t",
        "\n",
        " \t\n ",
    ],
)
def test_blank_model_name(
    client,
    model_name,
):

    with pytest.raises(
        ValueError,
        match="Model name cannot be blank",
    ):

        OpenAILLMProvider(
            client=client,
            model_name=model_name,
        )


def test_initialization_does_not_call_api(
    provider,
    client,
):

    client.responses.parse.assert_not_called()


# ============================================================
# Successful structured generation
# ============================================================


def test_generate_structured_response(
    provider,
    successful_client,
):

    result = generate_response(provider)

    assert isinstance(
        result,
        SampleResponse,
    )

    assert result.message == (
        "Product assessment successful"
    )


def test_returns_original_parsed_response(
    provider,
    successful_client,
    response,
):

    result = generate_response(provider)

    assert result is response


def test_sdk_called_once(
    provider,
    successful_client,
):

    generate_response(provider)

    successful_client.responses.parse.assert_called_once()


def test_correct_request_parameters(
    provider,
    successful_client,
):

    generate_response(provider)

    successful_client.responses.parse.assert_called_once_with(
        model="gpt-6-luna",
        instructions="Assess the grocery product.",
        input="Product: Lactose-free 2% Milk",
        text_format=SampleResponse,
        store=False,
    )


def test_request_uses_configured_model(
    successful_client,
):

    provider = OpenAILLMProvider(
        client=successful_client,
        model_name="gpt-6.1-terra",
    )

    generate_response(provider)

    kwargs = (
        successful_client.responses.parse
        .call_args.kwargs
    )

    assert kwargs["model"] == "gpt-6.1-terra"


def test_request_normalizes_instructions(
    provider,
    successful_client,
):

    provider.generate_structured(
        instructions="  Assess the product. \n",
        input_text="Product: Milk",
        response_model=SampleResponse,
    )

    kwargs = (
        successful_client.responses.parse
        .call_args.kwargs
    )

    assert kwargs["instructions"] == (
        "Assess the product."
    )


def test_request_normalizes_input_text(
    provider,
    successful_client,
):

    provider.generate_structured(
        instructions="Assess the product.",
        input_text="  Product: Milk  ",
        response_model=SampleResponse,
    )

    kwargs = (
        successful_client.responses.parse
        .call_args.kwargs
    )

    assert kwargs["input"] == "Product: Milk"


def test_unicode_input_is_preserved(
    provider,
    successful_client,
):

    provider.generate_structured(
        instructions="Assess the product.",
        input_text="Product: Kroger® Milk",
        response_model=SampleResponse,
    )

    kwargs = (
        successful_client.responses.parse
        .call_args.kwargs
    )

    assert kwargs["input"] == (
        "Product: Kroger® Milk"
    )


def test_internal_line_breaks_are_preserved(
    provider,
    successful_client,
):

    input_text = (
        "Ingredient: Milk\n"
        "Product: Lactose-free Milk"
    )

    provider.generate_structured(
        instructions="Assess the product.",
        input_text=input_text,
        response_model=SampleResponse,
    )

    kwargs = (
        successful_client.responses.parse
        .call_args.kwargs
    )

    assert kwargs["input"] == input_text


def test_request_disables_response_storage(
    provider,
    successful_client,
):

    generate_response(provider)

    kwargs = (
        successful_client.responses.parse
        .call_args.kwargs
    )

    assert kwargs["store"] is False


# ============================================================
# Generic response model support
# ============================================================


def test_alternative_response_model(
    provider,
    client,
):

    response = AlternativeResponse(
        value=42
    )

    client.responses.parse.return_value = (
        make_sdk_response(response)
    )

    result = provider.generate_structured(
        instructions="Return a numeric value.",
        input_text="The value is 42.",
        response_model=AlternativeResponse,
    )

    assert isinstance(
        result,
        AlternativeResponse,
    )

    assert result.value == 42

    kwargs = (
        client.responses.parse.call_args.kwargs
    )

    assert kwargs["text_format"] is (
        AlternativeResponse
    )


def test_response_model_subclass_is_accepted(
    provider,
    client,
):

    response = ExtendedResponse(
        message="Successful response",
        description="Additional information",
    )

    client.responses.parse.return_value = (
        make_sdk_response(response)
    )

    result = generate_response(provider)

    assert result is response


def test_product_assessment_response(
    provider,
    client,
):

    response = ProductAssessmentResponse(
        candidate_id=1,
        suitability=ProductSuitability.EXACT_MATCH,
        reason="Product satisfies the requirement.",
    )

    client.responses.parse.return_value = (
        make_sdk_response(response)
    )

    result = provider.generate_structured(
        instructions="Assess the product.",
        input_text="Product: Lactose-free 2% Milk",
        response_model=ProductAssessmentResponse,
    )

    assert isinstance(
        result,
        ProductAssessmentResponse,
    )

    assert result.candidate_id == 1

    assert result.suitability is (
        ProductSuitability.EXACT_MATCH
    )


def test_batch_assessment_response(
    provider,
    client,
):

    response = ProductSuitabilityBatchResponse(
        assessments=[
            ProductAssessmentResponse(
                candidate_id=1,
                suitability=ProductSuitability.EXACT_MATCH,
                reason="Product matches the requirement.",
            ),
            ProductAssessmentResponse(
                candidate_id=2,
                suitability=ProductSuitability.INCOMPATIBLE,
                reason="Different product type.",
            ),
            ProductAssessmentResponse(
                candidate_id=3,
                suitability=ProductSuitability.UNCERTAIN,
                reason="Important information is missing.",
            ),
        ]
    )

    client.responses.parse.return_value = (
        make_sdk_response(response)
    )

    result = provider.generate_structured(
        instructions="Assess all products.",
        input_text="Three candidate products",
        response_model=ProductSuitabilityBatchResponse,
    )

    assert result is response

    assert len(result.assessments) == 3

    assert [
        assessment.candidate_id
        for assessment in result.assessments
    ] == [1, 2, 3]


# ============================================================
# Invalid instructions
# ============================================================


@pytest.mark.parametrize(
    "instructions",
    [
        "",
        "   ",
        "\t",
        "\n",
        None,
        123,
        [],
        {},
        b"Instructions",
    ],
)
def test_invalid_instructions_prevent_api_call(
    provider,
    client,
    instructions,
):

    with pytest.raises(ValueError):

        provider.generate_structured(
            instructions=instructions,
            input_text="Product: Milk",
            response_model=SampleResponse,
        )

    client.responses.parse.assert_not_called()


# ============================================================
# Invalid input text
# ============================================================


@pytest.mark.parametrize(
    "input_text",
    [
        "",
        "   ",
        "\t",
        "\n",
        None,
        123,
        [],
        {},
        b"Milk",
    ],
)
def test_invalid_input_text_prevents_api_call(
    provider,
    client,
    input_text,
):

    with pytest.raises(ValueError):

        provider.generate_structured(
            instructions="Assess the product.",
            input_text=input_text,
            response_model=SampleResponse,
        )

    client.responses.parse.assert_not_called()


# ============================================================
# Invalid response model
# ============================================================


@pytest.mark.parametrize(
    "response_model",
    [
        None,
        BaseModel,
        dict,
        str,
        int,
        [],
        "SampleResponse",
        SampleResponse(message="Hello"),
    ],
)
def test_invalid_response_model_prevents_api_call(
    provider,
    client,
    response_model,
):

    with pytest.raises(ValueError):

        provider.generate_structured(
            instructions="Assess the product.",
            input_text="Product: Milk",
            response_model=response_model,
        )

    client.responses.parse.assert_not_called()


# ============================================================
# Incomplete response handling
# ============================================================


@pytest.mark.parametrize(
    "status",
    [
        "incomplete",
        "failed",
        "cancelled",
        "queued",
        "in_progress",
        None,
    ],
)
def test_non_completed_response_is_rejected(
    provider,
    client,
    response,
    status,
):

    client.responses.parse.return_value = (
        make_sdk_response(
            response,
            status=status,
        )
    )

    with pytest.raises(
        LLMProviderError,
        match="OpenAI did not return a completed response",
    ):

        generate_response(provider)


def test_incomplete_response_without_parsed_output(
    provider,
    client,
):

    client.responses.parse.return_value = (
        make_sdk_response(
            None,
            status="incomplete",
        )
    )

    with pytest.raises(
        LLMProviderError,
        match="OpenAI did not return a completed response",
    ):

        generate_response(provider)


# ============================================================
# Invalid parsed response handling
# ============================================================


def test_completed_response_without_parsed_output(
    provider,
    client,
):

    client.responses.parse.return_value = (
        make_sdk_response(None)
    )

    with pytest.raises(
        LLMProviderError,
        match="LLM response does not match the expected model",
    ):

        generate_response(provider)


@pytest.mark.parametrize(
    "parsed_response",
    [
        "",
        "Plain text response",
        {},
        {"message": "Valid looking dictionary"},
        [],
        123,
        True,
    ],
)
def test_invalid_parsed_response(
    provider,
    client,
    parsed_response,
):

    client.responses.parse.return_value = (
        make_sdk_response(parsed_response)
    )

    with pytest.raises(LLMProviderError):

        generate_response(provider)


def test_wrong_pydantic_response_model(
    provider,
    client,
):

    response = AlternativeResponse(
        value=42
    )

    client.responses.parse.return_value = (
        make_sdk_response(response)
    )

    with pytest.raises(
        LLMProviderError,
        match="LLM response does not match the expected model",
    ):

        generate_response(provider)


# ============================================================
# API error translation
# ============================================================


def test_api_error_is_translated(
    provider,
    client,
):

    original_error = make_api_error()

    client.responses.parse.side_effect = (
        original_error
    )

    with pytest.raises(
        LLMProviderError,
        match="OpenAI structured generation request failed",
    ):

        generate_response(provider)


def test_api_error_preserves_original_cause(
    provider,
    client,
):

    original_error = make_api_error(
        "Temporary API failure"
    )

    client.responses.parse.side_effect = (
        original_error
    )

    with pytest.raises(LLMProviderError) as exc:

        generate_response(provider)

    assert exc.value.__cause__ is original_error


def test_provider_does_not_implement_extra_retries(
    provider,
    client,
):

    client.responses.parse.side_effect = (
        make_api_error(
            "Temporary API failure"
        )
    )

    with pytest.raises(LLMProviderError):

        generate_response(provider)

    client.responses.parse.assert_called_once()


# ============================================================
# Structured parsing errors
# ============================================================


def test_pydantic_validation_error_is_translated(
    provider,
    client,
):

    with pytest.raises(ValidationError) as exc:

        SampleResponse.model_validate(
            {"message": None}
        )

    client.responses.parse.side_effect = (
        exc.value
    )

    with pytest.raises(
        LLMProviderError,
        match="OpenAI structured response validation failed",
    ):

        generate_response(provider)


def test_pydantic_validation_error_preserves_cause(
    provider,
    client,
):

    with pytest.raises(ValidationError) as validation_exc:

        SampleResponse.model_validate({})

    original_error = validation_exc.value

    client.responses.parse.side_effect = (
        original_error
    )

    with pytest.raises(LLMProviderError) as exc:

        generate_response(provider)

    assert exc.value.__cause__ is original_error


def test_parsing_error_does_not_trigger_extra_retry(
    provider,
    client,
):

    with pytest.raises(ValidationError) as exc:

        SampleResponse.model_validate({})

    client.responses.parse.side_effect = (
        exc.value
    )

    with pytest.raises(LLMProviderError):

        generate_response(provider)

    client.responses.parse.assert_called_once()


# ============================================================
# Unexpected error handling
# ============================================================


def test_unexpected_error_propagates(
    provider,
    client,
):

    original_error = RuntimeError(
        "Unexpected programming error"
    )

    client.responses.parse.side_effect = (
        original_error
    )

    with pytest.raises(RuntimeError) as exc:

        generate_response(provider)

    assert exc.value is original_error


def test_unexpected_error_is_not_retried(
    provider,
    client,
):

    client.responses.parse.side_effect = (
        RuntimeError("Unexpected error")
    )

    with pytest.raises(RuntimeError):

        generate_response(provider)

    client.responses.parse.assert_called_once()


# ============================================================
# Complete provider workflow
# ============================================================


def test_complete_product_suitability_generation(
    provider,
    client,
):

    expected_response = (
        ProductSuitabilityBatchResponse(
            assessments=[
                ProductAssessmentResponse(
                    candidate_id=1,
                    suitability=(
                        ProductSuitability.EXACT_MATCH
                    ),
                    reason="Explicitly lactose-free 2% milk.",
                ),
                ProductAssessmentResponse(
                    candidate_id=2,
                    suitability=(
                        ProductSuitability.UNCERTAIN
                    ),
                    reason="Fat percentage is unspecified.",
                ),
                ProductAssessmentResponse(
                    candidate_id=3,
                    suitability=(
                        ProductSuitability.INCOMPATIBLE
                    ),
                    reason="Product is coffee creamer.",
                ),
            ]
        )
    )

    client.responses.parse.return_value = (
        make_sdk_response(
            expected_response
        )
    )

    instructions = (
        "  Assess every grocery product.  "
    )

    input_text = (
        "  Ingredient: Lactose-free 2% Milk\n"
        "Candidate 1: Lactose-free 2% Milk\n"
        "Candidate 2: Lactose-free Vitamin D Milk\n"
        "Candidate 3: Coffee Creamer  "
    )

    result = provider.generate_structured(
        instructions=instructions,
        input_text=input_text,
        response_model=ProductSuitabilityBatchResponse,
    )

    assert result is expected_response

    assert len(result.assessments) == 3

    client.responses.parse.assert_called_once_with(
        model="gpt-6-luna",
        instructions=instructions.strip(),
        input=input_text.strip(),
        text_format=ProductSuitabilityBatchResponse,
        store=False,
    )

    assert [
        assessment.suitability
        for assessment in result.assessments
    ] == [
        ProductSuitability.EXACT_MATCH,
        ProductSuitability.UNCERTAIN,
        ProductSuitability.INCOMPATIBLE,
    ]