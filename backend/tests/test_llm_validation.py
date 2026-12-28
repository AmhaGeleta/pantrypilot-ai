from dataclasses import dataclass

import pytest

from pydantic import BaseModel

from backend.integrations.llm.base import (
    LLMProvider,
    LLMProviderError,
)

from backend.integrations.llm.validation import (
    validate_llm_text_input,
    validate_response_model,
    validate_structured_response,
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


@dataclass
class PlainResponse:

    message: str


# ============================================================
# LLMProvider abstract interface
# ============================================================


def test_llm_provider_abstract_methods():

    assert LLMProvider.__abstractmethods__ == {
        "generate_structured",
        "provider_name",
        "model_name",
    }


def test_abstract_provider_cannot_be_instantiated():

    with pytest.raises(TypeError):

        LLMProvider()


def test_llm_provider_error_inherits_exception():

    assert issubclass(
        LLMProviderError,
        Exception,
    )


def test_llm_provider_error_preserves_message():

    error = LLMProviderError(
        "LLM service unavailable"
    )

    assert str(error) == "LLM service unavailable"


def test_llm_provider_error_can_be_raised():

    with pytest.raises(
        LLMProviderError,
        match="LLM request failed",
    ):

        raise LLMProviderError(
            "LLM request failed"
        )


# ============================================================
# validate_llm_text_input
# ============================================================


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Assess product compatibility",
            "Assess product compatibility",
        ),
        (
            "  Assess product compatibility  ",
            "Assess product compatibility",
        ),
        (
            "\tAssess product compatibility\n",
            "Assess product compatibility",
        ),
        (
            "   Milk   ",
            "Milk",
        ),
        (
            "Kroger® Milk",
            "Kroger® Milk",
        ),
        (
            "Crème fraîche",
            "Crème fraîche",
        ),
        (
            "乳製品",
            "乳製品",
        ),
        (
            "ሽሮ",
            "ሽሮ",
        ),
    ],
)
def test_validate_llm_text_input(
    text,
    expected,
):

    result = validate_llm_text_input(
        text,
        "Input text",
    )

    assert result == expected


@pytest.mark.parametrize(
    "field_name",
    [
        "Instructions",
        "Input text",
    ],
)
def test_valid_text_for_different_fields(
    field_name,
):

    result = validate_llm_text_input(
        "Product information",
        field_name,
    )

    assert result == "Product information"


def test_preserves_internal_whitespace():

    text = "Product   name"

    result = validate_llm_text_input(
        text,
        "Input text",
    )

    assert result == text


def test_preserves_internal_line_breaks():

    text = (
        "Required ingredient: Milk\n"
        "Product: Kroger Milk"
    )

    result = validate_llm_text_input(
        text,
        "Input text",
    )

    assert result == text


def test_original_text_is_not_modified():

    text = "  Product information  "

    result = validate_llm_text_input(
        text,
        "Input text",
    )

    assert text == "  Product information  "

    assert result == "Product information"


@pytest.mark.parametrize(
    "text",
    [
        "",
        " ",
        "   ",
        "\t",
        "\n",
        "\r\n",
        " \t\n ",
        "\u00a0",
    ],
)
def test_blank_text_is_rejected(text):

    with pytest.raises(
        ValueError,
        match="Instructions cannot be blank",
    ):

        validate_llm_text_input(
            text,
            "Instructions",
        )


@pytest.mark.parametrize(
    "text",
    [
        None,
        123,
        1.5,
        True,
        False,
        [],
        ["Milk"],
        {},
        {"product": "Milk"},
        (),
        ("Milk",),
        b"Milk",
        bytearray(b"Milk"),
    ],
)
def test_non_string_input_is_rejected(text):

    with pytest.raises(
        ValueError,
        match="Input text must be a string",
    ):

        validate_llm_text_input(
            text,
            "Input text",
        )


@pytest.mark.parametrize(
    "field_name",
    [
        "Instructions",
        "Input text",
        "Product information",
    ],
)
def test_blank_error_preserves_field_name(
    field_name,
):

    with pytest.raises(
        ValueError,
        match=f"{field_name} cannot be blank",
    ):

        validate_llm_text_input(
            "   ",
            field_name,
        )


@pytest.mark.parametrize(
    "field_name",
    [
        "Instructions",
        "Input text",
    ],
)
def test_type_error_preserves_field_name(
    field_name,
):

    with pytest.raises(
        ValueError,
        match=f"{field_name} must be a string",
    ):

        validate_llm_text_input(
            None,
            field_name,
        )


# ============================================================
# validate_response_model
# ============================================================


@pytest.mark.parametrize(
    "response_model",
    [
        SampleResponse,
        AlternativeResponse,
        ExtendedResponse,
    ],
)
def test_valid_pydantic_response_model(
    response_model,
):

    result = validate_response_model(
        response_model
    )

    assert result is None


def test_base_model_itself_is_rejected():

    with pytest.raises(
        ValueError,
        match="Response model must be a Pydantic model subclass",
    ):

        validate_response_model(BaseModel)


@pytest.mark.parametrize(
    "response_model",
    [
        str,
        int,
        float,
        bool,
        list,
        tuple,
        set,
        dict,
        object,
        PlainResponse,
    ],
)
def test_non_pydantic_classes_are_rejected(
    response_model,
):

    with pytest.raises(
        ValueError,
        match="Response model must be a Pydantic model subclass",
    ):

        validate_response_model(
            response_model
        )


@pytest.mark.parametrize(
    "response_model",
    [
        None,
        "SampleResponse",
        123,
        [],
        {},
        True,
        SampleResponse(message="Hello"),
        PlainResponse(message="Hello"),
    ],
)
def test_non_class_response_models_are_rejected(
    response_model,
):

    with pytest.raises(
        ValueError,
        match="Response model must be a Pydantic model subclass",
    ):

        validate_response_model(
            response_model
        )


# ============================================================
# validate_structured_response
# ============================================================


def test_valid_structured_response():

    response = SampleResponse(
        message="Product assessment successful"
    )

    result = validate_structured_response(
        response,
        SampleResponse,
    )

    assert isinstance(
        result,
        SampleResponse,
    )

    assert result.message == (
        "Product assessment successful"
    )


def test_preserves_original_response_object():

    response = SampleResponse(
        message="Valid response"
    )

    result = validate_structured_response(
        response,
        SampleResponse,
    )

    assert result is response


def test_supports_different_response_model():

    response = AlternativeResponse(
        value=42
    )

    result = validate_structured_response(
        response,
        AlternativeResponse,
    )

    assert isinstance(
        result,
        AlternativeResponse,
    )

    assert result.value == 42


def test_accepts_response_model_subclass():

    response = ExtendedResponse(
        message="Valid response",
        description="Additional information",
    )

    result = validate_structured_response(
        response,
        SampleResponse,
    )

    assert result is response


def test_accepts_exact_extended_response_model():

    response = ExtendedResponse(
        message="Valid response",
        description="Additional information",
    )

    result = validate_structured_response(
        response,
        ExtendedResponse,
    )

    assert result is response


@pytest.mark.parametrize(
    "response",
    [
        None,
        "",
        "Plain text response",
        123,
        1.5,
        True,
        [],
        {},
        {"message": "Valid looking dictionary"},
        b"Response",
        SampleResponse,
        PlainResponse(message="Hello"),
    ],
)
def test_invalid_structured_response_type(
    response,
):

    with pytest.raises(
        LLMProviderError,
        match="LLM response does not match the expected model",
    ):

        validate_structured_response(
            response,
            SampleResponse,
        )


def test_unrelated_pydantic_model_is_rejected():

    response = AlternativeResponse(
        value=42
    )

    with pytest.raises(
        LLMProviderError,
        match="LLM response does not match the expected model",
    ):

        validate_structured_response(
            response,
            SampleResponse,
        )


def test_parent_model_does_not_satisfy_subclass():

    response = SampleResponse(
        message="Hello"
    )

    with pytest.raises(LLMProviderError):

        validate_structured_response(
            response,
            ExtendedResponse,
        )


@pytest.mark.parametrize(
    "response_model",
    [
        None,
        dict,
        str,
        BaseModel,
        "SampleResponse",
    ],
)
def test_invalid_expected_response_model(
    response_model,
):

    response = SampleResponse(
        message="Hello"
    )

    with pytest.raises(
        ValueError,
        match="Response model must be a Pydantic model subclass",
    ):

        validate_structured_response(
            response,
            response_model,
        )


# ============================================================
# Complete validation workflow
# ============================================================


def test_complete_validation_workflow():

    instructions = validate_llm_text_input(
        "  Assess the product  ",
        "Instructions",
    )

    input_text = validate_llm_text_input(
        "  Product: Milk  ",
        "Input text",
    )

    validate_response_model(
        SampleResponse
    )

    generated_response = SampleResponse(
        message="Product assessment successful"
    )

    validated_response = validate_structured_response(
        generated_response,
        SampleResponse,
    )

    assert instructions == "Assess the product"

    assert input_text == "Product: Milk"

    assert validated_response is generated_response


def test_local_input_errors_are_not_provider_errors():

    with pytest.raises(ValueError) as exc:

        validate_llm_text_input(
            "",
            "Instructions",
        )

    assert not isinstance(
        exc.value,
        LLMProviderError,
    )


def test_invalid_provider_output_is_provider_error():

    with pytest.raises(LLMProviderError):

        validate_structured_response(
            None,
            SampleResponse,
        )