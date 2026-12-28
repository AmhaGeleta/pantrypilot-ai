import pytest

from pydantic import SecretStr, ValidationError

from backend.integrations.llm.config import (
    OpenAILLMSettings,
)


# ============================================================
# Test environment isolation
# ============================================================


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):

    environment_variables = (
        "OPENAI_API_KEY",
        "OPENAI_LLM_MODEL",
        "OPENAI_LLM_TIMEOUT_SECONDS",
        "OPENAI_LLM_MAX_RETRIES",
    )

    for variable in environment_variables:

        monkeypatch.delenv(
            variable,
            raising=False,
        )

    monkeypatch.setenv(
        "OPENAI_API_KEY",
        "test-api-key",
    )


# ============================================================
# Default configuration
# ============================================================


def test_default_model():

    settings = OpenAILLMSettings(
        _env_file=None,
    )

    assert settings.model_name == "gpt-6-luna"


def test_default_timeout():

    settings = OpenAILLMSettings(
        _env_file=None,
    )

    assert settings.timeout_seconds == 30.0


def test_default_max_retries():

    settings = OpenAILLMSettings(
        _env_file=None,
    )

    assert settings.max_retries == 2


def test_timeout_is_float():

    settings = OpenAILLMSettings(
        _env_file=None,
    )

    assert isinstance(
        settings.timeout_seconds,
        float,
    )


def test_max_retries_is_integer():

    settings = OpenAILLMSettings(
        _env_file=None,
    )

    assert type(settings.max_retries) is int


# ============================================================
# API key validation
# ============================================================


def test_api_key_loaded_from_environment(
    monkeypatch,
):

    monkeypatch.setenv(
        "OPENAI_API_KEY",
        "custom-test-key",
    )

    settings = OpenAILLMSettings(
        _env_file=None,
    )

    assert (
        settings.api_key.get_secret_value()
        == "custom-test-key"
    )


def test_api_key_is_secret_string():

    settings = OpenAILLMSettings(
        _env_file=None,
    )

    assert isinstance(
        settings.api_key,
        SecretStr,
    )


def test_api_key_is_masked():

    settings = OpenAILLMSettings(
        _env_file=None,
    )

    assert "test-api-key" not in str(
        settings.api_key
    )

    assert "test-api-key" not in repr(
        settings
    )


def test_missing_api_key(monkeypatch):

    monkeypatch.delenv(
        "OPENAI_API_KEY",
        raising=False,
    )

    with pytest.raises(ValidationError):

        OpenAILLMSettings(
            _env_file=None,
        )


def test_empty_api_key(monkeypatch):

    monkeypatch.setenv(
        "OPENAI_API_KEY",
        "",
    )

    with pytest.raises(ValidationError):

        OpenAILLMSettings(
            _env_file=None,
        )


# ============================================================
# Model configuration
# ============================================================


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
    monkeypatch,
    model_name,
):

    monkeypatch.setenv(
        "OPENAI_LLM_MODEL",
        model_name,
    )

    settings = OpenAILLMSettings(
        _env_file=None,
    )

    assert settings.model_name == model_name


def test_empty_model_name(monkeypatch):

    monkeypatch.setenv(
        "OPENAI_LLM_MODEL",
        "",
    )

    with pytest.raises(ValidationError):

        OpenAILLMSettings(
            _env_file=None,
        )


def test_embedding_model_does_not_override_llm_model(
    monkeypatch,
):

    monkeypatch.setenv(
        "OPENAI_EMBEDDING_MODEL",
        "text-embedding-3-small",
    )

    settings = OpenAILLMSettings(
        _env_file=None,
    )

    assert settings.model_name == "gpt-6-luna"


# ============================================================
# Timeout validation
# ============================================================


@pytest.mark.parametrize(
    "timeout",
    [
        0.1,
        0.5,
        1.0,
        10.0,
        15.0,
        30.0,
        60.0,
        90.0,
        120.0,
    ],
)
def test_valid_timeout(
    monkeypatch,
    timeout,
):

    monkeypatch.setenv(
        "OPENAI_LLM_TIMEOUT_SECONDS",
        str(timeout),
    )

    settings = OpenAILLMSettings(
        _env_file=None,
    )

    assert settings.timeout_seconds == (
        pytest.approx(timeout)
    )


@pytest.mark.parametrize(
    "timeout",
    [
        "0",
        "-1",
        "-0.5",
        "120.1",
        "121",
        "1000",
        "NaN",
        "Infinity",
        "-Infinity",
        "invalid",
        "",
    ],
)
def test_invalid_timeout(
    monkeypatch,
    timeout,
):

    monkeypatch.setenv(
        "OPENAI_LLM_TIMEOUT_SECONDS",
        timeout,
    )

    with pytest.raises(ValidationError):

        OpenAILLMSettings(
            _env_file=None,
        )


# ============================================================
# Retry validation
# ============================================================


@pytest.mark.parametrize(
    "max_retries",
    [
        0,
        1,
        2,
        3,
        4,
        5,
    ],
)
def test_valid_max_retries(
    monkeypatch,
    max_retries,
):

    monkeypatch.setenv(
        "OPENAI_LLM_MAX_RETRIES",
        str(max_retries),
    )

    settings = OpenAILLMSettings(
        _env_file=None,
    )

    assert settings.max_retries == max_retries


@pytest.mark.parametrize(
    "max_retries",
    [
        "-1",
        "-10",
        "6",
        "100",
        "1.5",
        "NaN",
        "Infinity",
        "-Infinity",
        "invalid",
        "",
    ],
)
def test_invalid_max_retries(
    monkeypatch,
    max_retries,
):

    monkeypatch.setenv(
        "OPENAI_LLM_MAX_RETRIES",
        max_retries,
    )

    with pytest.raises(ValidationError):

        OpenAILLMSettings(
            _env_file=None,
        )


# ============================================================
# Combined configuration
# ============================================================


def test_custom_configuration(monkeypatch):

    monkeypatch.setenv(
        "OPENAI_API_KEY",
        "custom-test-key",
    )

    monkeypatch.setenv(
        "OPENAI_LLM_MODEL",
        "gpt-6.1-terra",
    )

    monkeypatch.setenv(
        "OPENAI_LLM_TIMEOUT_SECONDS",
        "60",
    )

    monkeypatch.setenv(
        "OPENAI_LLM_MAX_RETRIES",
        "3",
    )

    settings = OpenAILLMSettings(
        _env_file=None,
    )

    assert (
        settings.api_key.get_secret_value()
        == "custom-test-key"
    )

    assert settings.model_name == "gpt-6.1-terra"

    assert settings.timeout_seconds == 60.0

    assert settings.max_retries == 3


# ============================================================
# Environment file configuration
# ============================================================


def test_load_settings_from_env_file(
    monkeypatch,
    tmp_path,
):

    monkeypatch.delenv(
        "OPENAI_API_KEY",
        raising=False,
    )

    env_file = tmp_path / ".env"

    env_file.write_text(
        "OPENAI_API_KEY=file-test-key\n"
        "OPENAI_LLM_MODEL=gpt-6.1-terra\n"
        "OPENAI_LLM_TIMEOUT_SECONDS=45\n"
        "OPENAI_LLM_MAX_RETRIES=4\n",
        encoding="utf-8",
    )

    settings = OpenAILLMSettings(
        _env_file=env_file,
    )

    assert (
        settings.api_key.get_secret_value()
        == "file-test-key"
    )

    assert settings.model_name == "gpt-6.1-terra"

    assert settings.timeout_seconds == 45.0

    assert settings.max_retries == 4


def test_default_env_file_loading(
    monkeypatch,
    tmp_path,
):

    monkeypatch.delenv(
        "OPENAI_API_KEY",
        raising=False,
    )

    monkeypatch.chdir(tmp_path)

    env_file = tmp_path / ".env"

    env_file.write_text(
        "OPENAI_API_KEY=local-test-key\n"
        "OPENAI_LLM_MODEL=gpt-6-luna\n",
        encoding="utf-8",
    )

    settings = OpenAILLMSettings()

    assert (
        settings.api_key.get_secret_value()
        == "local-test-key"
    )

    assert settings.model_name == "gpt-6-luna"


def test_unrelated_env_file_values_are_ignored(
    tmp_path,
):

    env_file = tmp_path / ".env"

    env_file.write_text(
        "DATABASE_URL=sqlite:///test.db\n"
        "KROGER_CLIENT_ID=test-client\n"
        "OPENAI_EMBEDDING_MODEL=text-embedding-3-small\n"
        "UNRELATED_SETTING=example\n",
        encoding="utf-8",
    )

    settings = OpenAILLMSettings(
        _env_file=env_file,
    )

    assert settings.model_name == "gpt-6-luna"

    assert settings.timeout_seconds == 30.0

    assert settings.max_retries == 2


def test_environment_overrides_env_file(
    monkeypatch,
    tmp_path,
):

    env_file = tmp_path / ".env"

    env_file.write_text(
        "OPENAI_API_KEY=file-test-key\n"
        "OPENAI_LLM_MODEL=gpt-6.1-terra\n"
        "OPENAI_LLM_TIMEOUT_SECONDS=60\n"
        "OPENAI_LLM_MAX_RETRIES=5\n",
        encoding="utf-8",
    )

    monkeypatch.setenv(
        "OPENAI_API_KEY",
        "environment-test-key",
    )

    monkeypatch.setenv(
        "OPENAI_LLM_MODEL",
        "gpt-6-luna",
    )

    monkeypatch.setenv(
        "OPENAI_LLM_TIMEOUT_SECONDS",
        "20",
    )

    monkeypatch.setenv(
        "OPENAI_LLM_MAX_RETRIES",
        "1",
    )

    settings = OpenAILLMSettings(
        _env_file=env_file,
    )

    assert (
        settings.api_key.get_secret_value()
        == "environment-test-key"
    )

    assert settings.model_name == "gpt-6-luna"

    assert settings.timeout_seconds == 20.0

    assert settings.max_retries == 1


def test_missing_env_file(tmp_path):

    missing_file = (
        tmp_path / "nonexistent.env"
    )

    settings = OpenAILLMSettings(
        _env_file=missing_file,
    )

    assert settings.model_name == "gpt-6-luna"

    assert settings.timeout_seconds == 30.0

    assert settings.max_retries == 2


def test_env_file_loading_can_be_disabled(
    monkeypatch,
    tmp_path,
):

    monkeypatch.chdir(tmp_path)

    env_file = tmp_path / ".env"

    env_file.write_text(
        "OPENAI_LLM_MODEL=gpt-6.1-terra\n",
        encoding="utf-8",
    )

    settings = OpenAILLMSettings(
        _env_file=None,
    )

    assert settings.model_name == "gpt-6-luna"