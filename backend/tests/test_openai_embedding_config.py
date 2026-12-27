import pytest

from pydantic import SecretStr, ValidationError

from backend.integrations.embeddings.config import (
    OpenAIEmbeddingSettings,
)


# ==================================================
# TEST FIXTURES
# ==================================================


@pytest.fixture(autouse=True)
def isolate_environment(monkeypatch):

    variables = [
        "OPENAI_API_KEY",
        "OPENAI_EMBEDDING_MODEL",
        "OPENAI_EMBEDDING_TIMEOUT_SECONDS",
        "OPENAI_EMBEDDING_MAX_RETRIES",
    ]

    for variable in variables:
        monkeypatch.delenv(
            variable,
            raising=False,
        )


@pytest.fixture
def configured_api_key(monkeypatch):

    monkeypatch.setenv(
        "OPENAI_API_KEY",
        "test-api-key",
    )


# ==================================================
# DEFAULT CONFIGURATION
# ==================================================


def test_default_model(configured_api_key):

    settings = OpenAIEmbeddingSettings(
        _env_file=None,
    )

    assert (
        settings.model_name
        == "text-embedding-3-small"
    )


def test_default_timeout(configured_api_key):

    settings = OpenAIEmbeddingSettings(
        _env_file=None,
    )

    assert settings.timeout_seconds == 15.0


def test_default_max_retries(configured_api_key):

    settings = OpenAIEmbeddingSettings(
        _env_file=None,
    )

    assert settings.max_retries == 2


# ==================================================
# API KEY CONFIGURATION
# ==================================================


def test_api_key_loaded_from_environment(
    configured_api_key,
):

    settings = OpenAIEmbeddingSettings(
        _env_file=None,
    )

    assert (
        settings.api_key.get_secret_value()
        == "test-api-key"
    )


def test_api_key_is_secret_string(
    configured_api_key,
):

    settings = OpenAIEmbeddingSettings(
        _env_file=None,
    )

    assert isinstance(
        settings.api_key,
        SecretStr,
    )


def test_api_key_is_masked(
    configured_api_key,
):

    settings = OpenAIEmbeddingSettings(
        _env_file=None,
    )

    assert "test-api-key" not in str(
        settings.api_key
    )

    assert "test-api-key" not in repr(
        settings
    )


def test_missing_api_key():

    with pytest.raises(ValidationError):
        OpenAIEmbeddingSettings(
            _env_file=None,
        )


def test_empty_api_key(monkeypatch):

    monkeypatch.setenv(
        "OPENAI_API_KEY",
        "",
    )

    with pytest.raises(ValidationError):
        OpenAIEmbeddingSettings(
            _env_file=None,
        )


# ==================================================
# MODEL CONFIGURATION
# ==================================================


@pytest.mark.parametrize(
    "model_name",
    [
        "text-embedding-3-small",
        "text-embedding-3-large",
        "custom-embedding-model",
    ],
)
def test_custom_model_name(
    monkeypatch,
    configured_api_key,
    model_name,
):

    monkeypatch.setenv(
        "OPENAI_EMBEDDING_MODEL",
        model_name,
    )

    settings = OpenAIEmbeddingSettings(
        _env_file=None,
    )

    assert settings.model_name == model_name


def test_empty_model_name(
    monkeypatch,
    configured_api_key,
):

    monkeypatch.setenv(
        "OPENAI_EMBEDDING_MODEL",
        "",
    )

    with pytest.raises(ValidationError):
        OpenAIEmbeddingSettings(
            _env_file=None,
        )


# ==================================================
# TIMEOUT CONFIGURATION
# ==================================================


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
        120.0,
    ],
)
def test_valid_timeout(
    monkeypatch,
    configured_api_key,
    timeout,
):

    monkeypatch.setenv(
        "OPENAI_EMBEDDING_TIMEOUT_SECONDS",
        str(timeout),
    )

    settings = OpenAIEmbeddingSettings(
        _env_file=None,
    )

    assert settings.timeout_seconds == timeout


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
    configured_api_key,
    timeout,
):

    monkeypatch.setenv(
        "OPENAI_EMBEDDING_TIMEOUT_SECONDS",
        timeout,
    )

    with pytest.raises(ValidationError):
        OpenAIEmbeddingSettings(
            _env_file=None,
        )


def test_timeout_is_float(
    configured_api_key,
):

    settings = OpenAIEmbeddingSettings(
        _env_file=None,
    )

    assert isinstance(
        settings.timeout_seconds,
        float,
    )


# ==================================================
# RETRY CONFIGURATION
# ==================================================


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
    configured_api_key,
    max_retries,
):

    monkeypatch.setenv(
        "OPENAI_EMBEDDING_MAX_RETRIES",
        str(max_retries),
    )

    settings = OpenAIEmbeddingSettings(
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
        "invalid",
        "",
    ],
)
def test_invalid_max_retries(
    monkeypatch,
    configured_api_key,
    max_retries,
):

    monkeypatch.setenv(
        "OPENAI_EMBEDDING_MAX_RETRIES",
        max_retries,
    )

    with pytest.raises(ValidationError):
        OpenAIEmbeddingSettings(
            _env_file=None,
        )


def test_max_retries_is_integer(
    configured_api_key,
):

    settings = OpenAIEmbeddingSettings(
        _env_file=None,
    )

    assert isinstance(
        settings.max_retries,
        int,
    )


# ==================================================
# COMPLETE CUSTOM CONFIGURATION
# ==================================================


def test_custom_configuration(
    monkeypatch,
):

    monkeypatch.setenv(
        "OPENAI_API_KEY",
        "custom-test-key",
    )

    monkeypatch.setenv(
        "OPENAI_EMBEDDING_MODEL",
        "text-embedding-3-large",
    )

    monkeypatch.setenv(
        "OPENAI_EMBEDDING_TIMEOUT_SECONDS",
        "30",
    )

    monkeypatch.setenv(
        "OPENAI_EMBEDDING_MAX_RETRIES",
        "3",
    )

    settings = OpenAIEmbeddingSettings(
        _env_file=None,
    )

    assert (
        settings.api_key.get_secret_value()
        == "custom-test-key"
    )

    assert (
        settings.model_name
        == "text-embedding-3-large"
    )

    assert settings.timeout_seconds == 30.0

    assert settings.max_retries == 3


# ==================================================
# DOTENV CONFIGURATION
# ==================================================


def test_load_settings_from_env_file(tmp_path):

    env_file = tmp_path / ".env"

    env_file.write_text(
        "OPENAI_API_KEY=dotenv-test-key\n"
        "OPENAI_EMBEDDING_MODEL=text-embedding-3-large\n"
        "OPENAI_EMBEDDING_TIMEOUT_SECONDS=45\n"
        "OPENAI_EMBEDDING_MAX_RETRIES=4\n",
        encoding="utf-8",
    )

    settings = OpenAIEmbeddingSettings(
        _env_file=env_file,
    )

    assert (
        settings.api_key.get_secret_value()
        == "dotenv-test-key"
    )

    assert (
        settings.model_name
        == "text-embedding-3-large"
    )

    assert settings.timeout_seconds == 45.0

    assert settings.max_retries == 4


def test_unrelated_env_file_values_are_ignored(
    tmp_path,
):

    env_file = tmp_path / ".env"

    env_file.write_text(
        "OPENAI_API_KEY=dotenv-test-key\n"
        "DATABASE_URL=example-database-url\n"
        "KROGER_CLIENT_ID=example-client-id\n"
        "KROGER_CLIENT_SECRET=example-secret\n",
        encoding="utf-8",
    )

    settings = OpenAIEmbeddingSettings(
        _env_file=env_file,
    )

    assert (
        settings.api_key.get_secret_value()
        == "dotenv-test-key"
    )

    assert (
        settings.model_name
        == "text-embedding-3-small"
    )


def test_environment_overrides_env_file(
    tmp_path,
    monkeypatch,
):

    env_file = tmp_path / ".env"

    env_file.write_text(
        "OPENAI_API_KEY=dotenv-key\n"
        "OPENAI_EMBEDDING_MODEL=text-embedding-3-small\n"
        "OPENAI_EMBEDDING_TIMEOUT_SECONDS=15\n"
        "OPENAI_EMBEDDING_MAX_RETRIES=2\n",
        encoding="utf-8",
    )

    monkeypatch.setenv(
        "OPENAI_API_KEY",
        "environment-key",
    )

    monkeypatch.setenv(
        "OPENAI_EMBEDDING_MODEL",
        "text-embedding-3-large",
    )

    monkeypatch.setenv(
        "OPENAI_EMBEDDING_TIMEOUT_SECONDS",
        "30",
    )

    monkeypatch.setenv(
        "OPENAI_EMBEDDING_MAX_RETRIES",
        "4",
    )

    settings = OpenAIEmbeddingSettings(
        _env_file=env_file,
    )

    assert (
        settings.api_key.get_secret_value()
        == "environment-key"
    )

    assert (
        settings.model_name
        == "text-embedding-3-large"
    )

    assert settings.timeout_seconds == 30.0

    assert settings.max_retries == 4


def test_missing_env_file(configured_api_key, tmp_path):

    settings = OpenAIEmbeddingSettings(
        _env_file=tmp_path / "missing.env",
    )

    assert (
        settings.api_key.get_secret_value()
        == "test-api-key"
    )