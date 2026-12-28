from pydantic import Field, SecretStr

from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)


class OpenAILLMSettings(BaseSettings):

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )

    api_key: SecretStr = Field(
        validation_alias="OPENAI_API_KEY",
        min_length=1,
    )

    model_name: str = Field(
        default="gpt-6-luna",
        validation_alias="OPENAI_LLM_MODEL",
        min_length=1,
    )

    timeout_seconds: float = Field(
        default=30.0,
        validation_alias="OPENAI_LLM_TIMEOUT_SECONDS",
        gt=0,
        le=120,
        allow_inf_nan=False,
    )

    max_retries: int = Field(
        default=2,
        validation_alias="OPENAI_LLM_MAX_RETRIES",
        ge=0,
        le=5,
    )