from pydantic import Field, SecretStr

from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
)

class OpenAIEmbeddingSettings(BaseSettings):

    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )

    api_key: SecretStr = Field(
        validation_alias="OPENAI_API_KEY",
        min_length=1,
    )

    model_name: str = Field(
        default="text-embedding-3-small",
        validation_alias="OPENAI_EMBEDDING_MODEL",
        min_length=1,
    )

    timeout_seconds: float = Field(
        default=15.0,
        gt=0,
        le=120,
        allow_inf_nan=False,
        validation_alias="OPENAI_EMBEDDING_TIMEOUT_SECONDS",
    )

    max_retries: int = Field(
        default=2,
        ge=0,
        le=5,
        validation_alias="OPENAI_EMBEDDING_MAX_RETRIES",
    )