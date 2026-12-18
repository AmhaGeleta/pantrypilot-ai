from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_ROOT = Path(__file__).resolve().parents[4]


class KrogerSettings(BaseSettings):

    client_id: str = Field(
        min_length=1,
    )

    client_secret: SecretStr = Field(
        min_length=1,
    )

    base_url: str

    timeout_seconds: float = Field(
        default=15.0,
        gt=0,
    )

    model_config = SettingsConfigDict(
        env_prefix="KROGER_",
        env_file=BACKEND_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )