"""API-only settings. Model and tracing keys stay in the agent's config."""

from __future__ import annotations

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

MIN_TOKEN_CHARS = 24


class APISettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="API_", env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # browsers may call the API only from the UI's origin; JSON list in the env var
    cors_origins: list[str] = ["http://localhost:8501"]
    # when set, /ask needs `Authorization: Bearer <token>`. CORS only restrains browsers, so
    # set this on any public deployment (the UI sends it: same variable, both services)
    access_token: SecretStr | None = None
    # per client IP, slowapi syntax; behind a proxy, set FORWARDED_ALLOW_IPS for uvicorn
    rate_limit: str = "10/minute"
    # a local model answers one question in minutes; queueing more only adds latency
    max_concurrent: int = Field(default=2, ge=1, le=32)
    # a question is at most 1,000 characters; anything much bigger is not a question
    max_body_bytes: int = Field(default=4_096, ge=256, le=65_536)
    # total model spend per UTC day, all users together; local models cost $0
    daily_budget_usd: float = Field(default=2.0, gt=0)
    docs: bool = True  # /docs and /openapi.json

    @field_validator("access_token")
    @classmethod
    def _usable_token(cls, token: SecretStr | None) -> SecretStr | None:
        if token is None or not token.get_secret_value().strip():
            return None  # compose passes an empty string when it isn't set
        if len(token.get_secret_value()) < MIN_TOKEN_CHARS:
            raise ValueError(f"API_ACCESS_TOKEN must be at least {MIN_TOKEN_CHARS} characters")
        return token
