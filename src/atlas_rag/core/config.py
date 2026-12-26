"""Application configuration managed via pydantic-settings."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed runtime configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application
    app_name: str = "atlas-rag"
    app_env: Literal["development", "staging", "production", "test"] = "development"
    log_level: str = "INFO"
    enable_background_scheduler: bool = True

    # Security / JWT
    jwt_secret_key: SecretStr = Field(default=SecretStr("dev-insecure-change-me-in-production"))
    jwt_public_key: SecretStr | None = None
    jwt_algorithm: str = "HS256"
    jwt_user_claim: str = "sub"
    jwt_audience: str | None = None
    jwt_issuer: str | None = None

    # Database
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/atlas_rag"

    # Amazon S3
    aws_region: str = "us-east-1"
    s3_bucket_name: str = "atlas-rag-sessions-dev"
    s3_endpoint_url: str | None = None
    s3_presigned_url_ttl_seconds: int = Field(default=60, ge=10, le=300)

    # Pinecone
    pinecone_api_key: SecretStr = Field(default=SecretStr(""))
    pinecone_index_name: str = "atlas-rag-embeddings"
    pinecone_verify_timeout_seconds: float = Field(default=10.0, gt=0.0, le=60.0)

    # Embedding & LLM
    llm_api_key: SecretStr = Field(default=SecretStr(""))
    llm_base_url: str = "https://api.openai.com/v1"
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int = Field(default=1536, ge=1)
    llm_model: str = "gpt-4o-mini"

    # Session & Cleanup
    session_ttl_minutes: int = Field(default=30, ge=1, le=1440)
    cleanup_interval_seconds: int = Field(default=120, ge=5, le=3600)
    cleanup_lease_seconds: int = Field(default=300, ge=30, le=3600)
    cleanup_max_attempts: int = Field(default=5, ge=1, le=20)
    max_upload_size_mb: int = Field(default=25, ge=1, le=500)
    max_docs_per_session: int = Field(default=20, ge=1, le=500)
    chunk_size_chars: int = Field(default=1000, ge=100, le=16000)
    chunk_overlap_chars: int = Field(default=200, ge=0, le=8000)

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        normalized = value.upper()
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if normalized not in allowed:
            raise ValueError(f"log_level must be one of {sorted(allowed)}")
        return normalized

    @field_validator("s3_endpoint_url", "jwt_audience", "jwt_issuer", mode="before")
    @classmethod
    def empty_str_to_none(cls, value: object) -> object:
        if isinstance(value, str) and value.strip() == "":
            return None
        return value

    @model_validator(mode="after")
    def validate_chunking_bounds(self) -> "Settings":
        if self.chunk_overlap_chars >= self.chunk_size_chars:
            raise ValueError("chunk_overlap_chars must be smaller than chunk_size_chars")
        return self

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
