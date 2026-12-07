import os
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        env_ignore_empty=True,
        extra="ignore",
    )

    ww_data: Path = Path("data")
    hf_home: Path | None = None
    qdrant_url: str | None = None
    qdrant_local: bool = False
    qdrant_api_key: SecretStr | None = None
    qdrant_collection: str = "wastewise"
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    clip_model: str = "google/siglip-base-patch16-224"
    clip_revision: str = "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"
    clip_top_k: int = Field(default=3, ge=1, le=9)
    reranker_model: str | None = None
    gemini_api_key: SecretStr | None = None
    gemini_model: str = "gemini-2.5-flash"
    answer_use_gemini: bool = False
    max_image_bytes: int = Field(default=10 * 1024 * 1024, ge=1024, le=50 * 1024 * 1024)
    gemini_max_attempts: int = Field(default=3, ge=1, le=5)

    @field_validator("cors_origins")
    @classmethod
    def validate_cors_origins(cls, value: str) -> str:
        origins = [origin.strip().rstrip("/") for origin in value.split(",") if origin.strip()]
        for origin in origins:
            parsed = urlsplit(origin)
            if (
                "*" in origin
                or parsed.scheme not in {"http", "https"}
                or not parsed.hostname
                or parsed.path
                or parsed.query
                or parsed.fragment
                or parsed.username
                or parsed.password
            ):
                raise ValueError("CORS origins must be explicit HTTP(S) origins without paths or credentials.")
            try:
                parsed.port
            except ValueError as exc:
                raise ValueError("CORS origin contains an invalid port.") from exc
        return ",".join(origins)

    @property
    def allowed_cors_origins(self) -> list[str]:
        return [origin for origin in self.cors_origins.split(",") if origin]


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    if settings.hf_home:
        os.environ.setdefault("HF_HOME", str(settings.hf_home.expanduser().resolve()))
    return settings

