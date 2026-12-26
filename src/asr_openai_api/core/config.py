from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

SUPPORTED_DTYPES = ("bf16", "fp16", "fp32")
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


class Settings(BaseSettings):
    APP_NAME: str = "ASR OpenAI API"
    APP_VERSION: str = "1.0.0"
    LOG_LEVEL: str = "INFO"
    APP_LOGGER_NAME: str = "asr_openai_api"

    API_KEY: SecretStr | None = None

    DEFAULT_MODEL: str = "Qwen/Qwen3-ASR-0.6B"
    DEFAULT_DEVICE: str = "cuda:0"
    DEFAULT_DTYPE: str = "bf16"
    ALIGNER_MODEL: str = "Qwen/Qwen3-ForcedAligner-0.6B"
    ALLOWED_MODELS: str = "Qwen/Qwen3-ASR-0.6B,Qwen/Qwen3-ASR-1.7B"
    DEFAULT_MAX_NEW_TOKENS: int = Field(default=512, ge=16, le=4096)
    DEFAULT_MAX_INFERENCE_BATCH_SIZE: int = Field(default=32, ge=1, le=256)

    MODEL_CACHE_PATH: Path = Path("./models")
    HF_HOME: Path | None = None
    HF_TOKEN: SecretStr | None = None
    MAX_UPLOAD_MB: int = Field(default=100, ge=1, le=2048)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=True,
    )

    @field_validator("LOG_LEVEL")
    @classmethod
    def _validate_log_level(cls, value: str) -> str:
        level = value.strip().upper()
        if level not in LOG_LEVELS:
            raise ValueError(f"LOG_LEVEL must be one of {', '.join(LOG_LEVELS)}")
        return level

    @field_validator("DEFAULT_DTYPE")
    @classmethod
    def _validate_default_dtype(cls, value: str) -> str:
        dtype = value.strip().lower()
        if dtype not in SUPPORTED_DTYPES:
            raise ValueError(f"DEFAULT_DTYPE must be one of {', '.join(SUPPORTED_DTYPES)}")
        return dtype

    @field_validator("DEFAULT_MODEL", "ALIGNER_MODEL")
    @classmethod
    def _validate_model_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Model name must not be empty")
        return cleaned

    @property
    def allowed_models(self) -> frozenset[str]:
        return frozenset(m.strip() for m in self.ALLOWED_MODELS.split(",") if m.strip())

    @property
    def max_upload_bytes(self) -> int:
        return self.MAX_UPLOAD_MB * 1024 * 1024

    @property
    def api_key_value(self) -> str | None:
        if self.API_KEY is None:
            return None
        value = self.API_KEY.get_secret_value().strip()
        return value or None

    @property
    def hf_token_value(self) -> str | None:
        if self.HF_TOKEN is None:
            return None
        value = self.HF_TOKEN.get_secret_value().strip()
        return value or None


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
