import pytest
from pydantic import SecretStr, ValidationError

from asr_openai_api.core.config import Settings


def _settings(**overrides):
    return Settings(_env_file=None, **overrides)


def test_defaults():
    config = _settings()
    assert config.APP_NAME == "ASR OpenAI API"
    assert config.DEFAULT_MODEL == "Qwen/Qwen3-ASR-0.6B"
    assert config.DEFAULT_DEVICE == "cuda:0"
    assert config.DEFAULT_DTYPE == "bf16"
    assert config.ALIGNER_MODEL == "Qwen/Qwen3-ForcedAligner-0.6B"
    assert config.max_upload_bytes == 100 * 1024 * 1024
    assert config.api_key_value is None


def test_allowed_models_parsing():
    config = _settings(ALLOWED_MODELS=" Qwen/Qwen3-ASR-0.6B , ,Qwen/Qwen3-ASR-1.7B , local/model ")
    assert config.allowed_models == frozenset({"Qwen/Qwen3-ASR-0.6B", "Qwen/Qwen3-ASR-1.7B", "local/model"})


def test_secret_values_are_optional():
    config = _settings(API_KEY=SecretStr("  abc123  "), HF_TOKEN=SecretStr(""))
    assert config.api_key_value == "abc123"
    assert config.hf_token_value is None


def test_api_key_is_not_leaked_in_repr():
    config = _settings(API_KEY=SecretStr("super-secret-value"))
    assert "super-secret-value" not in repr(config)


@pytest.mark.parametrize(
    "overrides",
    [
        {"LOG_LEVEL": "LOUD"},
        {"DEFAULT_DTYPE": "int8"},
        {"DEFAULT_MODEL": "   "},
        {"MAX_UPLOAD_MB": 0},
        {"DEFAULT_MAX_NEW_TOKENS": 1},
    ],
)
def test_invalid_settings_raise(overrides):
    with pytest.raises(ValidationError):
        _settings(**overrides)
