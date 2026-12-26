import pytest
from pydantic import SecretStr

from asr_openai_api.core.config import settings
from asr_openai_api.services.model_manager import qwen_manager

LOAD_BODY = {"model_id": "Qwen/Qwen3-ASR-0.6B", "device": "cuda", "dtype": "bf16"}


def _load(client, **overrides):
    body = {**LOAD_BODY, **overrides}
    return client.post("/load_model", json=body)


def test_health_idle(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["app"] == "ASR OpenAI API"
    assert body["model_loaded"] is None
    assert body["model_ready"] is False


def test_index_and_docs(client):
    assert client.get("/").json()["name"] == "ASR OpenAI API"
    schema = client.get("/openapi.json").json()
    assert schema["info"]["title"] == "ASR OpenAI API"
    assert "/v1/audio/transcriptions" in schema["paths"]
    assert client.get("/docs").status_code == 200


def test_list_models_idle_and_loaded(client):
    idle = client.get("/v1/models").json()
    assert idle["object"] == "list"
    assert {item["id"] for item in idle["data"]} == {"Qwen/Qwen3-ASR-0.6B", "Qwen/Qwen3-ASR-1.7B"}

    assert _load(client).status_code == 200
    loaded = client.get("/v1/models").json()
    assert [item["id"] for item in loaded["data"]] == ["Qwen/Qwen3-ASR-0.6B"]


def test_load_model_success(client):
    response = _load(client)
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "success"
    assert body["model_id"] == "Qwen/Qwen3-ASR-0.6B"
    assert body["device"] == "cuda:0"
    assert body["dtype"] == "bf16"

    health = client.get("/health").json()
    assert health["model_ready"] is True
    assert health["model_loaded"] == "Qwen/Qwen3-ASR-0.6B"
    assert health["device"] == "cuda:0"
    assert health["dtype"] == "bf16"


def test_load_model_defaults_from_settings(client):
    response = client.post("/load_model", json={})
    assert response.status_code == 200
    body = response.json()
    assert body["model_id"] == settings.DEFAULT_MODEL
    assert body["device"] == settings.DEFAULT_DEVICE
    assert body["dtype"] == settings.DEFAULT_DTYPE


def test_load_model_rejects_model_outside_allowlist(client):
    response = _load(client, model_id="some-org/untrusted-model")
    assert response.status_code == 400
    assert "ALLOWED" in response.json()["detail"] or "allowed" in response.json()["detail"]
    assert qwen_manager.is_ready is False


@pytest.mark.parametrize(
    "payload",
    [
        {"dtype": "int4"},
        {"attn_implementation": "flash_attention_9000"},
        {"max_new_tokens": 5},
        {"max_inference_batch_size": 0},
        {"device": "tpu:0"},
        {"unexpected": True},
    ],
)
def test_load_model_validation_errors(client, payload):
    response = client.post("/load_model", json=payload)
    assert response.status_code == 422


def test_load_model_failure_hides_internal_details(client, monkeypatch):
    def _boom(cls, **kwargs):
        raise RuntimeError("internal detail: /secret/cache/path is not writable")

    from tests.conftest import FakeModel

    monkeypatch.setattr(FakeModel, "from_pretrained", classmethod(_boom))
    response = _load(client)
    assert response.status_code == 500
    detail = response.json()["detail"]
    assert "Failed to load model" in detail
    assert "secret" not in detail
    assert qwen_manager.is_ready is False


def test_auth_required_when_api_key_configured(client, monkeypatch):
    monkeypatch.setattr(settings, "API_KEY", SecretStr("test-api-key"))
    assert client.post("/load_model", json={}).status_code == 401
    assert client.post("/load_model", json={}, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.post("/load_model", json={}, headers={"Authorization": "Basic test-api-key"}).status_code == 401
    assert client.get("/health").status_code == 200

    ok_bearer = client.post("/load_model", json={}, headers={"Authorization": "Bearer test-api-key"})
    assert ok_bearer.status_code == 200
    ok_header = client.post("/load_model", json={}, headers={"X-API-Key": "test-api-key"})
    assert ok_header.status_code == 200

    unauth_transcribe = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", b"x", "audio/wav")})
    assert unauth_transcribe.status_code == 401


def test_transcribe_requires_loaded_model(client, wav_bytes):
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("sample.wav", wav_bytes, "audio/wav")},
        data={"language": "en"},
    )
    assert response.status_code == 503


def test_transcribe_full_flow(client, wav_bytes, fake_backend):
    assert _load(client).status_code == 200
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("sample.wav", wav_bytes, "audio/wav")},
        data={"language": "en", "model": "whisper-1", "prompt": "context hint"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["text"] == "Hello world."
    assert body["language"] == "English"
    assert body["duration"] == pytest.approx(1.0, abs=0.01)
    assert "00:00:00,000 --> 00:00:00,400" in body["srt"]
    assert "00:00:01,200 --> 00:00:01,600" in body["srt"]
    assert [segment["text"] for segment in body["segments"]] == ["Hello", "world."]
    assert fake_backend.last_transcribe_kwargs["language"] == "English"
    assert fake_backend.last_transcribe_kwargs["context"] == "context hint"
    assert fake_backend.last_transcribe_kwargs["return_time_stamps"] is True


def test_transcribe_auto_language(client, wav_bytes, fake_backend):
    assert _load(client).status_code == 200
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("sample.wav", wav_bytes, "audio/wav")},
    )
    assert response.status_code == 200
    assert fake_backend.last_transcribe_kwargs["language"] is None


def test_transcribe_unsupported_language(client, wav_bytes):
    assert _load(client).status_code == 200
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("sample.wav", wav_bytes, "audio/wav")},
        data={"language": "klingon"},
    )
    assert response.status_code == 400


def test_transcribe_response_format_text(client, wav_bytes):
    assert _load(client).status_code == 200
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("sample.wav", wav_bytes, "audio/wav")},
        data={"response_format": "text"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert response.text == "Hello world."


def test_transcribe_response_format_srt(client, wav_bytes):
    assert _load(client).status_code == 200
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("sample.wav", wav_bytes, "audio/wav")},
        data={"response_format": "srt", "max_chars": 0, "max_gap_sec": 0.1},
    )
    assert response.status_code == 200
    assert response.text.startswith("1\n00:00:00,000 --> 00:00:00,400\nHello\n")


def test_transcribe_srt_requires_aligner(client, wav_bytes):
    assert _load(client, use_aligner=False).status_code == 200
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("sample.wav", wav_bytes, "audio/wav")},
        data={"response_format": "srt"},
    )
    assert response.status_code == 400


def test_transcribe_without_timestamps(client, wav_bytes):
    assert _load(client).status_code == 200
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("sample.wav", wav_bytes, "audio/wav")},
        data={"return_timestamps": "false"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["srt"] is None
    assert body["segments"] == []


def test_transcribe_rejects_unsupported_extension(client, wav_bytes):
    assert _load(client).status_code == 200
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("payload.exe", wav_bytes, "application/octet-stream")},
    )
    assert response.status_code == 400


def test_transcribe_rejects_empty_upload(client):
    assert _load(client).status_code == 200
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("empty.wav", b"", "audio/wav")},
    )
    assert response.status_code == 400


def test_transcribe_rejects_invalid_audio_bytes(client):
    assert _load(client).status_code == 200
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("broken.wav", b"not really audio data", "audio/wav")},
    )
    assert response.status_code == 400


def test_transcribe_enforces_upload_limit(client, wav_bytes, monkeypatch):
    assert _load(client).status_code == 200
    monkeypatch.setattr(settings, "MAX_UPLOAD_MB", 1)
    oversized = wav_bytes + b"\x00" * (1024 * 1024)
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("big.wav", oversized, "audio/wav")},
    )
    assert response.status_code == 413


def test_transcribe_runtime_error_hides_internal_details(client, wav_bytes, fake_backend, monkeypatch):
    assert _load(client).status_code == 200

    def _boom(self, **kwargs):
        raise RuntimeError("internal detail: CUDA out of memory at 0xdeadbeef")

    monkeypatch.setattr(fake_backend, "transcribe", _boom)
    response = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("sample.wav", wav_bytes, "audio/wav")},
    )
    assert response.status_code == 500
    detail = response.json()["detail"]
    assert "Transcription failed" in detail
    assert "0xdeadbeef" not in detail
