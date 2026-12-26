import pytest

from asr_openai_api.services import model_manager
from asr_openai_api.services.model_manager import (
    ModelNotAllowedError,
    ModelNotLoadedError,
    QwenASRManager,
    normalize_device,
)

from .conftest import FakeModel, FakeTorch


@pytest.fixture
def manager(monkeypatch):
    monkeypatch.setattr(model_manager, "_import_backend", lambda: (FakeTorch, FakeModel))
    return QwenASRManager()


def test_normalize_device():
    assert normalize_device("cuda") == "cuda:0"
    assert normalize_device("cuda:1") == "cuda:1"
    assert normalize_device("cpu") == "cpu"
    assert normalize_device(None) == "cuda:0"


def test_transcribe_without_model_raises(manager):
    with pytest.raises(ModelNotLoadedError):
        manager.transcribe(
            audio=[0.0] * 16000,
            language=None,
            hints=None,
            max_gap=0.6,
            max_chars=40,
            split_mode="punctuation",
            return_ts=True,
            max_new_tokens=512,
            batch_size=32,
        )


def test_load_model_rejects_disallowed_model(manager):
    with pytest.raises(ModelNotAllowedError):
        manager.load_model({"model_id": "attacker/model"})


def test_load_model_does_not_pass_remote_code(manager):
    manager.load_model({"model_id": "Qwen/Qwen3-ASR-0.6B", "use_aligner": True})
    kwargs = FakeModel.last_init_kwargs
    assert "trust_remote_code" not in kwargs
    assert kwargs["device_map"] == "cuda:0"
    assert kwargs["torch_dtype"] == "torch.bfloat16"
    assert kwargs["forced_aligner"] == "Qwen/Qwen3-ForcedAligner-0.6B"
    assert kwargs["max_inference_batch_size"] == 32
    assert kwargs["max_new_tokens"] == 512
    status = manager.status()
    assert status["model_ready"] is True
    assert status["model_loaded"] == "Qwen/Qwen3-ASR-0.6B"
    assert status["device"] == "cuda:0"
    assert status["dtype"] == "bf16"


def test_load_model_without_aligner_and_cpu_fp32(manager):
    manager.load_model({"model_id": "Qwen/Qwen3-ASR-1.7B", "device": "cpu", "dtype": "fp32", "use_aligner": False})
    kwargs = FakeModel.last_init_kwargs
    assert kwargs["forced_aligner"] is None
    assert kwargs["forced_aligner_kwargs"] is None
    assert kwargs["device_map"] == "cpu"
    assert kwargs["torch_dtype"] == "torch.float32"


def test_reload_replaces_previous_model(manager):
    manager.load_model({"model_id": "Qwen/Qwen3-ASR-0.6B"})
    first = manager.model
    manager.load_model({"model_id": "Qwen/Qwen3-ASR-1.7B"})
    assert manager.model is not first
    assert manager.current_model_id == "Qwen/Qwen3-ASR-1.7B"


def test_unload_clears_state(manager):
    manager.load_model({"model_id": "Qwen/Qwen3-ASR-0.6B"})
    manager.unload_model()
    assert manager.model is None
    assert manager.status() == {"model_loaded": None, "model_ready": False, "device": None, "dtype": None}


def test_transcribe_returns_srt_and_segments(manager):
    manager.load_model({"model_id": "Qwen/Qwen3-ASR-0.6B"})
    result = manager.transcribe(
        audio=[0.0] * 16000,
        language="English",
        hints="example hint",
        max_gap=0.5,
        max_chars=40,
        split_mode="split_by_punctuation_or_pause_or_length",
        return_ts=True,
        max_new_tokens=256,
        batch_size=8,
    )
    assert result["text"] == "Hello world."
    assert result["language"] == "English"
    assert result["duration"] == 1.0
    assert "1\n00:00:00,000 --> 00:00:00,400\nHello\n" in result["srt"]
    assert "2\n00:00:01,200 --> 00:00:01,600\nworld.\n" in result["srt"]
    assert [segment["index"] for segment in result["segments"]] == [1, 2]
    assert FakeModel.last_transcribe_kwargs["context"] == "example hint"
    assert manager.model.max_new_tokens == 256
    assert manager.model.max_inference_batch_size == 8


def test_transcribe_without_aligner_returns_no_srt(manager):
    manager.load_model({"model_id": "Qwen/Qwen3-ASR-0.6B", "use_aligner": False})
    result = manager.transcribe(
        audio=[0.0] * 16000,
        language=None,
        hints=None,
        max_gap=0.6,
        max_chars=40,
        split_mode="punctuation",
        return_ts=True,
        max_new_tokens=512,
        batch_size=32,
    )
    assert result["srt"] is None
    assert result["segments"] == []
    assert FakeModel.last_transcribe_kwargs["return_time_stamps"] is False
