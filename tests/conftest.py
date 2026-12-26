import io
import math
import struct
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _path in (str(SRC), str(ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from asr_openai_api.core.config import settings  # noqa: E402
from asr_openai_api.services import model_manager  # noqa: E402
from asr_openai_api.services.model_manager import qwen_manager  # noqa: E402

DEFAULT_TIMESTAMPS = [
    SimpleNamespace(text="Hello", start_time=0.0, end_time=0.4),
    SimpleNamespace(text="world.", start_time=1.2, end_time=1.6),
]


class FakeTorch:
    bfloat16 = "torch.bfloat16"
    float16 = "torch.float16"
    float32 = "torch.float32"

    class cuda:
        @staticmethod
        def is_available() -> bool:
            return False

        @staticmethod
        def empty_cache() -> None:
            return None


class FakeModel:
    last_init_kwargs = None
    last_transcribe_kwargs = None

    def __init__(self, forced_aligner):
        self.forced_aligner = forced_aligner
        self.max_new_tokens = None
        self.max_inference_batch_size = None

    @classmethod
    def from_pretrained(cls, **kwargs):
        cls.last_init_kwargs = kwargs
        return cls(kwargs.get("forced_aligner"))

    def transcribe(self, audio, language, context, return_time_stamps):
        type(self).last_transcribe_kwargs = {
            "audio": audio,
            "language": language,
            "context": context,
            "return_time_stamps": return_time_stamps,
        }
        timestamps = list(DEFAULT_TIMESTAMPS) if return_time_stamps else None
        return [SimpleNamespace(language="English", text="Hello world.", time_stamps=timestamps)]


def make_wav_bytes(duration_sec: float = 1.0, sample_rate: int = 16000, frequency: float = 440.0) -> bytes:
    frames = bytearray()
    total = int(duration_sec * sample_rate)
    for index in range(total):
        sample = int(16000 * math.sin(2 * math.pi * frequency * index / sample_rate))
        frames += struct.pack("<h", sample)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(bytes(frames))
    return buffer.getvalue()


@pytest.fixture
def wav_bytes() -> bytes:
    return make_wav_bytes()


@pytest.fixture
def fake_backend(monkeypatch):
    """Replace the heavy torch/Qwen3-ASR backend with an in-memory fake."""
    FakeModel.last_init_kwargs = None
    FakeModel.last_transcribe_kwargs = None
    monkeypatch.setattr(model_manager, "_import_backend", lambda: (FakeTorch, FakeModel))
    monkeypatch.setattr(settings, "API_KEY", None)
    yield FakeModel
    qwen_manager.unload_model()


@pytest.fixture
def client(fake_backend):
    from fastapi.testclient import TestClient

    from asr_openai_api.main import app

    with TestClient(app) as test_client:
        yield test_client
