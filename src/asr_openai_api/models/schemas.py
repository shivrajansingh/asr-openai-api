from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

DType = Literal["bf16", "fp16", "fp32"]
SplitMode = Literal[
    "split_by_punctuation_or_pause_or_length",
    "punctuation",
    "pause",
    "length",
]
ResponseFormat = Literal["json", "text", "srt", "verbose_json"]


class LoadModelRequest(BaseModel):
    """Options for loading a Qwen3-ASR model instance. Omitted fields fall back to env defaults."""

    model_config = ConfigDict(extra="forbid")

    model_id: str | None = Field(
        default=None,
        description="Hugging Face repo id or local model directory. Must be listed in ALLOWED_MODELS.",
    )
    device: str | None = Field(
        default=None,
        pattern=r"^(cpu|cuda(:\d+)?|mps)$",
        description="Torch device, for example `cuda:0`, `cpu`, or `mps`.",
    )
    dtype: DType | None = Field(default=None, description="Model precision: `bf16`, `fp16`, or `fp32`.")
    use_aligner: bool = Field(default=True, description="Also load the forced aligner for timestamps/subtitles.")
    attn_implementation: Literal["sdpa", "eager"] = Field(default="sdpa", description="Attention backend.")
    max_inference_batch_size: int | None = Field(default=None, ge=1, le=256, description="Inference batch size.")
    max_new_tokens: int | None = Field(default=None, ge=16, le=4096, description="Default token limit per chunk.")


class SubtitleSegment(BaseModel):
    index: int
    start: float
    end: float
    text: str


class TranscriptionResponse(BaseModel):
    text: str
    srt: str | None = None
    language: str
    duration: float
    segments: list[SubtitleSegment] = Field(default_factory=list)


class LoadModelResponse(BaseModel):
    status: str
    model_id: str
    device: str
    dtype: str
    message: str


class HealthResponse(BaseModel):
    status: str
    app: str
    version: str
    model_loaded: str | None = None
    model_ready: bool
    device: str | None = None
    dtype: str | None = None


class ModelInfo(BaseModel):
    id: str
    object: str = "model"
    owned_by: str = "asr-openai-api"


class ModelListResponse(BaseModel):
    object: str = "list"
    data: list[ModelInfo]
