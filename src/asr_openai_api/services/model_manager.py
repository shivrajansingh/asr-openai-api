import gc
import threading
from typing import Any

from ..core.config import settings
from ..core.logging_config import get_logger
from .subtitle_utils import format_srt_time, group_time_stamps

logger = get_logger("model_manager")

DTYPE_NAMES = ("bf16", "fp16", "fp32")


class ModelNotLoadedError(RuntimeError):
    """Raised when transcription is requested while no model is loaded."""


class ModelNotAllowedError(ValueError):
    """Raised when a model id is not part of ALLOWED_MODELS."""


def normalize_device(device: str | None) -> str:
    value = (device or settings.DEFAULT_DEVICE or "cuda:0").strip()
    if value == "cuda":
        return "cuda:0"
    return value


def _import_backend() -> tuple[Any, Any]:
    """Import the heavy runtime dependencies lazily so the API can start without them."""
    import torch

    from qwen_asr import Qwen3ASRModel

    return torch, Qwen3ASRModel


class QwenASRManager:
    """Holds at most one Qwen3-ASR model instance and serializes access to it."""

    def __init__(self) -> None:
        self.model: Any | None = None
        self.current_model_id: str | None = None
        self.current_device: str | None = None
        self.current_dtype: str | None = None
        self._torch: Any | None = None
        self._lock = threading.Lock()

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    def status(self) -> dict[str, Any]:
        # Intentionally lock-free so health checks stay responsive during long inference.
        return {
            "model_loaded": self.current_model_id,
            "model_ready": self.model is not None,
            "device": self.current_device,
            "dtype": self.current_dtype,
        }

    def load_model(self, params: dict[str, Any]) -> None:
        model_id = params["model_id"]
        if model_id not in settings.allowed_models:
            raise ModelNotAllowedError(
                f"Model '{model_id}' is not in ALLOWED_MODELS. Allowed: {', '.join(sorted(settings.allowed_models))}"
            )

        device = normalize_device(params.get("device"))
        dtype_name = str(params.get("dtype") or settings.DEFAULT_DTYPE).lower()
        if dtype_name not in DTYPE_NAMES:
            raise ValueError(f"Unsupported dtype '{dtype_name}'. Use one of: {', '.join(DTYPE_NAMES)}")

        use_aligner = bool(params.get("use_aligner", True))
        aligner_id = settings.ALIGNER_MODEL if use_aligner else None
        attn_implementation = params.get("attn_implementation") or "sdpa"
        batch_size = int(params.get("max_inference_batch_size") or settings.DEFAULT_MAX_INFERENCE_BATCH_SIZE)
        max_new_tokens = int(params.get("max_new_tokens") or settings.DEFAULT_MAX_NEW_TOKENS)

        with self._lock:
            self._unload_locked()
            torch, model_cls = _import_backend()
            dtype_map = {
                "bf16": torch.bfloat16,
                "fp16": torch.float16,
                "fp32": torch.float32,
            }
            torch_dtype = dtype_map[dtype_name]

            logger.info(
                "Loading model=%s device=%s dtype=%s aligner=%s attn=%s batch_size=%s max_new_tokens=%s",
                model_id,
                device,
                dtype_name,
                aligner_id or "disabled",
                attn_implementation,
                batch_size,
                max_new_tokens,
            )
            try:
                model = model_cls.from_pretrained(
                    pretrained_model_name_or_path=model_id,
                    device_map=device,
                    torch_dtype=torch_dtype,
                    attn_implementation=attn_implementation,
                    forced_aligner=aligner_id,
                    forced_aligner_kwargs=(
                        {
                            "dtype": torch_dtype,
                            "device_map": device,
                            "attn_implementation": attn_implementation,
                        }
                        if aligner_id
                        else None
                    ),
                    max_inference_batch_size=batch_size,
                    max_new_tokens=max_new_tokens,
                )
            except Exception:
                self._torch = torch
                gc.collect()
                self._empty_cuda_cache(torch)
                self._torch = None
                raise

            self.model = model
            self._torch = torch
            self.current_model_id = model_id
            self.current_device = device
            self.current_dtype = dtype_name
            logger.info("Model %s loaded on %s", model_id, device)

    def unload_model(self) -> None:
        with self._lock:
            self._unload_locked()

    def _unload_locked(self) -> None:
        if self.model is None:
            self._torch = None
            return
        logger.warning("Unloading model %s to free memory", self.current_model_id)
        self.model = None
        self.current_model_id = None
        self.current_device = None
        self.current_dtype = None
        gc.collect()
        if self._torch is not None:
            self._empty_cuda_cache(self._torch)
        self._torch = None

    @staticmethod
    def _empty_cuda_cache(torch: Any) -> None:
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # pragma: no cover - best effort cleanup
            logger.debug("CUDA cache cleanup skipped", exc_info=True)

    def transcribe(
        self,
        *,
        audio: Any,
        language: str | None,
        hints: str | None,
        max_gap: float,
        max_chars: int,
        split_mode: str,
        return_ts: bool,
        max_new_tokens: int,
        batch_size: int,
    ) -> dict[str, Any]:
        with self._lock:
            if self.model is None:
                raise ModelNotLoadedError("No model is loaded.")

            self.model.max_new_tokens = max_new_tokens
            self.model.max_inference_batch_size = batch_size

            can_align = getattr(self.model, "forced_aligner", None) is not None
            do_align = return_ts and can_align
            if return_ts and not can_align:
                logger.warning("Timestamps requested but the forced aligner is not loaded.")

            results = self.model.transcribe(
                audio=(audio, 16000),
                language=language,
                context=hints or "",
                return_time_stamps=do_align,
            )

            res = results[0]
            output: dict[str, Any] = {
                "text": res.text,
                "language": res.language,
                "duration": round(len(audio) / 16000, 2),
                "srt": None,
                "segments": [],
            }

            if do_align and res.time_stamps:
                logger.debug("Grouping aligned tokens into subtitle lines")
                groups = group_time_stamps(res.time_stamps, max_gap, max_chars, split_mode)
                srt_lines = []
                for index, group in enumerate(groups, 1):
                    srt_lines.append(
                        f"{index}\n"
                        f"{format_srt_time(group['start'])} --> {format_srt_time(group['end'])}\n"
                        f"{group['text']}\n"
                    )
                    group["index"] = index

                output["srt"] = "\n".join(srt_lines)
                output["segments"] = groups

            return output


qwen_manager = QwenASRManager()
