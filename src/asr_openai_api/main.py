import os
import tempfile
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import librosa
from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.responses import PlainTextResponse, Response
from starlette.concurrency import run_in_threadpool

from .core.config import settings
from .core.languages import UnsupportedLanguageError, resolve_language
from .core.logging_config import setup_logging
from .core.security import require_api_key
from .models.schemas import (
    HealthResponse,
    LoadModelRequest,
    LoadModelResponse,
    ModelInfo,
    ModelListResponse,
    ResponseFormat,
    SplitMode,
    TranscriptionResponse,
)
from .services.model_manager import (
    ModelNotAllowedError,
    ModelNotLoadedError,
    normalize_device,
    qwen_manager,
)

logger = setup_logging(settings.LOG_LEVEL, settings.APP_LOGGER_NAME)

ALLOWED_AUDIO_EXTENSIONS = frozenset(
    {".flac", ".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".ogg", ".oga", ".opus", ".wav", ".webm", ".aac"}
)
TARGET_SAMPLE_RATE = 16000
UPLOAD_CHUNK_SIZE = 1024 * 1024

APP_DESCRIPTION = (
    "OpenAI-compatible speech-to-text API powered by the Qwen3-ASR model family, "
    "with optional word-level timestamps and SRT subtitle generation via Qwen3-ForcedAligner."
)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    cache_path = Path(settings.HF_HOME or settings.MODEL_CACHE_PATH).expanduser().resolve()
    os.environ.setdefault("HF_HOME", str(cache_path))
    if settings.hf_token_value:
        os.environ.setdefault("HF_TOKEN", settings.hf_token_value)

    if settings.api_key_value is None:
        logger.warning(
            "API_KEY is not set: /load_model and /v1/audio/transcriptions are unauthenticated. "
            "Set API_KEY before exposing this service."
        )
    logger.info(
        "%s %s initialized (IDLE - no model loaded). Allowed models: %s",
        settings.APP_NAME,
        settings.APP_VERSION,
        ", ".join(sorted(settings.allowed_models)),
    )
    try:
        yield
    finally:
        try:
            await run_in_threadpool(qwen_manager.unload_model)
        except Exception:
            logger.exception("Failed to unload model during shutdown")
        logger.info("%s stopped", settings.APP_NAME)


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=APP_DESCRIPTION,
    lifespan=lifespan,
)


def _safe_display_name(filename: str | None) -> str:
    """Return a single-line, length-limited display name for logging (never used as a path)."""
    name = Path(filename or "upload").name
    cleaned = "".join(ch for ch in name if ch.isprintable())
    return cleaned[:80] or "upload"


async def _read_upload_limited(file: UploadFile, max_bytes: int) -> bytes:
    chunks = []
    total = 0
    while True:
        chunk = await file.read(UPLOAD_CHUNK_SIZE)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"Uploaded file exceeds the {settings.MAX_UPLOAD_MB} MB limit.",
            )
        chunks.append(chunk)
    if total == 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")
    return b"".join(chunks)


def _decode_audio_file(path: Path) -> Any:
    audio, _ = librosa.load(str(path), sr=TARGET_SAMPLE_RATE, mono=True)
    return audio


def _resolve_load_params(req: LoadModelRequest) -> dict[str, Any]:
    return {
        "model_id": (req.model_id or settings.DEFAULT_MODEL).strip(),
        "device": normalize_device(req.device),
        "dtype": req.dtype or settings.DEFAULT_DTYPE,
        "use_aligner": req.use_aligner,
        "attn_implementation": req.attn_implementation,
        "max_inference_batch_size": req.max_inference_batch_size or settings.DEFAULT_MAX_INFERENCE_BATCH_SIZE,
        "max_new_tokens": req.max_new_tokens or settings.DEFAULT_MAX_NEW_TOKENS,
    }


@app.get("/", include_in_schema=False)
async def index() -> dict[str, Any]:
    return {
        "name": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "docs": "/docs",
        "health": "/health",
        "endpoints": ["GET /health", "GET /v1/models", "POST /load_model", "POST /v1/audio/transcriptions"],
    }


@app.get("/health", response_model=HealthResponse, tags=["service"])
async def health() -> HealthResponse:
    state = qwen_manager.status()
    return HealthResponse(
        status="ok",
        app=settings.APP_NAME,
        version=settings.APP_VERSION,
        model_loaded=state["model_loaded"],
        model_ready=state["model_ready"],
        device=state["device"],
        dtype=state["dtype"],
    )


@app.get("/v1/models", response_model=ModelListResponse, tags=["openai"])
async def list_models() -> ModelListResponse:
    loaded = qwen_manager.current_model_id
    models = sorted({loaded} if loaded else set(settings.allowed_models))
    return ModelListResponse(data=[ModelInfo(id=model) for model in models])


@app.post(
    "/load_model",
    response_model=LoadModelResponse,
    dependencies=[Depends(require_api_key)],
    tags=["service"],
)
async def load_model(req: LoadModelRequest) -> LoadModelResponse:
    params = _resolve_load_params(req)
    if params["model_id"] not in settings.allowed_models:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Model '{params['model_id']}' is not allowed. "
                f"Allowed models: {', '.join(sorted(settings.allowed_models))}"
            ),
        )

    logger.info("Load model request: %s on %s (%s)", params["model_id"], params["device"], params["dtype"])
    try:
        await run_in_threadpool(qwen_manager.load_model, params)
    except ModelNotAllowedError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Failed to load model %s", params["model_id"])
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=(
                f"Failed to load model '{params['model_id']}'. Check that the model cache is writable, "
                "the requested device is available, and there is enough memory; see server logs for details."
            ),
        ) from exc

    return LoadModelResponse(
        status="success",
        model_id=params["model_id"],
        device=params["device"],
        dtype=params["dtype"],
        message=f"Model {params['model_id']} is ready.",
    )


@app.post(
    "/v1/audio/transcriptions",
    response_model=TranscriptionResponse,
    dependencies=[Depends(require_api_key)],
    tags=["openai"],
)
async def transcribe(
    file: Annotated[
        UploadFile,
        File(description="Audio file to transcribe (wav, mp3, flac, m4a, ogg, webm, ...)."),
    ],
    model: Annotated[
        str | None,
        Form(description="Accepted for OpenAI client compatibility; ignored (the loaded model is used)."),
    ] = None,
    language: Annotated[
        str,
        Form(description="'auto', a language name such as 'English', or an ISO-639-1 code such as 'en'."),
    ] = "auto",
    prompt: Annotated[str, Form(description="Optional contextual hints to improve accuracy.")] = "",
    response_format: Annotated[
        ResponseFormat,
        Form(description="json, verbose_json, text, or srt."),
    ] = "json",
    max_new_tokens: Annotated[
        int,
        Form(ge=16, le=4096, description="Max tokens generated per audio chunk."),
    ] = 512,
    max_inference_batch_size: Annotated[
        int,
        Form(ge=1, le=256, description="Inference batch size (lower if you run out of GPU memory)."),
    ] = 32,
    return_timestamps: Annotated[
        bool,
        Form(description="Enable forced-alignment timestamps and subtitles."),
    ] = True,
    max_gap_sec: Annotated[
        float,
        Form(ge=0.0, le=30.0, description="Silence gap that starts a new subtitle line."),
    ] = 0.6,
    max_chars: Annotated[
        int,
        Form(ge=0, le=1000, description="Max characters per subtitle line (0 disables)."),
    ] = 40,
    split_mode: Annotated[
        SplitMode,
        Form(description="Subtitle split strategy: punctuation, pause, length, or a combination."),
    ] = "split_by_punctuation_or_pause_or_length",
) -> Response:
    if not qwen_manager.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="API is idle. Call POST /load_model first.",
        )

    try:
        resolved_language = resolve_language(language)
    except UnsupportedLanguageError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported audio file extension '{suffix or '(none)'}'. "
                f"Supported: {', '.join(sorted(ALLOWED_AUDIO_EXTENSIONS))}"
            ),
        )

    display_name = _safe_display_name(file.filename)
    request_start = time.perf_counter()

    try:
        content = await _read_upload_limited(file, settings.max_upload_bytes)
    finally:
        await file.close()

    temp_path: Path | None = None
    try:
        fd, temp_name = tempfile.mkstemp(prefix="asr_upload_", suffix=suffix)
        temp_path = Path(temp_name)
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
        try:
            audio = await run_in_threadpool(_decode_audio_file, temp_path)
        except Exception as exc:
            logger.warning("Could not decode upload '%s': %s", display_name, type(exc).__name__)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Could not decode the uploaded file as audio.",
            ) from exc
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)

    audio_duration = len(audio) / TARGET_SAMPLE_RATE
    if audio_duration <= 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded audio is empty.")

    logger.info(
        "Transcription request: file=%s duration=%.2fs language=%s timestamps=%s",
        display_name,
        audio_duration,
        resolved_language or "auto",
        return_timestamps,
    )
    if model and model != qwen_manager.current_model_id:
        logger.debug("Ignoring client-specified model '%s'; using loaded model.", _safe_display_name(model))

    try:
        result = await run_in_threadpool(
            qwen_manager.transcribe,
            audio=audio,
            language=resolved_language,
            hints=prompt.strip() or None,
            max_gap=max_gap_sec,
            max_chars=max_chars,
            split_mode=split_mode,
            return_ts=return_timestamps,
            max_new_tokens=max_new_tokens,
            batch_size=max_inference_batch_size,
        )
    except ModelNotLoadedError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Transcription failed for '%s'", display_name)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Transcription failed. See server logs for details.",
        ) from exc

    elapsed = time.perf_counter() - request_start
    rtf = audio_duration / elapsed if elapsed > 0 else 0.0
    logger.info(
        "Transcription done: file=%s elapsed=%.2fs audio=%.2fs rtf=%.2fx",
        display_name,
        elapsed,
        audio_duration,
        rtf,
    )

    if response_format == "text":
        return PlainTextResponse(result["text"])
    if response_format == "srt":
        if not result.get("srt"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=(
                    "SRT output requires timestamps. Use return_timestamps=true and load the model with use_aligner=true."
                ),
            )
        return PlainTextResponse(result["srt"])
    return TranscriptionResponse(**result)
