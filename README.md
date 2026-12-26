# ASR OpenAI API

OpenAI-compatible speech-to-text API powered by the **Qwen3-ASR** model family (0.6B / 1.7B), optional **Qwen3-ForcedAligner-0.6B** word-level timestamps, and SRT subtitle generation.

ASR OpenAI API is a self-hosted FastAPI service. It wraps the vendored Qwen3-ASR inference package, manages model loading and unloading at runtime, and exposes an OpenAI-style transcription endpoint so existing OpenAI SDK clients can point at it by changing `base_url`.

> Independent project. Not affiliated with or endorsed by OpenAI or Alibaba Qwen. "OpenAI" is referenced only to describe API compatibility, and Qwen3-ASR is a third-party model family (see [License and attribution](#license-and-attribution)).

## Features

- **OpenAI-compatible transcription**: `POST /v1/audio/transcriptions` with `multipart/form-data` (`file`, `model`, `language`, `prompt`, `response_format`).
- **Rich JSON output**: full transcript, canonical language, duration, SRT string and grouped subtitle segments in one response.
- **SRT subtitles and timestamps**: optional forced alignment via Qwen3-ForcedAligner-0.6B, configurable line grouping by punctuation, pause or character count.
- **CJK-aware subtitle text**: no spaces are inserted between Chinese, Japanese or Korean characters, while Latin words keep normal spacing.
- **Dynamic model management**: `POST /load_model` loads, switches or unloads models without restarting the container; the service starts idle to save memory.
- **Model allowlist**: only models listed in `ALLOWED_MODELS` can be loaded; remote code execution (`trust_remote_code`) is never enabled.
- **Optional API key auth**: set `API_KEY` to protect `/load_model` and `/v1/audio/transcriptions`.
- **Bounded uploads**: file size limit, extension allowlist, temporary-file decoding with cleanup, and generic error responses.
- **Local or containerized**: runs with uvicorn on a GPU machine or with Docker Compose and the NVIDIA Container Toolkit.

## API overview

| Method | Path | Auth | Description |
| :--- | :--- | :--- | :--- |
| `GET` | `/health` | No | Service status, loaded model id, device and dtype. |
| `GET` | `/v1/models` | No | Lists the loaded model, or the allowlisted models while idle. |
| `POST` | `/load_model` | If `API_KEY` set | Load a model with optional device, dtype, aligner and batch settings. |
| `POST` | `/v1/audio/transcriptions` | If `API_KEY` set | Transcribe an audio upload and optionally return timestamps and SRT. |
| `GET` | `/docs`, `/redoc`, `/openapi.json` | No | Interactive API documentation. |

When `API_KEY` is configured, send it as `Authorization: Bearer <API_KEY>` or `X-API-Key: <API_KEY>`.

### `GET /health`

```json
{
  "status": "ok",
  "app": "ASR OpenAI API",
  "version": "1.0.0",
  "model_loaded": null,
  "model_ready": false,
  "device": null,
  "dtype": null
}
```

After loading a model, `model_loaded` is the model id, `model_ready` is `true`, and `device` / `dtype` describe the loaded instance.

### `POST /load_model`

Loads a model and returns once it is ready. Loading replaces any previously loaded model. Fields omitted from the request fall back to the environment defaults (`DEFAULT_MODEL`, `DEFAULT_DEVICE`, `DEFAULT_DTYPE`, `DEFAULT_MAX_NEW_TOKENS`, `DEFAULT_MAX_INFERENCE_BATCH_SIZE`). Unknown fields are rejected.

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `model_id` | string | `Qwen/Qwen3-ASR-0.6B` | Hugging Face repo id or local path; must be in `ALLOWED_MODELS`. |
| `device` | string | `cuda:0` | `cuda`, `cuda:N`, `cpu` or `mps`. `cuda` is normalized to `cuda:0`. |
| `dtype` | string | `bf16` | `bf16`, `fp16` or `fp32`. On CPU, `fp32` is the safest choice. |
| `use_aligner` | boolean | `true` | Also load `ALIGNER_MODEL` for timestamps and SRT output. |
| `attn_implementation` | string | `sdpa` | `sdpa` or `eager`. |
| `max_inference_batch_size` | integer | `32` | 1-256, batching for chunk inference and alignment. |
| `max_new_tokens` | integer | `512` | 16-4096, default token limit per audio chunk. |

```bash
curl -X POST http://localhost:8000/load_model \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $API_KEY" \
  -d '{"model_id": "Qwen/Qwen3-ASR-0.6B", "device": "cuda:0", "dtype": "bf16"}'
```

The first load downloads weights from Hugging Face into the model cache (`HF_HOME` / `MODEL_CACHE_PATH`), so it can take several minutes depending on connection speed.

### `POST /v1/audio/transcriptions`

`multipart/form-data` request.

| Field | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `file` | file | required | Audio upload. Allowed extensions: `flac`, `mp3`, `mp4`, `mpeg`, `mpga`, `m4a`, `ogg`, `oga`, `opus`, `wav`, `webm`, `aac`. |
| `model` | string | ignored | Accepted for OpenAI SDK compatibility; the currently loaded model is always used. |
| `language` | string | `auto` | `auto`, a language name (`English`, `Chinese`, ...) or an ISO-639-1 code (`en`, `zh`, ...). |
| `prompt` | string | empty | Contextual hints to improve recognition of names and domain terms. |
| `response_format` | string | `json` | `json`, `verbose_json` (same JSON body), `text` or `srt`. |
| `return_timestamps` | boolean | `true` | Run the forced aligner and build `srt` and `segments`. |
| `max_gap_sec` | float | `0.6` | Pause length (seconds) that starts a new subtitle line. |
| `max_chars` | integer | `40` | Maximum characters per subtitle line; `0` disables length-based splitting. |
| `split_mode` | string | `split_by_punctuation_or_pause_or_length` | Subtitle split strategy: `punctuation`, `pause`, `length`, or a combination. |
| `max_new_tokens` | integer | `512` | 16-4096, token limit per audio chunk for this request. |
| `max_inference_batch_size` | integer | `32` | 1-256, batch size for this request. |

Supported languages: Chinese, English, Cantonese, Arabic, German, French, Spanish, Portuguese, Indonesian, Italian, Korean, Russian, Thai, Vietnamese, Japanese, Turkish, Hindi, Malay, Dutch, Swedish, Danish, Finnish, Polish, Czech, Filipino, Persian, Greek, Romanian, Hungarian, Macedonian.

**JSON response** (`json` and `verbose_json`):

```json
{
  "text": "Hello world.",
  "srt": "1\n00:00:00,000 --> 00:00:00,400\nHello\n\n2\n00:00:01,200 --> 00:00:01,600\nworld.\n",
  "language": "English",
  "duration": 1.0,
  "segments": [
    {"index": 1, "start": 0.0, "end": 0.4, "text": "Hello"},
    {"index": 2, "start": 1.2, "end": 1.6, "text": "world."}
  ]
}
```

- `srt` is `null` and `segments` is `[]` when timestamps are disabled or the model was loaded with `use_aligner=false`.
- `text` returns the transcript as plain text.
- `srt` returns the SubRip string as plain text; it requires timestamps and returns HTTP 400 otherwise.

**curl example**

```bash
curl -X POST http://localhost:8000/v1/audio/transcriptions \
  -H "Authorization: Bearer $API_KEY" \
  -F "file=@sample.wav" \
  -F "language=en" \
  -F "response_format=json" \
  -F "max_chars=40"
```

**OpenAI Python client**

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="your-api-key")

with open("sample.wav", "rb") as audio:
    result = client.audio.transcriptions.create(
        model="Qwen/Qwen3-ASR-0.6B",  # ignored by the server; kept for SDK compatibility
        file=audio,
        language="en",
        response_format="json",
    )
print(result.text)
```

Pin your client SDK if needed; any client that speaks the OpenAI transcription protocol over HTTP will work. Streaming transcription, `timestamp_granularities[]`, translation (`/v1/audio/translations`), diarization and speaker labels are not implemented.

## Technology stack

- **API**: FastAPI, Uvicorn, Pydantic v2 / pydantic-settings, python-multipart
- **Inference**: PyTorch, Transformers, Accelerate, vendored `qwen_asr` package (Qwen3-ASR and Qwen3-ForcedAligner wrappers)
- **Audio**: librosa, soundfile, ffmpeg
- **Linguistic helpers**: nagisa (Japanese tokenization), soynlp (Korean tokenization)
- **Packaging**: Docker multi-stage build on NVIDIA CUDA 12.4 Ubuntu 22.04 images, Docker Compose

## Project structure

```text
asr-openai-api/
├── src/asr_openai_api/
│   ├── main.py                  # FastAPI app, routes, lifespan, upload handling
│   ├── core/
│   │   ├── config.py            # Environment settings
│   │   ├── languages.py         # Language name / ISO code normalization
│   │   ├── logging_config.py    # Logging setup
│   │   └── security.py          # Optional API key dependency
│   ├── models/schemas.py        # Request / response models
│   └── services/
│       ├── model_manager.py     # Lazy model loading, unloading, inference lock
│       └── subtitle_utils.py    # SRT timestamps, CJK joining, line grouping
├── qwen_asr/                    # Vendored upstream Qwen3-ASR package (unmodified)
├── tests/                       # pytest suite with a fake inference backend
├── scripts/smoke_test.py        # Stdlib-only end-to-end smoke test
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── pyproject.toml
├── requirements.txt
└── LICENSE
```

## Prerequisites

- **Python**: 3.10 or newer (3.12 supported) for local runs.
- **Docker**: Docker Engine with Compose v2.24+ (for `env_file.required`), plus the NVIDIA Container Toolkit on GPU hosts.
- **GPU**: an NVIDIA GPU with CUDA 12.4 compatible drivers for practical use. The 0.6B model plus the 0.6B aligner fits comfortably in roughly 6-10 GB of VRAM at `bf16`; the 1.7B model and `fp16`/`fp32` or long audio need more. Exact usage depends on audio length and batch size.
- **CPU mode**: works (`device=cpu`, `dtype=fp32`) but is much slower than a GPU.
- **Disk**: several GB for model weights in the cache plus the Docker image.
- **System packages for local runs**: `ffmpeg` and `libsndfile` for decoding compressed audio formats.

## Configuration

Copy `.env.example` to `.env` and adjust the values. Never commit `.env`.

| Variable | Default | Description |
| :--- | :--- | :--- |
| `API_BIND_HOST` | `127.0.0.1` | Host interface for the Docker port mapping. Set `0.0.0.0` to expose the service. |
| `API_PORT` | `8000` | Host port mapped to container port 8000. |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL`. |
| `API_KEY` | empty | Shared secret for `/load_model` and `/v1/audio/transcriptions`. Empty disables auth (local development only). Generate with `python -c "import secrets; print(secrets.token_urlsafe(32))"`. |
| `DEFAULT_MODEL` | `Qwen/Qwen3-ASR-0.6B` | Model used when `/load_model` omits `model_id`. |
| `DEFAULT_DEVICE` | `cuda:0` | Device used when `/load_model` omits `device`. |
| `DEFAULT_DTYPE` | `bf16` | Dtype used when `/load_model` omits `dtype`. |
| `ALIGNER_MODEL` | `Qwen/Qwen3-ForcedAligner-0.6B` | Forced aligner loaded when `use_aligner=true`. |
| `ALLOWED_MODELS` | `Qwen/Qwen3-ASR-0.6B,Qwen/Qwen3-ASR-1.7B` | Comma-separated allowlist for `/load_model`. |
| `DEFAULT_MAX_NEW_TOKENS` | `512` | Default token limit per chunk at load time. |
| `DEFAULT_MAX_INFERENCE_BATCH_SIZE` | `32` | Default batch size at load time. |
| `MAX_UPLOAD_MB` | `100` | Maximum audio upload size in MB. |
| `MODEL_CACHE_PATH` | `./models` | Model cache directory used for `HF_HOME`. |
| `HF_HOME` | unset (falls back to `MODEL_CACHE_PATH`) | Hugging Face cache directory. Inside Docker it is fixed to `/app/models`. |
| `HF_TOKEN` | unset | Optional Hugging Face token for higher rate limits or gated repositories. |
| `HOST_MODELS_PATH` | `./models` | Compose only: host directory mounted at `/app/models`. |

## Run with Docker Compose (recommended)

```bash
cp .env.example .env
# edit .env: set API_KEY and, if needed, DEFAULT_DEVICE / API_BIND_HOST
mkdir -p models
docker compose up --build -d
docker compose logs -f asr-openai-api
```

Check the service and load a model:

```bash
curl http://localhost:8000/health
curl -X POST http://localhost:8000/load_model \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $API_KEY" \
  -d '{}'
```

Optional end-to-end smoke test from the host (stdlib only; generates a short test tone when no audio file is given):

```bash
python scripts/smoke_test.py --base-url http://localhost:8000 --api-key "$API_KEY"
```

Notes:

- The container runs as a non-root user (UID 1000). On Linux, make sure the mounted `./models` directory is writable by UID 1000 (creating it as your normal user with `mkdir -p models` is enough).
- GPU access requires the NVIDIA Container Toolkit. On hosts without a GPU, remove the `deploy.resources` block, set `DEFAULT_DEVICE=cpu` and `DEFAULT_DTYPE=fp32` in `.env`.
- Only one Uvicorn worker is used on purpose: the model lives in process memory on the GPU.

## Run locally with uvicorn

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .          # exposes asr_openai_api; optional when using PYTHONPATH below
```

Set up environment and start the server (run from the repository root so the vendored `qwen_asr` package is importable):

```bash
cp .env.example .env
# edit .env: set API_KEY, MODEL_CACHE_PATH, DEFAULT_DEVICE, DEFAULT_DTYPE
uvicorn asr_openai_api.main:app --host 127.0.0.1 --port 8000
```

If you prefer not to install the project, use `python -m uvicorn asr_openai_api.main:app --app-dir src --host 127.0.0.1 --port 8000` (or set `PYTHONPATH=src:.` on Windows: `$env:PYTHONPATH="src;."`).

Then use the same `curl` commands, the OpenAI client snippet or `scripts/smoke_test.py` against `http://127.0.0.1:8000`.

## Testing and linting

```bash
pip install -e ".[dev]"      # or: pip install pytest httpx ruff pyyaml
pytest                        # API, model manager, subtitle and language tests
ruff check .                  # lint
ruff format --check .         # formatting check (run `ruff format .` to apply)
python -m compileall -q src tests scripts qwen_asr
```

The test suite replaces the PyTorch / Qwen3-ASR backend with an in-memory fake, so it runs on machines without a GPU or model downloads. It covers validation, auth, upload limits, decoding errors, response formats, SRT grouping and error sanitization. Real model inference requires the steps under [Run locally with uvicorn](#run-locally-with-uvicorn) on a machine with the full dependencies installed.

Validate the Compose file with `docker compose config` after editing `.env`.

## Deployment

ASR OpenAI API is a stateful model server: it needs a long-running process with several GB of RAM/VRAM, native CUDA and ffmpeg libraries, persistent model cache, and requests that can run for minutes on long audio.

- **Recommended**: a GPU virtual machine or dedicated Docker host behind a TLS-terminating reverse proxy (for example nginx or Caddy). Bind the container to `127.0.0.1` or a private network, set `API_KEY`, and keep `./models` on persistent storage so weights are downloaded once.
- **Not suitable for Vercel** (including the Hobby plan): serverless functions cannot provide a GPU, have strict memory, bundle-size and execution-duration limits, and do not keep a loaded multi-GB model in memory between requests. Use a VM, GPU container host or self-hosted Docker instead.
- Scale horizontally by running additional instances with separate model caches; a single instance handles one request at a time and does not batch across requests.

## Performance and logging

- Logs are written to stdout in `[timestamp] [logger] [level] - message` format and include model load events, device/dtype, upload size, audio duration, elapsed time and Real-Time Factor (RTF = audio duration / processing time).
- Uploaded audio is decoded to 16 kHz mono float32. Longer audio is chunked by the vendored Qwen3-ASR wrapper (up to 20 minutes per ASR chunk, or up to 3 minutes per chunk when timestamps are enabled) and merged back into one transcript and SRT document.
- Request prompts, audio contents, API keys and auth headers are never written to logs. Only the sanitized file name, duration, language and timing are logged.

## Security notes

- Set `API_KEY` for any non-local deployment; `/health` and the docs endpoints stay public.
- `/load_model` only accepts model ids or paths present in `ALLOWED_MODELS` and never enables remote code execution.
- Uploads are capped by `MAX_UPLOAD_MB`, restricted to audio extensions, decoded from a temporary file that is deleted afterwards, and the client-supplied filename is never used as a filesystem path.
- Unexpected server errors return generic messages; details go to server logs only.

## Limitations

- One model instance per process; loading a new model unloads the previous one and briefly frees memory first.
- Requests are serialized with a lock, so concurrent transcriptions queue up.
- `model` on the transcription endpoint is ignored; `/v1/models` reports the loaded model or the allowlist.
- `verbose_json` returns the same enriched JSON body as `json`; OpenAI-specific fields such as `task` or `words` are not provided.
- No streaming, translation, speaker diarization or `timestamp_granularities[]` support.
- Timestamps and SRT require loading the aligner (`use_aligner=true`) and `return_timestamps=true`.
- Subtitle grouping is heuristic (punctuation, pause, length) and may need tuning of `max_gap_sec`, `max_chars` and `split_mode` for a given language or content type.

## License and attribution

Licensed under the Apache License 2.0; see [LICENSE](LICENSE). The original `LICENSE` text is preserved.

This repository includes third-party code and depends on third-party models and libraries:

- `qwen_asr/` is vendored unmodified from the upstream Qwen3-ASR project (Copyright 2026 The Alibaba Qwen team; portions Copyright 2026 The Qwen team, Alibaba Group and the HuggingFace Inc. team; portions Copyright 2022 EleutherAI and the HuggingFace Inc. team), licensed under Apache-2.0. Original headers are kept in each file. Only the wrapper code in `src/asr_openai_api/`, tests, Docker files and documentation were written for ASR OpenAI API.
- Qwen3-ASR (0.6B / 1.7B) and Qwen3-ForcedAligner-0.6B are third-party models published by Alibaba Qwen and distributed under their own model licenses on Hugging Face.
- "OpenAI" and "OpenAI-compatible" refer to the API protocol used by OpenAI clients; this project is independent and is not affiliated with, sponsored or endorsed by OpenAI or Alibaba Qwen.

Changes relative to the original wrapper this project was derived from include: configurable API key auth, model allowlist, upload size and type validation, temporary-file audio decoding, generic error responses, lazy backend imports, ISO language code normalization, `response_format` support, CJK-aware subtitle joining, and container hardening with a non-root user and health check.
