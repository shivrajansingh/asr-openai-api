#!/usr/bin/env python3
"""End-to-end smoke test for a running ASR OpenAI API instance.

Uses only the Python standard library. Generates a short tone WAV when no audio
file is supplied, loads the model through POST /load_model, then calls
POST /v1/audio/transcriptions and prints the result.

Examples:
    python scripts/smoke_test.py
    python scripts/smoke_test.py --base-url http://127.0.0.1:8000 --api-key "$API_KEY"
    python scripts/smoke_test.py --skip-load --audio samples/alex-interview.wav
"""

import argparse
import io
import json
import math
import os
import struct
import sys
import urllib.error
import urllib.request
import uuid
import wave
from pathlib import Path

DEFAULT_MODEL = "Qwen/Qwen3-ASR-0.6B"


def make_tone_wav(duration_sec: float = 1.0, sample_rate: int = 16000, frequency: float = 440.0) -> bytes:
    frames = bytearray()
    for index in range(int(duration_sec * sample_rate)):
        sample = int(12000 * math.sin(2 * math.pi * frequency * index / sample_rate))
        frames += struct.pack("<h", sample)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(bytes(frames))
    return buffer.getvalue()


def request_json(url: str, api_key: str, payload=None, timeout: int = 60) -> dict:
    data = None
    headers = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    request = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def post_multipart(url: str, api_key: str, fields: dict, file_field: str, filename: str, content: bytes, timeout: int):
    boundary = f"----asr-openai-api-{uuid.uuid4().hex}"
    body = bytearray()
    for name, value in fields.items():
        body += f"--{boundary}\r\n".encode()
        body += f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode()
        body += f"{value}\r\n".encode()
    body += f"--{boundary}\r\n".encode()
    body += f'Content-Disposition: form-data; name="{file_field}"; filename="{filename}"\r\n'.encode()
    body += b"Content-Type: application/octet-stream\r\n\r\n"
    body += content
    body += f"\r\n--{boundary}--\r\n".encode()

    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, data=bytes(body), headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read().decode("utf-8")
        content_type = response.headers.get("Content-Type", "")
    if "application/json" in content_type:
        return json.loads(raw)
    return {"text": raw}


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke test a running ASR OpenAI API server.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--api-key", default=os.environ.get("API_KEY", ""))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument(
        "--audio", type=Path, help="Audio file to transcribe. A 1-second test tone is generated if omitted."
    )
    parser.add_argument("--language", default="auto", help="Language name, ISO code such as 'en', or 'auto'.")
    parser.add_argument("--skip-load", action="store_true", help="Skip POST /load_model (model already loaded).")
    parser.add_argument("--load-timeout", type=int, default=1800, help="Seconds to wait for model download/loading.")
    parser.add_argument("--timeout", type=int, default=600, help="Seconds to wait for transcription.")
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")

    try:
        health = request_json(f"{base_url}/health", args.api_key)
        print("health:", json.dumps(health))

        if not args.skip_load:
            print(f"loading model {args.model} (first run downloads weights, this can take a while)...")
            loaded = request_json(
                f"{base_url}/load_model",
                args.api_key,
                payload={"model_id": args.model},
                timeout=args.load_timeout,
            )
            print("load_model:", json.dumps(loaded))

        if args.audio is not None:
            filename = args.audio.name
            content = args.audio.read_bytes()
        else:
            filename = "sample-tone.wav"
            content = make_tone_wav()

        result = post_multipart(
            f"{base_url}/v1/audio/transcriptions",
            args.api_key,
            fields={"language": args.language, "response_format": "json"},
            file_field="file",
            filename=filename,
            content=content,
            timeout=args.timeout,
        )
        print("transcription:", json.dumps(result, ensure_ascii=False, indent=2))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        print(f"HTTP {exc.code}: {body}", file=sys.stderr)
        return 1
    except urllib.error.URLError as exc:
        print(f"Could not reach {base_url}: {exc.reason}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
