"""Subtitle helpers: SRT timestamp formatting, CJK-aware token joining and line grouping."""

from collections.abc import Sequence
from typing import Any

_PUNCTUATION = ("。", "！", "？", ".", "!", "?")

_CJK_RANGES = (
    (0x3000, 0x303F),  # CJK symbols and punctuation
    (0x3040, 0x30FF),  # Hiragana and Katakana
    (0x3400, 0x4DBF),  # CJK Unified Ideographs Extension A
    (0x4E00, 0x9FFF),  # CJK Unified Ideographs
    (0xAC00, 0xD7AF),  # Hangul syllables
    (0xF900, 0xFAFF),  # CJK Compatibility Ideographs
    (0xFF00, 0xFFEF),  # Halfwidth and Fullwidth Forms (fullwidth punctuation)
    (0x20000, 0x2A6DF),  # CJK Unified Ideographs Extension B
)


def _is_cjk(char: str) -> bool:
    code = ord(char)
    return any(start <= code <= end for start, end in _CJK_RANGES)


def format_srt_time(seconds: float) -> str:
    """Format seconds as an SRT timestamp: ``HH:MM:SS,mmm``."""
    total_ms = max(0, int(round(seconds * 1000)))
    ms = total_ms % 1000
    total_s = total_ms // 1000
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def join_tokens(a: str, b: str) -> str:
    """Join two text fragments, omitting the space when CJK characters or punctuation are involved."""
    if not a:
        return b
    if not b:
        return a
    if _is_cjk(a[-1]) or _is_cjk(b[0]):
        return f"{a}{b}"
    return f"{a} {b}"


def group_time_stamps(
    time_stamps: Sequence[Any],
    max_gap_sec: float,
    max_chars: int,
    split_mode: str,
) -> list[dict[str, Any]]:
    """Group aligned tokens into subtitle lines.

    A new line starts when the requested split rules trigger:
    ``punctuation`` (line ends with sentence punctuation), ``pause`` (silence gap
    larger than ``max_gap_sec``) or ``length`` (line would exceed ``max_chars``;
    ``max_chars <= 0`` disables the length rule).
    """
    if not time_stamps:
        return []

    groups: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None

    for item in time_stamps:
        text = (item.text or "").strip()
        if not text:
            continue
        if cur is None:
            cur = {"start": item.start_time, "end": item.end_time, "text": text}
            continue

        gap = float(item.start_time) - float(cur["end"])
        too_far = gap > max_gap_sec
        too_long = max_chars > 0 and (len(cur["text"]) + len(text)) > max_chars
        end_sentence = any(cur["text"].endswith(p) for p in _PUNCTUATION)

        should_split = False
        if "punctuation" in split_mode and end_sentence:
            should_split = True
        if "length" in split_mode and too_long:
            should_split = True
        if "pause" in split_mode and too_far:
            should_split = True

        if should_split:
            groups.append(cur)
            cur = {"start": item.start_time, "end": item.end_time, "text": text}
        else:
            cur["text"] = join_tokens(cur["text"], text).strip()
            cur["end"] = item.end_time

    if cur is not None:
        groups.append(cur)
    return groups
