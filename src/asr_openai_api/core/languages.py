"""Language name handling for the transcription endpoint.

Qwen3-ASR expects canonical English language names (for example ``English`` or
``Chinese``). OpenAI clients usually send ISO-639-1 codes (``en``, ``zh``), so the
API accepts either form and normalizes it before calling the model.
"""

SUPPORTED_LANGUAGES = (
    "Chinese",
    "English",
    "Cantonese",
    "Arabic",
    "German",
    "French",
    "Spanish",
    "Portuguese",
    "Indonesian",
    "Italian",
    "Korean",
    "Russian",
    "Thai",
    "Vietnamese",
    "Japanese",
    "Turkish",
    "Hindi",
    "Malay",
    "Dutch",
    "Swedish",
    "Danish",
    "Finnish",
    "Polish",
    "Czech",
    "Filipino",
    "Persian",
    "Greek",
    "Romanian",
    "Hungarian",
    "Macedonian",
)

LANGUAGE_ALIASES = {
    "zh": "Chinese",
    "cmn": "Chinese",
    "en": "English",
    "yue": "Cantonese",
    "ar": "Arabic",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "pt": "Portuguese",
    "id": "Indonesian",
    "it": "Italian",
    "ko": "Korean",
    "ru": "Russian",
    "th": "Thai",
    "vi": "Vietnamese",
    "ja": "Japanese",
    "tr": "Turkish",
    "hi": "Hindi",
    "ms": "Malay",
    "nl": "Dutch",
    "sv": "Swedish",
    "da": "Danish",
    "fi": "Finnish",
    "pl": "Polish",
    "cs": "Czech",
    "tl": "Filipino",
    "fil": "Filipino",
    "fa": "Persian",
    "el": "Greek",
    "ro": "Romanian",
    "hu": "Hungarian",
    "mk": "Macedonian",
}

AUTO_LANGUAGE_VALUES = frozenset({"", "auto", "detect"})


class UnsupportedLanguageError(ValueError):
    """Raised when a requested language is not supported by Qwen3-ASR."""


def resolve_language(value: str | None) -> str | None:
    """Return the canonical language name, or ``None`` for automatic detection."""
    raw = (value or "").strip()
    if raw.lower() in AUTO_LANGUAGE_VALUES:
        return None

    canonical = LANGUAGE_ALIASES.get(raw.lower())
    if canonical is not None:
        return canonical

    for language in SUPPORTED_LANGUAGES:
        if language.lower() == raw.lower():
            return language

    raise UnsupportedLanguageError(
        f"Unsupported language '{raw[:40]}'. Use 'auto', an ISO-639-1 code such as 'en', "
        f"or one of: {', '.join(SUPPORTED_LANGUAGES)}."
    )
