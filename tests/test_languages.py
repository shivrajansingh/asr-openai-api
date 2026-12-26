import pytest

from asr_openai_api.core.languages import SUPPORTED_LANGUAGES, UnsupportedLanguageError, resolve_language


@pytest.mark.parametrize("value", ["auto", "AUTO", "", "  ", "detect", None])
def test_resolve_language_auto(value):
    assert resolve_language(value) is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("en", "English"),
        ("EN", "English"),
        ("english", "English"),
        ("zh", "Chinese"),
        ("yue", "Cantonese"),
        ("ja", "Japanese"),
        ("ko", "Korean"),
        ("fil", "Filipino"),
        ("fa", "Persian"),
        ("  German  ", "German"),
    ],
)
def test_resolve_language_aliases(value, expected):
    assert resolve_language(value) == expected


def test_resolve_language_every_supported_name():
    for language in SUPPORTED_LANGUAGES:
        assert resolve_language(language) == language
        assert resolve_language(language.lower()) == language


def test_resolve_language_rejects_unknown():
    with pytest.raises(UnsupportedLanguageError):
        resolve_language("klingon")
