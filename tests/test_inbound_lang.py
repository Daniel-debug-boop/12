"""Tests for inbound translation language handling (no real models)."""

from aivoice.inbound import _LANG_NAMES, _same_language


def test_lang_names_covers_common_codes():
    for code in ("en", "ur", "hi", "es", "fr", "de", "it", "pt", "ja", "zh", "ar", "ru", "tr"):
        assert code in _LANG_NAMES
        assert _LANG_NAMES[code] and isinstance(_LANG_NAMES[code], str)


def test_same_language_code_to_code():
    assert _same_language("en", "en") is True
    assert _same_language("es", "es") is True
    assert _same_language("en", "es") is False


def test_same_language_code_to_name():
    assert _same_language("en", "english") is True
    assert _same_language("en", "English") is True
    assert _same_language("es", "spanish") is True
    assert _same_language("en", "spanish") is False


def test_lang_names_resolve_to_full_name():
    # InboundPipeline resolves a code to its full name for the LLM prompt.
    for code, name in _LANG_NAMES.items():
        resolved = _LANG_NAMES.get(code, code)
        assert resolved == name
        # Already-a-name falls back to the input unchanged.
        assert _LANG_NAMES.get(name, name) == name
