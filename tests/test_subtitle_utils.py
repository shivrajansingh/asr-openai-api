from types import SimpleNamespace

from asr_openai_api.services.subtitle_utils import format_srt_time, group_time_stamps, join_tokens


def _items(*rows):
    return [SimpleNamespace(text=text, start_time=start, end_time=end) for text, start, end in rows]


def test_format_srt_time_basic():
    assert format_srt_time(0) == "00:00:00,000"
    assert format_srt_time(1.5) == "00:00:01,500"
    assert format_srt_time(61.25) == "00:01:01,250"
    assert format_srt_time(3661.007) == "01:01:01,007"


def test_format_srt_time_negative_is_clamped():
    assert format_srt_time(-3.2) == "00:00:00,000"


def test_join_tokens_latin_adds_space():
    assert join_tokens("Hello", "world") == "Hello world"
    assert join_tokens("", "world") == "world"
    assert join_tokens("Hello", "") == "Hello"


def test_join_tokens_cjk_has_no_space():
    assert join_tokens("你好", "世界") == "你好世界"
    assert join_tokens("Hello", "世界") == "Hello世界"
    assert join_tokens("世界", "Hello") == "世界Hello"


def test_join_tokens_kana_and_hangul():
    assert join_tokens("こんにちは", "世界") == "こんにちは世界"
    assert join_tokens("안녕하세요", "세계") == "안녕하세요세계"


def test_join_tokens_fullwidth_punctuation():
    assert join_tokens("你好，", "世界") == "你好，世界"


def test_group_time_stamps_empty():
    assert group_time_stamps([], 0.6, 40, "split_by_punctuation_or_pause_or_length") == []


def test_group_time_stamps_splits_on_pause():
    items = _items(("Hello", 0.0, 0.5), ("world", 0.6, 1.0), ("Again", 2.0, 2.5))
    groups = group_time_stamps(items, 0.6, 0, "pause")
    assert [g["text"] for g in groups] == ["Hello world", "Again"]
    assert groups[0]["start"] == 0.0
    assert groups[0]["end"] == 1.0
    assert groups[1]["start"] == 2.0


def test_group_time_stamps_splits_on_punctuation():
    items = _items(("Hello.", 0.0, 0.5), ("Next", 0.6, 1.0), ("line", 1.1, 1.5))
    groups = group_time_stamps(items, 5.0, 0, "punctuation")
    assert [g["text"] for g in groups] == ["Hello.", "Next line"]


def test_group_time_stamps_splits_on_length():
    items = _items(("Hello", 0.0, 0.5), ("beautiful", 0.6, 1.0), ("world", 1.1, 1.5))
    groups = group_time_stamps(items, 5.0, 10, "length")
    assert [g["text"] for g in groups] == ["Hello", "beautiful", "world"]


def test_group_time_stamps_length_zero_disables_length_split():
    items = _items(("Hello", 0.0, 0.5), ("beautiful", 0.6, 1.0), ("world", 1.1, 1.5))
    groups = group_time_stamps(items, 5.0, 0, "length")
    assert [g["text"] for g in groups] == ["Hello beautiful world"]


def test_group_time_stamps_skips_blank_tokens():
    items = _items((" ", 0.0, 0.1), ("Hi", 0.2, 0.4), ("", 0.5, 0.6))
    groups = group_time_stamps(items, 1.0, 0, "pause")
    assert [g["text"] for g in groups] == ["Hi"]


def test_group_time_stamps_cjk_punctuation_and_pause():
    items = _items(("你好", 0.0, 0.3), ("世界。", 0.35, 0.7), ("再见", 0.75, 1.0))
    groups = group_time_stamps(items, 1.0, 0, "split_by_punctuation_or_pause_or_length")
    assert [g["text"] for g in groups] == ["你好世界。", "再见"]
