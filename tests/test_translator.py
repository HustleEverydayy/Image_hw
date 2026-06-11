"""Unit tests for _clean_translation() output sanitiser."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.translator import _clean_translation


def test_clean_strips_trailing_semicolon_bracket():
    assert _clean_translation('您感覺得!");', "original") == "您感覺得"


def test_clean_strips_curly_brace_junk():
    assert _clean_translation('衣著!!"}', "original") == "衣著"


def test_clean_strips_css_junk():
    assert _clean_translation('制 服";}', "original") == "制 服"


def test_clean_strips_translation_label_prefix():
    assert _clean_translation("TRANSLATION: 翻譯結果", "x") == "翻譯結果"


def test_clean_strips_translation_label_lowercase():
    assert _clean_translation("translation: hello", "x") == "hello"


def test_clean_strips_surrounding_double_quotes():
    assert _clean_translation('"翻譯"', "x") == "翻譯"


def test_clean_strips_surrounding_single_quotes():
    assert _clean_translation("'bonjour'", "x") == "bonjour"


def test_clean_preserves_valid_cjk():
    text = "擺脫情感依賴"
    assert _clean_translation(text, "x") == text


def test_clean_preserves_valid_latin():
    text = "Free from emotional dependency"
    assert _clean_translation(text, "x") == text


def test_clean_fallback_on_empty():
    assert _clean_translation("   ", "fallback") == "fallback"


def test_clean_fallback_on_all_junk():
    assert _clean_translation('");!}', "fallback") == "fallback"


def test_clean_does_not_strip_trailing_cjk_punct():
    text = "擺脫情感依賴。"
    assert _clean_translation(text, "x") == text


def test_clean_multiple_bracket_junk():
    assert _clean_translation('結果!!");}}', "x") == "結果"


def test_clean_colon_prefix():
    assert _clean_translation(":在家嗎", "x") == "在家嗎"


def test_clean_junk_then_content():
    # After stripping TRANSLATION: label, result may start with !"); prefix
    result = _clean_translation('!"); 在家嗎', "x")
    assert result == "在家嗎"


def test_clean_asterisk_prefix():
    assert _clean_translation("*** 翻譯", "x") == "翻譯"


def test_clean_dash_prefix():
    assert _clean_translation("- 結果", "x") == "結果"


def test_clean_gt_prefix():
    assert _clean_translation("> 回答", "x") == "回答"
