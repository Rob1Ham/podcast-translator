"""Tests for source languages written without spaces (Chinese, Japanese, Cantonese) and CJK number parity."""
from __future__ import annotations

from podcast_translator.config import is_unspaced_lang
from podcast_translator.transcribe import (
    boundary_after,
    count_spoken_words,
    ends_clause,
    ends_sentence,
    join_asr_words,
)
from podcast_translator.validate import extract_locale_numbers


def _pieces(raw: list[str]) -> list[dict]:
    """Build word records the way transcribe_episode stores Whisper's word pieces."""
    return [{"word": r.strip(), "space_before": r[:1].isspace()} for r in raw]


# Word pieces exactly as whisper-large-v3-turbo (mlx-audio) returned them for a synthetic Mandarin clip
ZH_WHISPER_PIECES = [
    "B", "log", "stream", "的", "研", "究", "人", "员", "提", "出", "了", "S", "hr", "ink", "签", "名", "方", "案,",
    "比", "特", "币", "用", "的是", "Pro", "of", " of", " Work,", "曲", "线", "是", "SE", "C", "25", "6", "K", "1,",
    "我们", "需要", "两", "万", "个", "区", "块", "吗?",
]
# ...and the transcript Whisper itself produced for that clip
ZH_WHISPER_TEXT = "Blogstream的研究人员提出了Shrink签名方案,比特币用的是Proof of Work,曲线是SEC256K1,我们需要两万个区块吗?"


# Word pieces whisper-large-v3-turbo returned for a synthetic Thai clip: down to single letters and vowel marks
TH_WHISPER_PIECES = [
    "บ", "ิ", "ต", "ค", "อย", "ก", "ำ", "ล", "ั", "ง", "พ", "ระ", "เช", "ิ", "น", "ก", "ั", "บ", "ภ", "ั", "ย", "ค",
    "ุ", "บ", "ค", "าม", "จ", "าก", "ค", "อ", "ม", "พ", "ิ", "ว", "เต", "ิ", "บ", "ว", "อน", "ต", "ำ", "น", "ั", "ก",
    "ว", "ิ", "จ", "ั", "ย", "ข", "อง", " บ", "ล", "า", "ด", "ส", "ต", "ร", "ี", "ม", "เส", "น", "อ", "ร", "ู", "ป",
    "แ", "บ", "บ", "ล", "าย", "เซ", "็", "น", "ให", "ม", "่", "ช", "ื่", "อ", " ช", "ร", "ิ", "ง", "ส", "์", "ใ", "น",
    "ป", "ี", " 2024", " เรา", "ต", "้", "อง", "ใช", "้", " 20,", "000", " ล", "อ", "บ", "เพ", "ื่", "อ", "ย", "้",
    "าย", "เร", "ี", "ย", "น", "ห", "ร", "ื", "อ", "ไม", "่", " น", "ั", "ก", "ค", "ุ", "ด", "ค", "ิ", "ด", "อย",
    "่", "าง", "ไร",
]
TH_WHISPER_TEXT = (
    "บิตคอยกำลังพระเชินกับภัยคุบคามจากคอมพิวเติบวอนตำนักวิจัยของ บลาดสตรีมเสนอรูปแบบลายเซ็นใหม่ชื่อ ชริงส์ในปี 2024 "
    "เราต้องใช้ 20,000 ลอบเพื่อย้ายเรียนหรือไม่ นักคุดคิดอย่างไร"
)


def test_unspaced_language_set() -> None:
    assert is_unspaced_lang("zh") and is_unspaced_lang("zh-TW") and is_unspaced_lang("ja") and is_unspaced_lang("yue")
    assert not is_unspaced_lang("ko") and not is_unspaced_lang("de") and not is_unspaced_lang("en")


def test_join_reproduces_whisper_text_for_chinese() -> None:
    assert join_asr_words(_pieces(ZH_WHISPER_PIECES), "zh") == ZH_WHISPER_TEXT


def test_join_japanese_has_no_spaces_between_characters() -> None:
    raw = ["ビ", "ット", "コ", "イ", "ン", "は", "量", "子", "コ", "ンピ", "ュ", "ー", "タ", "です。"]
    assert join_asr_words(_pieces(raw), "ja") == "ビットコインは量子コンピュータです。"


def test_join_spaced_languages_unchanged() -> None:
    ko = ["비트코인은", " 양자", " 컴퓨터의", " 위협에"]
    de = ["Bitcoin", " ist", " sicher."]
    assert join_asr_words(_pieces(ko), "ko") == "비트코인은 양자 컴퓨터의 위협에"
    assert join_asr_words(_pieces(de), "de") == "Bitcoin ist sicher."


def test_full_width_sentence_and_clause_marks() -> None:
    for word in ("sicher.", "really?", "しました。", "吗？", "です！"):
        assert ends_sentence(word), word
    for word in ("also,", "note:", "我们，", "まず、", "以及；"):
        assert ends_clause(word), word
    for word in ("比特币", "コイン", "Bitcoin"):
        assert not ends_sentence(word) and not ends_clause(word), word


def test_spoken_word_count_for_reference_clips() -> None:
    assert count_spoken_words("Bitcoin ist eine sichere Sache", "de") == 5
    assert count_spoken_words("비트코인은 양자 컴퓨터의 위협에 직면해 있습니다", "ko") == 6
    # 26 Chinese characters is a 9-second sentence: it must land inside the 8-40 word window, not count as 1 word
    zh = "比特币面临量子计算的威胁研究人员提出了新的签名方案我们怎么看"
    assert 8 <= count_spoken_words(zh, "zh") <= 40
    assert count_spoken_words("Blockstream提出了SHRINCS", "zh") == 2 + 2  # two Latin words + 3 characters / 1.5


def test_numbers_glued_to_cjk_characters() -> None:
    assert extract_locale_numbers("比特币在2024年减半", "zh") == {"2024"}
    assert extract_locale_numbers("２０２４年に半減期", "ja") == {"2024"}
    assert extract_locale_numbers("2024년 반감기", "ko") == {"2024"}


def test_cjk_myriad_multipliers() -> None:
    assert extract_locale_numbers("我们需要2万个区块", "zh") == {"20000"}
    assert extract_locale_numbers("1.5亿美元", "zh") == {"150000000"}
    assert extract_locale_numbers("1億5000万円", "ja") == {"100000000", "50000000"}
    assert extract_locale_numbers("2만 블록이 필요할까요", "ko") == {"20000"}
    assert extract_locale_numbers("我们需要2万个区块", "zh") == extract_locale_numbers("we need 20,000 blocks", "en")


def test_digits_glued_to_latin_letters_still_ignored() -> None:
    assert extract_locale_numbers("secp256k1 and BIP32", "en") == set()
    assert extract_locale_numbers("使用secp256k1曲线", "zh") == set()
    assert extract_locale_numbers("P-521 curve", "en") == {"521"}


def test_malformed_token_before_multiplier_does_not_raise() -> None:
    assert extract_locale_numbers("版本1.2.3万", "zh") == {"1.2.3"}


def test_join_reproduces_whisper_text_for_thai() -> None:
    assert join_asr_words(_pieces(TH_WHISPER_PIECES), "th") == TH_WHISPER_TEXT
    assert extract_locale_numbers(TH_WHISPER_TEXT, "th") == {"2024", "20000"}


def test_thai_space_is_a_clause_break() -> None:
    words = _pieces(TH_WHISPER_PIECES)
    breaks = [i for i in range(len(words) - 1) if boundary_after(words[i], words[i + 1], "th")[1]]
    # every space Whisper wrote is a clause break, and the comma inside 20,000 is not
    spaced = [i - 1 for i in range(1, len(words)) if words[i]["space_before"]]
    assert breaks == spaced
    assert not any(boundary_after(words[i], words[i + 1], "th")[0] for i in range(len(words) - 1))
    # a space before the next piece means nothing in Chinese (it only separates English words there)
    assert boundary_after({"word": "Proof"}, {"word": "of", "space_before": True}, "zh") == (False, False)


def test_mark_inside_a_split_number_is_not_a_boundary() -> None:
    assert boundary_after({"word": "20,"}, {"word": "000"}, "th") == (False, False)
    assert boundary_after({"word": "1."}, {"word": "5亿"}, "zh") == (False, False)
    assert boundary_after({"word": "2万个区块,"}, {"word": "然后"}, "zh") == (False, True)
    assert boundary_after({"word": "しました。"}, {"word": "研"}, "ja") == (True, False)
    # spaced languages keep the punctuation-only rule, lists of numbers included
    assert boundary_after({"word": "3,"}, {"word": "4"}, "en") == (False, True)


def test_thai_reference_clip_word_count() -> None:
    # about 33 English words of speech: inside the 8-40 window (it counted 63 at 2 characters per word)
    assert 25 <= count_spoken_words(TH_WHISPER_TEXT, "th") <= 40


def test_numbers_glued_to_thai_characters() -> None:
    # from a real Thai livestream transcript: the number runs straight into the next word
    assert extract_locale_numbers("เขาจ่ายกัน 0.1มันก็ทำให้ค่า", "th") == {"0.1"}
    assert extract_locale_numbers("ปี2024เราต้องใช้", "th") == {"2024"}
