"""Stage 5: Deterministic script validator (ID bijection, glossary rules, TTS hygiene, locale numbers)."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

from podcast_translator.config import default_number_separators

SMALL_NUMBER_WORDS_BY_LANG: dict[str, dict[str, str]] = {
    "en": {
        "two": "2", "three": "3", "four": "4", "five": "5",
        "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11",
        "twelve": "12", "thirteen": "13", "fourteen": "14", "fifteen": "15", "sixteen": "16",
        "seventeen": "17", "eighteen": "18", "nineteen": "19", "twenty": "20",
    },
    "de": {
        "zwei": "2", "drei": "3", "vier": "4", "fünf": "5",
        "sechs": "6", "sieben": "7", "acht": "8", "neun": "9", "zehn": "10", "elf": "11",
        "zwölf": "12", "dreizehn": "13", "vierzehn": "14", "fünfzehn": "15",
        "sechzehn": "16", "siebzehn": "17", "achtzehn": "18", "neunzehn": "19", "zwanzig": "20",
    },
    "es": {
        "dos": "2", "tres": "3", "cuatro": "4", "cinco": "5",
        "seis": "6", "siete": "7", "ocho": "8", "nueve": "9", "diez": "10",
        "once": "11", "doce": "12", "trece": "13", "catorce": "14", "quince": "15", "veinte": "20",
    },
    "fr": {
        "deux": "2", "trois": "3", "quatre": "4", "cinq": "5",
        "six": "6", "sept": "7", "huit": "8", "neuf": "9", "dix": "10",
        "onze": "11", "douze": "12", "treize": "13", "quatorze": "14", "quinze": "15", "vingt": "20",
    },
    "pt": {
        "dois": "2", "duas": "2", "três": "3", "quatro": "4", "cinco": "5",
        "seis": "6", "sete": "7", "oito": "8", "nove": "9", "dez": "10", "doze": "12", "vinte": "20",
    },
    "it": {
        "due": "2", "tre": "3", "quattro": "4", "cinque": "5",
        "sei": "6", "sette": "7", "otto": "8", "nove": "9", "dieci": "10", "dodici": "12", "venti": "20",
    },
}


# CJK ideographs, kana, Hangul and the Thai, Lao and Burmese scripts are word characters to `\b`, so a digit
# glued to one (2024年, 2万, 2만, 0.1มัน) never matched. Numbers are bounded by OTHER word characters instead, which
# still skips P521, BIP32 and secp256k1.
_UNSPACED_SCRIPT_CHARS = (
    "\u0e00-\u0e7f\u0e80-\u0eff\u1000-\u109f"  # Thai, Lao, Myanmar
    "\u1100-\u11ff\u3040-\u30ff\u3130-\u318f\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af\uf900-\ufaff"  # CJK
)
_NUMBER_RE = re.compile(rf"(?<![^\W{_UNSPACED_SCRIPT_CHARS}])\d+(?:[.,]\d+)*(?![^\W{_UNSPACED_SCRIPT_CHARS}])")

# Chinese, Japanese and Korean count large numbers in myriads: 2万 = 20,000; 1.5亿 = 150,000,000
CJK_MULTIPLIERS: dict[str, int] = {
    "千": 10**3, "천": 10**3,
    "万": 10**4, "萬": 10**4, "만": 10**4,
    "亿": 10**8, "億": 10**8, "억": 10**8,
    "兆": 10**12, "조": 10**12,
}
_MULTIPLIER_RE = re.compile(r"\s?([" + "".join(CJK_MULTIPLIERS) + r"])")

# Full-width digits (０-９) and full-width full stop, as Japanese text sometimes writes them
_FULLWIDTH_DIGITS = str.maketrans("０１２３４５６７８９．", "0123456789.")


def _scaled(canonical: str, multiplier: int) -> str:
    try:
        value = Decimal(canonical) * multiplier
    except InvalidOperation:  # a version-like token such as 1.2.3
        return canonical
    return str(int(value)) if value == value.to_integral_value() else format(value.normalize(), "f")


@dataclass
class ValidationReport:
    chapter_id: str
    utterances_checked: int
    voiced_count: int
    dropped_count: int
    errors: list[str]
    warnings: list[str]

    @property
    def passed(self) -> bool:
        return len(self.errors) == 0


def extract_locale_numbers(
    text: str,
    lang_code: str,
    ignore_patterns: list[str] | None = None,
    thousands_sep: str | None = None,
    decimal_sep: str | None = None,
) -> set[str]:
    """Extract canonical numeric values ('12500', '91.5', '12') across locale conventions."""
    cleaned = text
    for pat in ignore_patterns or []:
        cleaned = re.sub(pat, " ", cleaned, flags=re.I)

    t_sep, d_sep = default_number_separators(lang_code)
    if thousands_sep is not None:
        t_sep = thousands_sep
    if decimal_sep is not None:
        d_sep = decimal_sep

    nums: set[str] = set()
    esc_t = re.escape(t_sep)
    thousands_re = re.compile(rf"^\d{{1,3}}(?:{esc_t}\d{{3}})+$")

    cleaned = cleaned.translate(_FULLWIDTH_DIGITS)
    for m in _NUMBER_RE.finditer(cleaned):
        tok = m.group(0)
        if thousands_re.match(tok):
            canonical = tok.replace(t_sep, "")
        else:
            canonical = tok.replace(t_sep, "").replace(d_sep, ".") if t_sep != d_sep else tok
        mult = _MULTIPLIER_RE.match(cleaned, m.end())
        nums.add(_scaled(canonical, CJK_MULTIPLIERS[mult.group(1)]) if mult else canonical)

    base_lang = lang_code.lower().split("-")[0]
    for word, digit in SMALL_NUMBER_WORDS_BY_LANG.get(base_lang, {}).items():
        if re.search(rf"\b{re.escape(word)}\b", cleaned, re.I):
            nums.add(digit)
    return nums


def validate_chapter_files(
    chapter_id: str,
    utts_path: Path,
    script_path: Path,
    show_cfg: dict,
    glossary_cfg: dict,
) -> ValidationReport:
    """Validate ID bijection, glossary term compliance, target_tts phonetic hygiene, and numeric parity."""
    utts = [json.loads(line) for line in utts_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    scripts = [json.loads(line) for line in script_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    errors: list[str] = []
    warnings: list[str] = []

    utt_ids = [u["utt_id"] for u in utts]
    scr_ids = [s["utt_id"] for s in scripts]
    if utt_ids != scr_ids:
        errors.append(
            f"[{chapter_id}] ID bijection mismatch: utterances has {len(utt_ids)} IDs vs script {len(scr_ids)} IDs"
        )

    source_lang = show_cfg["show"]["source_language"]
    target_lang = show_cfg["show"]["target_language"]
    ignore_num_pats = glossary_cfg.get("ignore_number_patterns", [])
    raw_forbidden = glossary_cfg.get("forbidden_tts_patterns", [r"\^", r"\b\d+\b"])
    forbidden_pats = [(re.compile(p), f"Forbidden pattern /{p}/ in target_tts") for p in raw_forbidden]
    terms = glossary_cfg.get("terms", [])

    voiced = 0
    dropped = 0
    for u, s in zip(utts, scripts):
        uid = s["utt_id"]
        if s.get("action") == "drop":
            dropped += 1
            continue
        voiced += 1

        src = u.get("source_text", "").strip()
        disp = s.get("target_display", "").strip()
        tts = s.get("target_tts", "").strip()

        if not disp or not tts:
            errors.append(f"[{uid}] Empty target_display or target_tts")
            continue

        for pat, msg in forbidden_pats:
            if pat.search(tts):
                errors.append(f"[{uid}] {msg}: '{tts}'")

        for term in terms:
            if term.get("scope") != "always" or term.get("enforce") != "strict":
                continue
            triggers = term.get("source_triggers") or []
            if any(re.search(pat, src, re.I) for pat in triggers):
                canonical = term.get("target_display")
                allowed = term.get("target_allowed") or ([canonical] if canonical else [])
                if allowed and not any(a in disp for a in allowed):
                    errors.append(
                        f"[{uid}] Glossary term '{term['id']}' triggered in source ('{src}') "
                        f"but none of {allowed} found in target_display ('{disp}')"
                    )

        src_nums = extract_locale_numbers(src, source_lang, ignore_patterns=ignore_num_pats)
        tgt_nums = extract_locale_numbers(disp, target_lang, ignore_patterns=ignore_num_pats)
        if src_nums != tgt_nums:
            warnings.append(
                f"[{uid}] Numeric set check: source={sorted(src_nums)} vs target={sorted(tgt_nums)} | '{disp}'"
            )

        slot_s = (s["t_end_ms"] - s["t_start_ms"] + min(800, s.get("pause_after_ms", 0))) / 1000.0
        est_s = len(disp) / 16.5
        if slot_s > 0.2 and est_s > slot_s * 1.35:
            warnings.append(
                f"[{uid}] Length advisory: est {est_s:.1f}s vs original slot {slot_s:.1f}s ({est_s / slot_s:.2f}x)"
            )

    return ValidationReport(
        chapter_id=chapter_id,
        utterances_checked=len(scripts),
        voiced_count=voiced,
        dropped_count=dropped,
        errors=errors,
        warnings=warnings,
    )
