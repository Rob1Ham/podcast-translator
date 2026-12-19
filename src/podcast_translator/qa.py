"""5-Gate Automated Audio QA: DSP boundary/glitch checks, glossary-aware WER/CER, ECAPA, and Lang-ID."""
from __future__ import annotations

import re
import numpy as np
from scipy import signal

_EN_SMALL = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
    "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_EN_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}


def int_to_english_words(n: int) -> str:
    if n == 0:
        return "zero"
    inv_small = {v: k for k, v in _EN_SMALL.items()}
    inv_tens = {v: k for k, v in _EN_TENS.items()}

    def under_1000(x: int) -> list[str]:
        out: list[str] = []
        if x >= 100:
            out.extend([inv_small[x // 100], "hundred"])
            x %= 100
        if x >= 20:
            out.append(inv_tens[(x // 10) * 10])
            if x % 10:
                out.append(inv_small[x % 10])
        elif x > 0:
            out.append(inv_small[x])
        return out

    parts: list[str] = []
    if n >= 1_000_000:
        parts.extend(under_1000(n // 1_000_000) + ["million"])
        n %= 1_000_000
    if n >= 1000:
        parts.extend(under_1000(n // 1000) + ["thousand"])
        n %= 1000
    if n > 0:
        parts.extend(under_1000(n))
    return " ".join(parts)


def build_phonetic_equivalences(glossary_cfg: dict | None = None, episode_cfg: dict | None = None) -> dict[str, str]:
    """Build dynamic display <-> phonetic equivalence table from glossary.toml and episode.toml speakers."""
    eq: dict[str, str] = {}
    if glossary_cfg:
        for term in glossary_cfg.get("terms", []):
            disp = term.get("target_display", "").strip().lower()
            tts = term.get("target_tts", "").strip().lower()
            if disp and tts and disp != tts:
                clean_tts = re.sub(r"[^a-z0-9\s]", " ", tts)
                clean_tts = " ".join(clean_tts.split())
                eq[disp] = clean_tts
                # Also map unhyphenated/unspaced form (e.g. "p-521" -> "p521", "bip 32" -> "bip32")
                compact = re.sub(r"[\s\-]+", "", disp)
                if compact and compact != disp:
                    eq[compact] = clean_tts
    if episode_cfg:
        for sp in episode_cfg.get("speakers", []):
            name = sp.get("name", "").strip().lower()
            tts_name = sp.get("tts_name", "").strip().lower()
            if name and tts_name and name != tts_name:
                eq[name] = re.sub(r"[^a-z0-9\s]", " ", tts_name).strip()
    return eq


_EN_ORDINALS = {
    "first": "one", "second": "two", "third": "three", "fourth": "four",
    "fifth": "five", "sixth": "six", "seventh": "seven", "eighth": "eight",
    "ninth": "nine", "tenth": "ten", "twelfth": "twelve", "sixteenth": "sixteen",
    "twentieth": "twenty", "thirty-second": "thirty two", "sixty-fourth": "sixty four",
}


def normalize_for_wer(
    text: str,
    target_lang: str = "en",
    equivalences: dict[str, str] | None = None,
) -> list[str]:
    """Canonicalize display/TTS scripts and Whisper ASR transcripts into comparable word tokens."""
    t = text.lower()
    base_lang = target_lang.lower().split("-")[0]

    # Split attached letter+digit tokens like "P521" -> "p 521" or "BIP32" -> "bip 32" after custom glossary replacements
    if equivalences:
        for k in sorted(equivalences, key=len, reverse=True):
            t = t.replace(k, f" {equivalences[k]} ")

    if base_lang == "en":
        for ord_word, card_word in sorted(_EN_ORDINALS.items(), key=lambda kv: len(kv[0]), reverse=True):
            t = re.sub(rf"\b{re.escape(ord_word)}\b", card_word, t)
        t = re.sub(r"(\d),(\d{3})\b", r"\1\2", t)
        t = re.sub(r"(\d+)\.(\d+)", r"\1 point \2", t)
        t = re.sub(r"(\d+)\s*%", r"\1 percent", t)
        t = re.sub(r"\b(\d+)(?:st|nd|rd|th)\b", lambda m: int_to_english_words(int(m.group(1))), t)
        t = re.sub(r"([a-z])(\d)", r"\1 \2", t)
        t = re.sub(r"(\d)([a-z])", r"\1 \2", t)
        t = re.sub(
            r"\b\d+\b",
            lambda m: int_to_english_words(int(m.group(0))) if int(m.group(0)) < 10_000_000 else m.group(0),
            t,
        )

    t = re.sub(r"[^\w\s]", " ", t, flags=re.UNICODE)
    stop_fillers = {"and"} if base_lang == "en" else set()
    return [w for w in t.split() if w and w not in stop_fillers]


def edit_distance(a: list[str] | str, b: list[str] | str) -> int:
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[m]


def resample_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    if sr == 16000:
        return wav.astype(np.float32)
    g = int(np.gcd(sr, 16000))
    return signal.resample_poly(wav, 16000 // g, sr // g).astype(np.float32)


def gate1_and_gate5_dsp(wav: np.ndarray, sr: int, slot_s: float = 5.0) -> dict:
    """Gate 1 (mid-phoneme cutoff & internal babble silence) + Gate 5 (clipping, DC, clicks, HF screech)."""
    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0
    dc = float(np.abs(np.mean(wav))) if len(wav) else 0.0
    max_jump = float(np.max(np.abs(np.diff(wav)))) if len(wav) > 1 else 0.0

    tail_n = max(1, int(0.035 * sr))
    tail_rms_db = float(10.0 * np.log10(np.mean(wav[-tail_n:].astype(np.float64) ** 2) + 1e-12))

    hop = max(1, int(0.02 * sr))
    nf = len(wav) // hop
    if nf >= 5:
        frames = wav[: nf * hop].reshape(nf, hop)
        fdb = 10.0 * np.log10(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
        thresh = max(-45.0, float(np.percentile(fdb, 90)) - 24.0)
        voiced_idx = np.where(fdb > thresh)[0]
        if len(voiced_idx) >= 2:
            voiced_dur_s = (voiced_idx[-1] - voiced_idx[0] + 1) * 0.02
            gaps = np.diff(voiced_idx) * 0.02
            max_internal_gap_s = float(np.max(gaps)) if len(gaps) else 0.0
        else:
            voiced_dur_s = len(wav) / max(1, sr)
            max_internal_gap_s = 0.0
    else:
        voiced_dur_s = len(wav) / max(1, sr)
        max_internal_gap_s = 0.0

    if len(wav) >= 256:
        freqs, psd = signal.welch(wav.astype(np.float64), fs=sr, nperseg=min(2048, len(wav)))
        mid_e = float(np.mean(psd[(freqs >= 300) & (freqs <= 4000)]) + 1e-15)
        hf_mask = freqs >= 10000
        hf_ratio_db = float(10.0 * np.log10((float(np.mean(psd[hf_mask])) + 1e-15) / mid_e)) if np.any(hf_mask) else -30.0
    else:
        hf_ratio_db = -30.0

    truncated = tail_rms_db > -28.0
    babble_gap = max_internal_gap_s > 1.15
    clipped = peak >= 0.999
    click = max_jump > 0.68
    screech = hf_ratio_db > -2.0

    return {
        "voiced_dur_s": round(voiced_dur_s, 3),
        "voiced_slot_ratio": round(voiced_dur_s / max(slot_s, 0.1), 3),
        "tail_35ms_rms_db": round(tail_rms_db, 2),
        "max_internal_gap_s": round(max_internal_gap_s, 3),
        "raw_peak": round(peak, 4),
        "dc_offset": round(dc, 5),
        "max_sample_jump": round(max_jump, 4),
        "hf_10k_ratio_db": round(hf_ratio_db, 2),
        "gate1_pass": not (truncated or babble_gap),
        "gate5_pass": not (clipped or dc > 0.01 or click or screech),
    }
