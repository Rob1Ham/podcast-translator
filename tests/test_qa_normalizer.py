"""Tests for 5-gate DSP QA checks and glossary-driven WER/CER phonetic normalization."""
from __future__ import annotations

import numpy as np

from podcast_translator.qa import (
    build_phonetic_equivalences,
    edit_distance,
    gate1_and_gate5_dsp,
    normalize_for_wer,
)


def test_dynamic_glossary_phonetic_equivalences() -> None:
    glossary = {
        "terms": [
            {"target_display": "API v2", "target_tts": "A P I version two"},
            {"target_display": "TLS 1.3", "target_tts": "T L S one point three"},
        ]
    }
    episode = {
        "speakers": [
            {"id": "priya", "name": "Priya", "tts_name": "Pree-yah"},
        ]
    }
    eq = build_phonetic_equivalences(glossary, episode)

    disp = "Priya cut median latency by 42.5% under API v2 and TLS 1.3 on December 2nd."
    tts = "Pree-yah cut median latency by forty-two point five percent under A P I version two and T L S one point three on December second."

    toks_d = normalize_for_wer(disp, target_lang="en", equivalences=eq)
    toks_t = normalize_for_wer(tts, target_lang="en", equivalences=eq)
    assert edit_distance(toks_d, toks_t) == 0


def test_dsp_gates_detect_clean_vs_truncated_or_clipped() -> None:
    sr = 48000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    clean = (0.2 * np.sin(2 * np.pi * 240.0 * t)).astype(np.float32)
    # Taper tail cleanly so last 35ms is quiet
    clean[-int(0.08 * sr) :] *= np.linspace(1.0, 0.0, int(0.08 * sr), dtype=np.float32)
    res_ok = gate1_and_gate5_dsp(clean, sr, slot_s=1.2)
    assert res_ok["gate1_pass"] is True
    assert res_ok["gate5_pass"] is True

    # Abrupt loud cutoff at end + hard digital clip -> fails Gate 1 and Gate 5
    bad = (1.0 * np.sin(2 * np.pi * 240.0 * t)).astype(np.float32)
    bad[100] = 1.0
    bad[101] = -1.0
    res_bad = gate1_and_gate5_dsp(bad, sr, slot_s=1.2)
    assert res_bad["gate1_pass"] is False
    assert res_bad["gate5_pass"] is False
