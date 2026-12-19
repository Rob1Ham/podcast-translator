"""Tests for DSP leveling, room-tone synthesis, true-peak limiting, pause chunking, and caption splitting."""
from __future__ import annotations

import numpy as np

from podcast_translator.mix import (
    fmt_hms,
    fmt_srt_time,
    fmt_vtt_time,
    level_utterance,
    make_room_tone,
    soft_limit_buffer,
    split_display_into_caption_chunks,
)
from podcast_translator.transcribe import find_pause_chunks, snap_boundary_to_pause
from podcast_translator.tts_engines import trim_silence_edges


def test_leveling_and_soft_limiter_enforce_true_peak() -> None:
    sr = 48000
    t = np.linspace(0, 1.5, int(1.5 * sr), endpoint=False)
    tone = (0.25 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    leveled = level_utterance(tone, sr=sr, target_db=-18.0)
    assert leveled.dtype == np.float32
    assert len(leveled) == len(tone)
    assert float(np.max(np.abs(leveled))) <= 10.0 ** (-1.19 / 20.0)

    hot = np.array([[1.4, -1.6], [0.95, -0.98]], dtype=np.float64)
    limited = soft_limit_buffer(hot, tp_db=-1.0, knee_db=-2.2)
    tp_linear = 10.0 ** (-1.0 / 20.0)
    assert float(np.max(np.abs(limited))) <= tp_linear + 1e-7


def test_room_tone_and_edge_trimmer() -> None:
    sr = 48000
    bed = make_room_tone(sr, sr=sr, target_dbfs=-62.0)
    rms_db = 10.0 * np.log10(float(np.mean(bed.astype(np.float64) ** 2)) + 1e-12)
    assert -63.0 <= rms_db <= -61.0

    # 0.4s leading silence + 0.5s tone + 0.4s trailing silence -> trimmed near ~0.57s
    pad = np.zeros(int(0.4 * sr), dtype=np.float32)
    speech = (0.2 * np.sin(2 * np.pi * 300.0 * np.linspace(0, 0.5, int(0.5 * sr)))).astype(np.float32)
    raw = np.concatenate([pad, speech, pad])
    trimmed = trim_silence_edges(raw, sr=sr, pad_ms=35.0)
    assert 0.50 * sr <= len(trimmed) <= 0.62 * sr


def test_pause_chunking_and_boundary_snapping() -> None:
    sr = 16000
    rng = np.random.default_rng(42)
    # 40s synthetic signal with quiet pauses at 20.0s and 30.0s
    audio = (0.08 * rng.standard_normal(40 * sr)).astype(np.float32)
    audio[int(19.8 * sr) : int(20.2 * sr)] *= 0.001
    audio[int(29.8 * sr) : int(30.2 * sr)] *= 0.001

    snapped = snap_boundary_to_pause(audio, target_s=20.7, radius_s=1.5, sr=sr)
    assert 19.75 <= snapped <= 20.25

    chunks = find_pause_chunks(audio, 0.0, 40.0, sr=sr)
    assert len(chunks) == 2
    assert 19.7 <= chunks[0][1] <= 20.3
    assert chunks[1][0] == chunks[0][1]


def test_caption_splitting_and_time_formatting() -> None:
    long_line = (
        "When quorum replication spans three availability zones, median latency stays bounded "
        "while tail latency depends on leader failover timeouts."
    )
    chunks = split_display_into_caption_chunks(long_line, max_chars=78)
    assert len(chunks) >= 2
    assert all(len(c) <= 84 for c in chunks)
    assert " ".join(chunks) == long_line

    assert fmt_srt_time(65.432) == "00:01:05,432"
    assert fmt_vtt_time(65.432) == "00:01:05.432"
    assert fmt_hms(3661.2) == "1:01:01"
