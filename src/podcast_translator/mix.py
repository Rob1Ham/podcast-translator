"""Stage 7: DSP leveling, room-tone bed synthesis, soft-knee true-peak limiting, and subtitle chunking."""
from __future__ import annotations

import numpy as np
from scipy import signal


def level_utterance(wav: np.ndarray, sr: int = 48000, target_db: float = -18.0, fade_ms: float = 12.0) -> np.ndarray:
    """High-pass at 75 Hz, speech-gate level to target_db, peak-protect at -1.2 dBFS, and apply Hann edge fades."""
    if len(wav) < int(0.05 * sr):
        return wav.astype(np.float32)
    sos = signal.butter(2, 75.0, btype="highpass", fs=sr, output="sos")
    y = signal.sosfiltfilt(sos, wav.astype(np.float64))

    hop = int(0.02 * sr)
    nf = len(y) // hop
    if nf >= 3:
        frames = y[: nf * hop].reshape(nf, hop)
        fdb = 10.0 * np.log10(np.mean(frames**2, axis=1) + 1e-12)
        mask = fdb > (np.percentile(fdb, 90) - 18.0)
        gated_db = 10.0 * np.log10(np.mean(frames[mask] ** 2) + 1e-12)
    else:
        gated_db = 10.0 * np.log10(np.mean(y**2) + 1e-12)

    y = y * (10.0 ** ((target_db - gated_db) / 20.0))
    lim = 10.0 ** (-1.2 / 20.0)
    pk = float(np.max(np.abs(y)))
    if pk > lim:
        y = y * (lim / pk)

    fn = int((fade_ms / 1000.0) * sr)
    if len(y) > 2 * fn:
        fade = 0.5 * (1.0 - np.cos(np.pi * np.arange(fn) / fn))
        y[:fn] *= fade
        y[-fn:] *= fade[::-1]
    return y.astype(np.float32)


def make_room_tone(n_samples: int, sr: int = 48000, target_dbfs: float = -62.0, seed: int = 2026) -> np.ndarray:
    """Synthesize warm band-limited room tone (100-1600 Hz) so conversational pauses never drop to digital zero."""
    if n_samples <= 0:
        return np.zeros(0, dtype=np.float32)
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(n_samples).astype(np.float64)
    sos = signal.butter(2, [100.0, 1600.0], btype="bandpass", fs=sr, output="sos")
    shaped = signal.sosfilt(sos, white)
    rms_db = 10.0 * np.log10(np.mean(shaped**2) + 1e-12)
    shaped *= 10.0 ** ((target_dbfs - rms_db) / 20.0)
    return shaped.astype(np.float32)


def soft_limit_buffer(buf: np.ndarray, tp_db: float = -1.0, knee_db: float = -2.2) -> np.ndarray:
    """Apply smooth hyperbolic-tangent soft-knee limiting to enforce true-peak headroom."""
    tp = 10.0 ** (tp_db / 20.0)
    knee = 10.0 ** (knee_db / 20.0)
    y = buf.copy()
    over = np.abs(y) > knee
    if np.any(over):
        sign = np.sign(y[over])
        mag = np.abs(y[over])
        y[over] = sign * (knee + (tp - knee) * np.tanh((mag - knee) / max(1e-6, tp - knee)))
    return np.clip(y, -tp, tp)


def split_display_into_caption_chunks(display_text: str, max_chars: int = 78) -> list[str]:
    """Split long display sentences into balanced 1-2 line caption phrases without orphaned words."""
    words = display_text.strip().split()
    if len(display_text) <= max_chars or len(words) <= 8:
        return [display_text.strip()]

    n_chunks = 2 if len(display_text) <= max_chars * 1.9 else 3
    target_len = len(display_text) / n_chunks

    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    break_after_punc = (",", ";", ":", "—", "–", ".", "?", "!")
    break_before_conj = {
        "and", "but", "or", "while", "where", "which", "that", "because", "though", "so",
        "und", "aber", "oder", "weil", "y", "pero", "porque", "et", "mais", "parce",
    }

    for idx, w in enumerate(words):
        cur.append(w)
        cur_len += len(w) + 1
        rem_words = len(words) - (idx + 1)
        if len(chunks) < n_chunks - 1 and rem_words >= 3:
            good_punc = w.endswith(break_after_punc) and cur_len >= target_len * 0.62
            good_conj = (
                idx + 1 < len(words)
                and words[idx + 1].lower() in break_before_conj
                and cur_len >= target_len * 0.72
            )
            hard_cap = cur_len >= max_chars - 4
            if good_punc or good_conj or hard_cap:
                chunks.append(" ".join(cur))
                cur = []
                cur_len = 0
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def fmt_srt_time(sec: float) -> str:
    ms_total = max(0, int(round(sec * 1000)))
    h = ms_total // 3_600_000
    ms_total %= 3_600_000
    m = ms_total // 60_000
    ms_total %= 60_000
    s = ms_total // 1000
    ms = ms_total % 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def fmt_vtt_time(sec: float) -> str:
    return fmt_srt_time(sec).replace(",", ".")


def fmt_hms(sec: float) -> str:
    s_tot = max(0, int(round(sec)))
    h = s_tot // 3600
    m = (s_tot % 3600) // 60
    s = s_tot % 60
    return f"{h}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"
