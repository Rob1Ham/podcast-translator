"""Pluggable Apple Silicon MLX voice-cloning TTS adapters & silence edge trimmer."""
from __future__ import annotations

from typing import Any

import numpy as np
import soundfile as sf


def trim_silence_edges(wav: np.ndarray, sr: int = 48000, pad_ms: float = 35.0, fade_ms: float = 12.0) -> np.ndarray:
    """Trim leading and trailing dead air while preserving natural breath onsets and releases."""
    hop = max(1, int(0.01 * sr))
    nf = len(wav) // hop
    if nf < 8:
        return wav.astype(np.float32)
    frames = wav[: nf * hop].reshape(nf, hop)
    fdb = 10.0 * np.log10(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    thresh = max(-46.0, float(np.percentile(fdb, 92)) - 28.0)
    active = np.where(fdb > thresh)[0]
    if len(active) == 0:
        return wav.astype(np.float32)

    pad_n = int((pad_ms / 1000.0) * sr)
    s_idx = max(0, int(active[0] * hop) - pad_n)
    e_idx = min(len(wav), int((active[-1] + 1) * hop) + pad_n)
    trimmed = wav[s_idx:e_idx].astype(np.float64).copy()

    fn = int((fade_ms / 1000.0) * sr)
    if len(trimmed) > 2 * fn:
        fade = 0.5 * (1.0 - np.cos(np.pi * np.arange(fn) / fn))
        trimmed[:fn] *= fade
        trimmed[-fn:] *= fade[::-1]
    return trimmed.astype(np.float32)


def load_tts_engine(model_repo: str) -> Any:
    from mlx_audio.tts.utils import load_model

    return load_model(model_repo)


def generate_cloned_utterance(
    engine_name: str,
    model: Any,
    text: str,
    ref_wav_path: str,
    ref_text_source: str = "",
    target_lang: str = "en",
    attempt: int = 0,
) -> tuple[np.ndarray, int]:
    """Synthesize a single utterance across supported mlx-audio voice-cloning engines."""
    eng = engine_name.lower()

    if eng in ("voxcpm2", "voxcpm2_8bit"):
        cfg_schedule = [2.0, 2.15, 1.90, 2.25]
        cfg_val = cfg_schedule[attempt % len(cfg_schedule)]
        res = next(model.generate(text=text, ref_audio=ref_wav_path, cfg_value=cfg_val))
        wav = np.array(res.audio, dtype=np.float32).reshape(-1)
        sr = int(getattr(res, "sample_rate", 48000))
        return trim_silence_edges(wav, sr=sr), sr

    if eng in ("qwen3_tts_icl", "qwen3_1.7b_icl"):
        res = next(
            model.generate(
                text=text,
                ref_audio=ref_wav_path,
                ref_text=ref_text_source or None,
                lang_code=target_lang,
                temperature=0.72 + 0.05 * (attempt % 3),
            )
        )
        wav = np.array(res.audio, dtype=np.float32).reshape(-1)
        sr = int(getattr(res, "sample_rate", 24000))
        return trim_silence_edges(wav, sr=sr), sr

    if eng in ("qwen3_tts_xvec", "qwen3_1.7b_xvec"):
        res = next(
            model.generate(
                text=text,
                ref_audio=ref_wav_path,
                ref_text=None,
                lang_code=target_lang,
                temperature=0.72 + 0.05 * (attempt % 3),
            )
        )
        wav = np.array(res.audio, dtype=np.float32).reshape(-1)
        sr = int(getattr(res, "sample_rate", 24000))
        return trim_silence_edges(wav, sr=sr), sr

    if eng in ("chatterbox", "chatterbox_v3"):
        import mlx.core as mx

        ref_np, ref_sr = sf.read(ref_wav_path, dtype="float32")
        if ref_np.ndim > 1:
            ref_np = ref_np.mean(axis=1)
        model.prepare_conditionals(mx.array(ref_np), ref_sr=ref_sr)
        res = next(model.generate(text=text))
        wav = np.array(res.audio, dtype=np.float32).reshape(-1)
        sr = int(getattr(res, "sample_rate", 24000))
        return trim_silence_edges(wav, sr=sr), sr

    raise ValueError(
        f"Unsupported tts.engine '{engine_name}'. Supported: voxcpm2, qwen3_tts_icl, qwen3_tts_xvec, chatterbox."
    )
