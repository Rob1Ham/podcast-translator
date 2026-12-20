"""Stage 2b: Pause-snapped clean 48 kHz voice reference mining & 192-D VoxCeleb ECAPA centroid builder."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from podcast_translator.config import WorkspacePaths
from podcast_translator.transcribe import SENTENCE_END_MARKS, count_spoken_words


def find_pause_snapped_windows(
    audio_16k: np.ndarray,
    t_start: float,
    t_end: float,
    non_speech_spans: list[tuple[float, float]] | None = None,
    sr: int = 16000,
) -> list[tuple[float, float, dict]]:
    """Extract candidate 6.3-9.6s windows inside a solo turn, snapped to quiet breath pauses."""
    non_speech_spans = non_speech_spans or []
    margin = 1.8 if (t_end - t_start) >= 13.0 else 0.8
    inner_s = t_start + margin
    inner_e = t_end - margin
    if inner_e - inner_s < 6.2:
        return []

    hop = int(0.02 * sr)
    s_idx = max(0, int(inner_s * sr))
    e_idx = min(len(audio_16k), int(inner_e * sr))
    seg = audio_16k[s_idx:e_idx]
    n_frames = len(seg) // hop
    if n_frames < 310:
        return []

    frames = seg[: n_frames * hop].reshape(n_frames, hop)
    frame_db = 10.0 * np.log10(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    p10 = float(np.percentile(frame_db, 10))
    p85 = float(np.percentile(frame_db, 85))
    snr_est = p85 - p10
    if p85 < -40.0 or snr_est < 16.0:
        return []

    quiet_thresh = min(p10 + 6.0, p85 - 14.0)

    def snap_quiet(target_f: int, radius_f: int = 25) -> int:
        lo = max(0, target_f - radius_f)
        hi = min(n_frames - 1, target_f + radius_f)
        window_vals = np.convolve(frame_db[lo : hi + 1], [0.25, 0.5, 0.25], mode="same")
        return lo + int(np.argmin(window_vals))

    candidates = []
    step_f = 150
    target_len_f = 400
    for anchor_f in range(0, max(1, n_frames - 320), step_f):
        ws_f = snap_quiet(anchor_f, radius_f=20)
        we_f = snap_quiet(min(n_frames - 1, ws_f + target_len_f), radius_f=35)
        dur_s = (we_f - ws_f) * 0.02
        if not (6.3 <= dur_s <= 9.6):
            continue

        ws_s = inner_s + ws_f * 0.02
        we_s = inner_s + we_f * 0.02
        if any(not (we_s < ls - 0.5 or ws_s > le + 0.5) for ls, le in non_speech_spans):
            continue

        w_db = frame_db[ws_f:we_f]
        active_ratio = float(np.mean(w_db > (p85 - 18.0)))
        if not (0.58 <= active_ratio <= 0.94):
            continue

        edge_penalty = max(0.0, float(frame_db[ws_f] - quiet_thresh)) + max(
            0.0, float(frame_db[we_f] - quiet_thresh)
        )
        w_samples = audio_16k[int(ws_s * sr) : int(we_s * sr)]
        peak_db = 20.0 * np.log10(float(np.max(np.abs(w_samples))) + 1e-12)
        if peak_db > -0.3:
            continue

        score = snr_est - 1.5 * edge_penalty - 12.0 * abs(active_ratio - 0.78) - 0.6 * abs(dur_s - 8.0)
        candidates.append((
            round(ws_s, 3),
            round(we_s, 3),
            {
                "dur_s": round(dur_s, 3),
                "snr_db": round(float(np.percentile(w_db, 85) - np.percentile(w_db, 10)), 2),
                "active_ratio": round(active_ratio, 3),
                "peak_db": round(float(peak_db), 2),
                "acoustic_score": round(float(score), 2),
            },
        ))
    return candidates


def load_json3_non_speech_spans(json3_path: Path | None) -> list[tuple[float, float]]:
    if not json3_path or not json3_path.exists():
        return []
    data = json.loads(json3_path.read_text(encoding="utf-8"))
    tags = ("[laughter]", "[music]", "[applause]", "[gelächter]", "[musik]", "[applaus]", "[risas]", "[música]")
    spans = []
    for ev in data.get("events", []):
        txt = "".join(s.get("utf8", "") for s in (ev.get("segs") or [])).lower()
        if any(t in txt for t in tags):
            ts = ev.get("tStartMs", 0) / 1000.0
            dur = ev.get("dDurationMs", 2000) / 1000.0
            spans.append((ts, ts + dur))
    return spans


def normalize_reference_audio(mono: np.ndarray, sr: int = 48000, target_rms_db: float = -20.0) -> np.ndarray:
    """70 Hz high-pass, speech-gated -20 dBFS leveling, -1.5 dBFS peak ceiling, 15 ms Hann fades."""
    sos = signal.butter(2, 70.0, btype="highpass", fs=sr, output="sos")
    y = signal.sosfiltfilt(sos, mono.astype(np.float64))

    hop = int(0.02 * sr)
    nf = len(y) // hop
    frames = y[: nf * hop].reshape(nf, hop)
    fdb = 10.0 * np.log10(np.mean(frames**2, axis=1) + 1e-12)
    mask = fdb > (np.percentile(fdb, 90) - 18.0)
    gated_rms_db = 10.0 * np.log10(np.mean(frames[mask] ** 2) + 1e-12)

    y = y * (10.0 ** ((target_rms_db - gated_rms_db) / 20.0))
    peak_limit = 10.0 ** (-1.5 / 20.0)
    peak = float(np.max(np.abs(y)))
    if peak > peak_limit:
        y = y * (peak_limit / peak)

    fade_n = int(0.015 * sr)
    if len(y) > 2 * fade_n:
        fade = 0.5 * (1.0 - np.cos(np.pi * np.arange(fade_n) / fade_n))
        y[:fade_n] *= fade
        y[-fade_n:] *= fade[::-1]
    return y.astype(np.float32)


def _toml_escape(s: str) -> str:
    return s.replace("\\", "\\\\").replace('"', '\\"')


def mine_speaker_voices(paths: WorkspacePaths, show_cfg: dict, glossary_cfg: dict, episode_cfg: dict) -> list[Path]:
    """Mine clean single-speaker reference WAVs and compute 192-D ECAPA speaker centroids.

    Supports two candidate sources:
    1. Explicit `reference_span_s = [start_s, end_s]` configured per speaker in `episode.toml` (works for audio-only!).
    2. Visual active-speaker runs from `work/02_video_scan.json` (when `video.mode == 'slides_and_avatars'`).
    """
    import mlx.core as mx
    from mlx_audio.codec.models.ecapa_tdnn.speaker import EcapaSpeakerEmbeddingExtractor
    from mlx_audio.stt.utils import load as load_stt

    paths.voices_dir.mkdir(parents=True, exist_ok=True)
    audio_16k, sr16 = sf.read(str(paths.work_dir / "audio_16k_mono.wav"), dtype="float32")
    if sr16 != 16000:
        raise ValueError(f"Expected 16000 Hz audio_16k_mono.wav, got {sr16}")

    speakers = sorted(episode_cfg["speakers"], key=lambda s: s["slot"])
    source_lang = show_cfg["show"]["source_language"]
    non_speech = load_json3_non_speech_spans(paths.work_dir / "ytsubs" / f"subs.{source_lang}.json3")

    scan_path = paths.work_dir / "02_video_scan.json"
    ring_runs = json.loads(scan_path.read_text(encoding="utf-8"))["ring_runs"] if scan_path.exists() else []
    music_cfg = episode_cfg.get("music", {})
    outro_start = float(music_cfg.get("outro_instrumental_start_s", 1e9))

    raw_pool: dict[str, list[tuple[float, float, dict]]] = {sp["id"]: [] for sp in speakers}
    for sp in speakers:
        sp_id = sp["id"]
        if "reference_span_s" in sp:
            rs, re_ = float(sp["reference_span_s"][0]), float(sp["reference_span_s"][1])
            raw_pool[sp_id].append((rs, re_, {"dur_s": round(re_ - rs, 3), "snr_db": 30.0, "acoustic_score": 50.0}))
            continue
        for run in ring_runs:
            if run["in_outro"] or run["t_end_s"] >= outro_start - 2.0:
                continue
            if run["duration_s"] >= 9.5 and run["speaker"] == sp_id:
                raw_pool[sp_id].extend(find_pause_snapped_windows(audio_16k, run["t_start_s"], run["t_end_s"], non_speech))

    for sp_id, items in raw_pool.items():
        if not items:
            raise RuntimeError(
                f"No candidate voice reference windows found for speaker '{sp_id}'. "
                f"Set `reference_span_s = [start_s, end_s]` on [[speakers]] in episode.toml or run scan-video first."
            )
        items.sort(key=lambda x: x[2]["acoustic_score"], reverse=True)
        raw_pool[sp_id] = items[:20]

    ecapa = EcapaSpeakerEmbeddingExtractor.from_pretrained()
    emb_cache: dict[str, list[tuple[float, float, dict, np.ndarray, float]]] = {}
    centroids: dict[str, np.ndarray] = {}

    for sp in speakers:
        sp_id = sp["id"]
        entries = []
        vecs = []
        for ws, we, meta in raw_pool[sp_id]:
            clip = audio_16k[int(ws * 16000) : int(we * 16000)]
            mid = len(clip) // 2
            e_full = np.array(ecapa.encode(clip, 16000), dtype=np.float32)
            e_h1 = np.array(ecapa.encode(clip[:mid], 16000), dtype=np.float32)
            e_h2 = np.array(ecapa.encode(clip[mid:], 16000), dtype=np.float32)
            half_sim = float(np.dot(e_h1, e_h2))
            entries.append((ws, we, meta, e_full, half_sim))
            if half_sim >= 0.62:
                vecs.append(e_full)
        if not vecs:
            vecs = [e[3] for e in entries]
        c = np.mean(np.stack(vecs, axis=0), axis=0)
        centroids[sp_id] = (c / (np.linalg.norm(c) + 1e-12)).astype(np.float32)
        emb_cache[sp_id] = entries

    np.savez(str(paths.voices_dir / "speaker_centroids.npz"), **centroids)

    sp_ids = [s["id"] for s in speakers]
    shortlist: dict[str, list[tuple[float, float, dict]]] = {}
    for sp_id in sp_ids:
        ranked = []
        for ws, we, meta, vec, half_sim in emb_cache[sp_id]:
            own_sim = float(np.dot(vec, centroids[sp_id]))
            other_max = max((float(np.dot(vec, centroids[o])) for o in sp_ids if o != sp_id), default=0.0)
            m = dict(meta)
            m["ecapa_own_sim"] = round(own_sim, 4)
            m["ecapa_other_max"] = round(other_max, 4)
            m["ecapa_half_sim"] = round(half_sim, 4)
            m["purity_score"] = round(m["acoustic_score"] + 30.0 * own_sim + 15.0 * half_sim - 20.0 * other_max, 2)
            if len(emb_cache[sp_id]) == 1 or (own_sim >= 0.68 and half_sim >= 0.60 and (own_sim - other_max) >= 0.15):
                ranked.append((ws, we, m))
        if not ranked:
            ws, we, meta, vec, half_sim = emb_cache[sp_id][0]
            ranked = [(ws, we, {**meta, "ecapa_own_sim": 1.0, "ecapa_other_max": 0.0, "ecapa_half_sim": round(half_sim, 4), "purity_score": meta["acoustic_score"]})]
        ranked.sort(key=lambda x: x[2]["purity_score"], reverse=True)
        shortlist[sp_id] = ranked[:4]

    del ecapa
    mx.clear_cache()

    whisper_repo = show_cfg.get("asr", {}).get("whisper_model", "mlx-community/whisper-large-v3-turbo-asr-fp16")
    whisper_model = load_stt(whisper_repo)
    glossary_terms = [t.get("target_display", "") for t in glossary_cfg.get("terms", []) if t.get("target_display")][:25]
    sp_names = ", ".join(s["name"] for s in speakers)
    prompt = f"{show_cfg['show']['name']}: {sp_names}. " + ", ".join(glossary_terms)

    winners: dict[str, tuple[float, float, dict, str]] = {}
    for sp_id in sp_ids:
        best = None
        for ws, we, meta in shortlist[sp_id]:
            clip16 = audio_16k[int(ws * 16000) : int(we * 16000)]
            tmp_wav = paths.work_dir / f"_tmp_ref_{sp_id}.wav"
            sf.write(str(tmp_wav), clip16, 16000)
            res = whisper_model.generate(
                str(tmp_wav),
                language=source_lang,
                initial_prompt=prompt[:360],
                condition_on_previous_text=False,
                verbose=False,
            )
            tmp_wav.unlink(missing_ok=True)
            txt = (res.text if hasattr(res, "text") else str(res)).strip()
            n_words = count_spoken_words(txt, source_lang)
            punc_bonus = 4.0 if txt.endswith(SENTENCE_END_MARKS) else (1.5 if txt.endswith((",", "，", "、")) else 0.0)
            cand = (ws, we, {**meta, "final_score": round(meta["purity_score"] + punc_bonus, 2), "word_count": n_words}, txt)
            if 8 <= n_words <= 40 and (best is None or cand[2]["final_score"] > best[2]["final_score"]):
                best = cand
        if best is None:
            ws, we, meta = shortlist[sp_id][0]
            best = (ws, we, meta, "")
        winners[sp_id] = best

    del whisper_model
    mx.clear_cache()

    written_files: list[Path] = []
    with sf.SoundFile(str(paths.work_dir / "audio_48k_stereo.wav"), "r") as f48:
        sr48 = f48.samplerate
        for sp in speakers:
            sp_id = sp["id"]
            ws, we, meta, txt = winners[sp_id]
            f48.seek(int(ws * sr48))
            raw_stereo = f48.read(int((we - ws) * sr48), dtype="float32", always_2d=True)
            mono_48k = 0.5 * (raw_stereo[:, 0] + raw_stereo[:, 1])
            norm_48k = normalize_reference_audio(mono_48k, sr=sr48, target_rms_db=-20.0)

            wav_path = paths.voices_dir / f"{sp_id}.wav"
            sf.write(str(wav_path), norm_48k, sr48, subtype="PCM_16")
            sha256 = hashlib.sha256(wav_path.read_bytes()).hexdigest()

            toml_path = paths.voices_dir / f"{sp_id}.toml"
            toml_path.write_text(
                f'speaker_id = "{sp_id}"\n'
                f'name = "{_toml_escape(sp["name"])}"\n'
                f'source_episode = "{episode_cfg["episode"]["id"]}"\n'
                f"t_start_s = {ws:.3f}\n"
                f"t_end_s = {we:.3f}\n"
                f"duration_s = {we - ws:.3f}\n"
                f"sample_rate_hz = {sr48}\n"
                f'wav_file = "{sp_id}.wav"\n'
                f'wav_sha256 = "{sha256}"\n'
                f'snr_db = {meta.get("snr_db", 0.0)}\n'
                f'ecapa_own_sim = {meta.get("ecapa_own_sim", 1.0)}\n'
                f'ecapa_other_max = {meta.get("ecapa_other_max", 0.0)}\n'
                f'ecapa_half_sim = {meta.get("ecapa_half_sim", 1.0)}\n'
                f'ref_text_source = "{_toml_escape(txt)}"\n',
                encoding="utf-8",
            )
            written_files.append(wav_path)
    return written_files
