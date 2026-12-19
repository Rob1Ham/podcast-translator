"""Gate 0 Multi-Model TTS Bake-Off: Audition montages, RTF/RAM benchmarks, and 5-gate QA scorecard."""
from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from podcast_translator.config import WorkspacePaths, load_toml
from podcast_translator.mix import level_utterance
from podcast_translator.qa import (
    build_phonetic_equivalences,
    edit_distance,
    gate1_and_gate5_dsp,
    normalize_for_wer,
    resample_16k,
)
from podcast_translator.tts_engines import generate_cloned_utterance, load_tts_engine

DEFAULT_CANDIDATE_ENGINES = [
    {"id": "voxcpm2", "engine": "voxcpm2", "repo": "mlx-community/VoxCPM2-8bit", "license": "Apache-2.0"},
    {"id": "qwen3_tts_icl", "engine": "qwen3_tts_icl", "repo": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16", "license": "Apache-2.0"},
    {"id": "qwen3_tts_xvec", "engine": "qwen3_tts_xvec", "repo": "mlx-community/Qwen3-TTS-12Hz-1.7B-Base-bf16", "license": "Apache-2.0"},
    {"id": "chatterbox", "engine": "chatterbox", "repo": "mlx-community/Chatterbox-TTS-fp16", "license": "MIT"},
]


def run_bakeoff(
    paths: WorkspacePaths,
    show_cfg: dict,
    glossary_cfg: dict,
    episode_cfg: dict,
    lines_jsonl: Path,
    engine_ids: list[str] | None = None,
) -> Path:
    """Benchmark candidate local MLX voice-cloning models on sample lines and build audition montages."""
    import mlx.core as mx
    from mlx_audio.codec.models.ecapa_tdnn.speaker import EcapaSpeakerEmbeddingExtractor
    from mlx_audio.stt.models.whisper.audio import N_FRAMES, log_mel_spectrogram, pad_or_trim
    from mlx_audio.stt.models.whisper.decoding import detect_language as whisper_detect_language
    from mlx_audio.stt.utils import load as load_stt

    bake_dir = paths.output_dir / "pilots" / "bakeoff"
    bake_dir.mkdir(parents=True, exist_ok=True)
    lines = [json.loads(line) for line in lines_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    target_lang = show_cfg["show"]["target_language"].split("-")[0].lower()
    source_lang = show_cfg["show"]["source_language"].split("-")[0].lower()

    speakers = [s["id"] for s in episode_cfg.get("speakers", [])]
    voice_meta = {}
    for sp_id in speakers:
        m = load_toml(paths.voices_dir / f"{sp_id}.toml")
        m["wav_abs"] = str(paths.voices_dir / m["wav_file"])
        voice_meta[sp_id] = m

    selected = [
        c for c in DEFAULT_CANDIDATE_ENGINES
        if engine_ids is None or c["id"] in engine_ids
    ]

    # Pass A: Synthesize per candidate model (unloading each model before loading the next)
    summaries = []
    for cand in selected:
        cid = cand["id"]
        c_dir = bake_dir / cid
        c_dir.mkdir(parents=True, exist_ok=True)
        mx.reset_peak_memory()
        model = load_tts_engine(cand["repo"])

        records = []
        montage_parts = []
        tot_gen_s = 0.0
        tot_aud_s = 0.0
        for idx, item in enumerate(lines, start=1):
            sp = item["speaker"]
            tts_txt = item.get("target_tts") or item.get("target_display") or ""
            disp_txt = item.get("target_display") or tts_txt
            vm = voice_meta[sp]
            t0 = time.perf_counter()
            wav, sr = generate_cloned_utterance(
                engine_name=cand["engine"],
                model=model,
                text=tts_txt,
                ref_wav_path=vm["wav_abs"],
                ref_text_source=vm.get("ref_text_source", ""),
                target_lang=target_lang,
            )
            gen_s = time.perf_counter() - t0
            wav_p = c_dir / f"{idx:02d}_{sp}.wav"
            sf.write(str(wav_p), wav, sr, subtype="PCM_16")

            dur_s = len(wav) / max(1, sr)
            if idx > 1:
                tot_gen_s += gen_s
                tot_aud_s += dur_s
            records.append({
                "idx": idx,
                "speaker": sp,
                "target_display": disp_txt,
                "target_tts": tts_txt,
                "wav_path": str(wav_p),
                "dur_s": round(dur_s, 3),
                "gen_s": round(gen_s, 3),
            })

            leveled = level_utterance(wav, sr=sr, target_db=-18.0)
            if sr != 48000:
                from scipy import signal as sp_sig

                g = int(np.gcd(sr, 48000))
                leveled = sp_sig.resample_poly(leveled, 48000 // g, sr // g).astype(np.float32)
            montage_parts.extend([leveled, np.zeros(int(0.45 * 48000), dtype=np.float32)])

        peak_gb = mx.get_peak_memory() / (1024**3)
        del model
        gc.collect()
        mx.clear_cache()

        montage_path = bake_dir / f"montage_{cid}.wav"
        if montage_parts:
            sf.write(str(montage_path), np.concatenate(montage_parts), 48000, subtype="PCM_16")

        rtf = round(tot_gen_s / max(0.1, tot_aud_s), 3)
        summaries.append({
            "config_id": cid,
            "repo": cand["repo"],
            "license": cand["license"],
            "steady_rtf": rtf,
            "peak_metal_gb": round(peak_gb, 2),
            "montage_wav": str(montage_path.name),
            "records": records,
        })

    # Pass B: 5-Gate QA Evaluation
    centroids_npz = np.load(str(paths.voices_dir / "speaker_centroids.npz"))
    centroids = {k: centroids_npz[k] for k in centroids_npz.files}
    sp_ids = list(centroids.keys())
    equivalences = build_phonetic_equivalences(glossary_cfg, episode_cfg)

    ecapa = EcapaSpeakerEmbeddingExtractor.from_pretrained()
    whisper_repo = show_cfg.get("asr", {}).get("whisper_model", "mlx-community/whisper-large-v3-turbo-asr-fp16")
    whisper = load_stt(whisper_repo)
    lang_tok = whisper.get_tokenizer(language=target_lang, task="transcribe")

    md = [
        "# TTS Voice & Timing Bake-Off Report",
        "",
        "| Engine | License | Steady RTF | Peak Metal RAM | 5-Gate Pass | Mean CER | Mean ECAPA | Montage |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for s in summaries:
        for rec in s["records"]:
            wav, sr = sf.read(rec["wav_path"], dtype="float32")
            g15 = gate1_and_gate5_dsp(wav, sr)
            wav16 = resample_16k(wav, sr)
            emb = np.array(ecapa.encode(wav16, 16000), dtype=np.float32)
            sims = {k: float(np.dot(emb, centroids[k])) for k in sp_ids}
            own_sim = sims[rec["speaker"]]
            top1 = max(sims, key=sims.get)

            mel = log_mel_spectrogram(wav16, n_mels=whisper.dims.n_mels)
            _, lprobs = whisper_detect_language(whisper, pad_or_trim(mel, N_FRAMES, axis=-2), lang_tok)
            p_tgt = float(lprobs.get(target_lang, 0.0))
            p_src = float(lprobs.get(source_lang, 0.0)) if source_lang != target_lang else 0.0

            asr = whisper.generate(rec["wav_path"], language=target_lang, initial_prompt=None, condition_on_previous_text=False, verbose=False)
            asr_txt = (asr.text if hasattr(asr, "text") else str(asr)).strip()
            hyp = normalize_for_wer(asr_txt, target_lang=target_lang, equivalences=equivalences)
            ref_t = normalize_for_wer(rec["target_tts"], target_lang=target_lang, equivalences=equivalences)
            ref_d = normalize_for_wer(rec["target_display"], target_lang=target_lang, equivalences=equivalences)
            cer = min(
                edit_distance("".join(ref_t), "".join(hyp)) / max(1, len("".join(ref_t))),
                edit_distance("".join(ref_d), "".join(hyp)) / max(1, len("".join(ref_d))),
            )
            rec["cer"] = round(cer, 4)
            rec["ecapa_sim"] = round(own_sim, 4)
            rec["all_5_pass"] = bool(g15["gate1_pass"] and g15["gate5_pass"] and cer <= 0.07 and own_sim >= 0.45 and top1 == rec["speaker"] and p_tgt >= 0.72 and p_src < 0.15)

        n_tot = len(s["records"])
        n_pass = sum(1 for r in s["records"] if r["all_5_pass"])
        m_cer = round(100.0 * float(np.mean([r["cer"] for r in s["records"]])), 2) if n_tot else 0.0
        m_ecapa = round(float(np.mean([r["ecapa_sim"] for r in s["records"]])), 3) if n_tot else 0.0
        md.append(
            f"| **{s['config_id']}** | {s['license']} | `{s['steady_rtf']:.2f}×` | `{s['peak_metal_gb']:.2f} GB` | "
            f"**{n_pass}/{n_tot}** | `{m_cer:.1f}%` | `{m_ecapa:.3f}` | `{s['montage_wav']}` |"
        )

    (bake_dir / "bakeoff_report.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    out_md = bake_dir / "bakeoff_report.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    return out_md
