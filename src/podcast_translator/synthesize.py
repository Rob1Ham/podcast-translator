"""Stage 6: Content-addressed per-utterance TTS synthesis & decoupled 5-gate MLX audio QA."""
from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from podcast_translator.config import WorkspacePaths, load_toml
from podcast_translator.qa import (
    build_phonetic_equivalences,
    edit_distance,
    gate1_and_gate5_dsp,
    normalize_for_wer,
    resample_16k,
)
from podcast_translator.tts_engines import generate_cloned_utterance, load_tts_engine


def make_tts_cache_key(engine: str, repo: str, speaker: str, ref_sha256: str, target_tts: str, attempt: int) -> str:
    payload = json.dumps(
        {
            "engine": engine,
            "repo": repo,
            "speaker": speaker,
            "ref_sha256": ref_sha256,
            "target_tts": target_tts,
            "attempt": attempt,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def synthesize_chapter(
    paths: WorkspacePaths,
    show_cfg: dict,
    glossary_cfg: dict,
    episode_cfg: dict,
    chapter_id: str,
) -> Path:
    """Synthesize and 5-gate verify one chapter using sequential unified-memory passes."""
    import mlx.core as mx
    from mlx_audio.codec.models.ecapa_tdnn.speaker import EcapaSpeakerEmbeddingExtractor
    from mlx_audio.stt.models.whisper.audio import N_FRAMES, log_mel_spectrogram, pad_or_trim
    from mlx_audio.stt.models.whisper.decoding import detect_language as whisper_detect_language
    from mlx_audio.stt.utils import load as load_stt

    cache_root = paths.work_dir / "cache" / "tts"
    cache_root.mkdir(parents=True, exist_ok=True)

    tts_cfg = show_cfg.get("tts", {})
    engine_name = tts_cfg.get("engine", "voxcpm2")
    model_repo = tts_cfg.get("model_repo", "mlx-community/VoxCPM2-8bit")
    max_retries = int(tts_cfg.get("max_qa_retries", 4))
    source_lang = show_cfg["show"]["source_language"].split("-")[0].lower()
    target_lang = show_cfg["show"]["target_language"].split("-")[0].lower()
    whisper_repo = show_cfg.get("asr", {}).get("whisper_model", "mlx-community/whisper-large-v3-turbo-asr-fp16")

    script_path = paths.data_dir / f"{chapter_id}_05_script.jsonl"
    items = [json.loads(line) for line in script_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    speakers = [s["id"] for s in episode_cfg.get("speakers", [])]
    voice_meta = {}
    for sp_id in speakers:
        m = load_toml(paths.voices_dir / f"{sp_id}.toml")
        m["wav_abs"] = str(paths.voices_dir / m["wav_file"])
        voice_meta[sp_id] = m

    centroids_npz = np.load(str(paths.voices_dir / "speaker_centroids.npz"))
    centroids = {k: centroids_npz[k] for k in centroids_npz.files}
    sp_ids = list(centroids.keys())
    equivalences = build_phonetic_equivalences(glossary_cfg, episode_cfg)

    resolved: dict[str, dict] = {}
    candidates_by_utt: dict[str, list[dict]] = {it["utt_id"]: [] for it in items if it.get("action") != "drop"}

    for it in items:
        if it.get("action") == "drop":
            continue
        uid = it["utt_id"]
        sp = it["speaker"]
        tts_txt = it.get("target_tts", "")
        for att in range(max_retries):
            ck = make_tts_cache_key(engine_name, model_repo, sp, voice_meta[sp]["wav_sha256"], tts_txt, att)
            meta_p = cache_root / sp / f"{ck}.json"
            wav_p = cache_root / sp / f"{ck}.wav"
            if meta_p.exists() and wav_p.exists():
                m = json.loads(meta_p.read_text(encoding="utf-8"))
                candidates_by_utt[uid].append(m)
                if m.get("all_5_gates_pass"):
                    resolved[uid] = m
                    break

    print(f"[{chapter_id}] Pre-existing cache hits: {len(resolved)}/{len(candidates_by_utt)}")

    for attempt in range(max_retries):
        pending = [
            it for it in items
            if it.get("action") != "drop"
            and it["utt_id"] not in resolved
            and not any(c.get("attempt") == attempt for c in candidates_by_utt[it["utt_id"]])
        ]
        need_qa = [it for it in items if it.get("action") != "drop" and it["utt_id"] not in resolved]
        if not need_qa:
            break

        # Pass A: TTS Synthesis (unloaded before QA models load)
        to_synth = []
        for it in pending:
            sp = it["speaker"]
            tts_txt = it.get("target_tts", "")
            ck = make_tts_cache_key(engine_name, model_repo, sp, voice_meta[sp]["wav_sha256"], tts_txt, attempt)
            wav_p = cache_root / sp / f"{ck}.wav"
            if not wav_p.exists():
                to_synth.append((it, ck, wav_p, tts_txt))

        if to_synth:
            print(f"\n--- [Attempt {attempt + 1}/{max_retries}] Pass A: Synthesizing {len(to_synth)} line(s) ({model_repo}) ---")
            tts_model = load_tts_engine(model_repo)
            for idx, (it, ck, wav_p, tts_txt) in enumerate(to_synth):
                sp = it["speaker"]
                wav_p.parent.mkdir(parents=True, exist_ok=True)
                mx.random.seed(2026 + attempt * 131 + idx * 17)
                mx.clear_cache()
                t0 = time.perf_counter()
                vm = voice_meta[sp]
                trimmed, sr = generate_cloned_utterance(
                    engine_name=engine_name,
                    model=tts_model,
                    text=tts_txt,
                    ref_wav_path=vm["wav_abs"],
                    ref_text_source=vm.get("ref_text_source", ""),
                    target_lang=target_lang,
                    attempt=attempt,
                )
                sf.write(str(wav_p), trimmed, sr, subtype="PCM_16")
                gen_s = time.perf_counter() - t0
                print(
                    f"  synth [{it['utt_id']} {sp:8s}] key={ck} dur={len(trimmed)/sr:5.2f}s "
                    f"(orig={((it['t_end_ms']-it['t_start_ms'])/1000):5.2f}s) in {gen_s:5.2f}s"
                )
            del tts_model
            gc.collect()
            mx.clear_cache()

        # Pass B: 5-Gate MLX Audio QA
        to_verify = []
        for it in need_qa:
            sp = it["speaker"]
            tts_txt = it.get("target_tts", "")
            ck = make_tts_cache_key(engine_name, model_repo, sp, voice_meta[sp]["wav_sha256"], tts_txt, attempt)
            wav_p = cache_root / sp / f"{ck}.wav"
            meta_p = cache_root / sp / f"{ck}.json"
            if wav_p.exists() and not meta_p.exists():
                to_verify.append((it, ck, wav_p, meta_p, tts_txt))

        if to_verify:
            print(f"--- [Attempt {attempt + 1}/{max_retries}] Pass B: Running 5-Gate QA on {len(to_verify)} clip(s) ---")
            ecapa = EcapaSpeakerEmbeddingExtractor.from_pretrained()
            whisper = load_stt(whisper_repo)
            lang_tok = whisper.get_tokenizer(language=target_lang, task="transcribe")

            for it, ck, wav_p, meta_p, tts_txt in to_verify:
                uid = it["utt_id"]
                sp = it["speaker"]
                disp_txt = it.get("target_display") or tts_txt
                slot_s = (it["t_end_ms"] - it["t_start_ms"] + it.get("pause_after_ms", 0)) / 1000.0
                wav, sr = sf.read(str(wav_p), dtype="float32")
                dur_s = len(wav) / max(1, sr)
                is_short = dur_s < 1.80

                g15 = gate1_and_gate5_dsp(wav, sr, slot_s)
                wav16 = resample_16k(wav, sr)
                emb = np.array(ecapa.encode(wav16, 16000), dtype=np.float32)
                sims = {s: float(np.dot(emb, centroids[s])) for s in sp_ids}
                own_sim = sims[sp]
                other_max = max((v for k, v in sims.items() if k != sp), default=0.0)
                top1 = max(sims, key=sims.get)
                min_ecapa = 0.34 if is_short else 0.48
                gate3_pass = (own_sim >= min_ecapa) and (is_short or top1 == sp or (own_sim - other_max) > -0.03)

                mel = log_mel_spectrogram(wav16, n_mels=whisper.dims.n_mels)
                _, lprobs = whisper_detect_language(whisper, pad_or_trim(mel, N_FRAMES, axis=-2), lang_tok)
                p_tgt = float(lprobs.get(target_lang, 0.0))
                p_src = float(lprobs.get(source_lang, 0.0)) if source_lang != target_lang else 0.0
                gate4_pass = ((p_tgt >= 0.35 and p_src < 0.25) if is_short else (p_tgt >= 0.72 and p_src < 0.15))

                asr = whisper.generate(
                    str(wav_p),
                    language=target_lang,
                    initial_prompt=None,
                    word_timestamps=True,
                    condition_on_previous_text=False,
                    verbose=False,
                )
                asr_text = (asr.text if hasattr(asr, "text") else str(asr)).strip()
                words_target = [
                    {"word": w.get("word", "").strip(), "start": round(float(w["start"]), 3), "end": round(float(w["end"]), 3)}
                    for seg in getattr(asr, "segments", [])
                    for w in seg.get("words", [])
                    if w.get("word", "").strip()
                ]

                hyp_toks = normalize_for_wer(asr_text, target_lang=target_lang, equivalences=equivalences)
                ref_tts_toks = normalize_for_wer(tts_txt, target_lang=target_lang, equivalences=equivalences)
                ref_disp_toks = normalize_for_wer(disp_txt, target_lang=target_lang, equivalences=equivalences)

                wer = min(
                    edit_distance(ref_tts_toks, hyp_toks) / max(1, len(ref_tts_toks)),
                    edit_distance(ref_disp_toks, hyp_toks) / max(1, len(ref_disp_toks)),
                )
                cer = min(
                    edit_distance("".join(ref_tts_toks), "".join(hyp_toks)) / max(1, len("".join(ref_tts_toks))),
                    edit_distance("".join(ref_disp_toks), "".join(hyp_toks)) / max(1, len("".join(ref_disp_toks))),
                )
                gate2_pass = cer <= (0.12 if is_short else 0.07)

                all_pass = bool(g15["gate1_pass"] and gate2_pass and gate3_pass and gate4_pass and g15["gate5_pass"])
                composite_score = round(
                    (1.0 - cer) + 0.5 * own_sim + 0.2 * p_tgt - (0.3 if not g15["gate1_pass"] else 0.0), 4
                )

                meta = {
                    "utt_id": uid,
                    "speaker": sp,
                    "cache_key": ck,
                    "attempt": attempt,
                    "wav_path": str(wav_p),
                    "sample_rate": sr,
                    "dur_s": round(dur_s, 3),
                    "asr_back": asr_text,
                    "wer": round(float(wer), 4),
                    "cer": round(float(cer), 4),
                    "ecapa_own_sim": round(float(own_sim), 4),
                    "ecapa_top1": top1,
                    "p_target": round(p_tgt, 4),
                    "p_source": round(p_src, 4),
                    "gate1_pass": bool(g15["gate1_pass"]),
                    "gate2_pass": bool(gate2_pass),
                    "gate3_pass": bool(gate3_pass),
                    "gate4_pass": bool(gate4_pass),
                    "gate5_pass": bool(g15["gate5_pass"]),
                    "all_5_gates_pass": all_pass,
                    "composite_score": composite_score,
                    "words_target": words_target,
                }
                meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
                candidates_by_utt[uid].append(meta)
                if all_pass:
                    resolved[uid] = meta
                tag = "PASS" if all_pass else "RETRY"
                print(
                    f"  qa    [{uid} {sp:8s}] {tag:5s} | CER={cer*100:4.1f}% | ECAPA={own_sim:.3f} ({top1}) | "
                    f"P({target_lang})={p_tgt:.2f} | dur={meta['dur_s']:5.2f}s | '{asr_text}'"
                )

            del whisper, ecapa
            gc.collect()
            mx.clear_cache()

    manifest = []
    flagged = []
    for it in items:
        uid = it["utt_id"]
        if it.get("action") == "drop":
            manifest.append({"utt_id": uid, "action": "drop"})
            continue
        if uid in resolved:
            chosen = resolved[uid]
        else:
            cands = sorted(candidates_by_utt[uid], key=lambda c: c["composite_score"], reverse=True)
            chosen = cands[0]
            flagged.append(chosen)
        manifest.append({**it, "tts_meta": chosen})

    out_manifest = paths.work_dir / f"06_voices_{chapter_id}.jsonl"
    out_manifest.write_text("\n".join(json.dumps(m, ensure_ascii=False) for m in manifest) + "\n", encoding="utf-8")
    print(
        f"\n[{chapter_id}] Stage 6 complete: {len(resolved)}/{len(candidates_by_utt)} passed all 5 gates "
        f"({len(flagged)} fallback best-of-N) -> {out_manifest}"
    )
    return out_manifest


def run_chapters_isolated(
    workspace: Path,
    episode_arg: str,
    show_arg: str | None,
    chapter_ids: list[str],
) -> None:
    """Spawn each chapter's Stage 6 synthesis in an isolated child process to reclaim 100% of Metal GPU RAM."""
    caff = shutil.which("caffeinate")
    caff_proc = subprocess.Popen([caff, "-i", "-w", str(os.getpid())]) if caff else None
    t0 = time.perf_counter()
    try:
        for idx, cid in enumerate(chapter_ids, start=1):
            c0 = time.perf_counter()
            print(f"\n{'=' * 72}\n>>> [{idx:02d}/{len(chapter_ids):02d}] Synthesizing & Verifying Chapter {cid}\n{'=' * 72}", flush=True)
            cmd = [
                sys.executable, "-u", "-m", "podcast_translator",
                "synthesize", "--workspace", str(workspace), "--episode", episode_arg, "--chapter", cid,
            ]
            if show_arg:
                cmd.extend(["--show", show_arg])
            proc = subprocess.run(cmd)
            if proc.returncode != 0:
                raise RuntimeError(f"Stage 6 failed on chapter '{cid}' (exit code {proc.returncode})")
            print(f">>> [{cid}] Completed in {time.perf_counter() - c0:.1f}s (cumulative {(time.perf_counter() - t0)/60:.1f}m)", flush=True)
    finally:
        if caff_proc is not None and caff_proc.poll() is None:
            caff_proc.terminate()
