"""Stages 1 & 2c: Pause-chunked Whisper ASR + external subtitle context + ring/ECAPA speaker diarization."""
from __future__ import annotations

import gc
import json
import re
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from podcast_translator.config import WorkspacePaths, is_unspaced_lang

# Sentence and clause marks, ASCII plus the full-width forms Whisper writes in Chinese and Japanese
SENTENCE_END_MARKS = (".", "?", "!", "。", "？", "！")
CLAUSE_END_MARKS = (",", ";", ":", "，", "、", "；", "：")

# Thai and Lao write no sentence punctuation; Whisper marks their phrase breaks with a space
SPACE_BREAK_LANGS = frozenset({"th", "lo"})

# Script characters per English word, measured on short sample sentences against their English translations
# (zh 1.59, ja 3.21, th 4.11; yue assumed like zh; others default to 2). Used only to keep a voice reference
# clip inside its word-count window
_CHARS_PER_WORD = {"zh": 1.6, "yue": 1.6, "ja": 3.2, "th": 4.1}


def ends_sentence(word: str) -> bool:
    return word.endswith(SENTENCE_END_MARKS)


def ends_clause(word: str) -> bool:
    return word.endswith(CLAUSE_END_MARKS)


def boundary_after(word: dict, next_word: dict | None, source_lang: str) -> tuple[bool, bool]:
    """(sentence end, clause end) after a word piece.

    Spaced languages use the punctuation marks alone, as before. In unspaced scripts Whisper can split a number
    into pieces ('20,' + '000', '1.' + '5'), so a mark between two digits is not a boundary; and in Thai and Lao a
    space before the next piece is a clause break
    """
    text = word["word"]
    if not is_unspaced_lang(source_lang):
        return ends_sentence(text), ends_clause(text)
    nxt = next_word["word"] if next_word else ""
    if text[-2:-1].isdigit() and nxt[:1].isdigit():
        return False, False
    sent, clause = ends_sentence(text), ends_clause(text)
    base = source_lang.lower().split("-")[0]
    if not sent and next_word is not None and next_word.get("space_before") and base in SPACE_BREAK_LANGS:
        clause = True
    return sent, clause


def join_asr_words(words: list[dict], source_lang: str) -> str:
    """Join Whisper word pieces into utterance text.

    Spaced languages join with single spaces. For unspaced scripts (zh, ja, yue, th, lo, my) Whisper's pieces
    are sub-word fragments ('比', '特', '币' or 'B', 'log', 'stream'), so they are joined as Whisper wrote them:
    a space only where the piece itself began with one (between two English words, for example)
    """
    if not is_unspaced_lang(source_lang):
        return " ".join(w["word"] for w in words)
    parts: list[str] = []
    for i, w in enumerate(words):
        if i and w.get("space_before"):
            parts.append(" ")
        parts.append(w["word"])
    return "".join(parts)


def count_spoken_words(text: str, lang_code: str) -> int:
    """Word count for spaced languages; for unspaced scripts, Latin runs count as words and other characters by length"""
    if not is_unspaced_lang(lang_code):
        return len(text.split())
    n_latin = len(re.findall(r"[A-Za-z0-9]+", text))
    n_other = len(re.findall(r"[^\W\dA-Za-z_]", text))
    per_word = _CHARS_PER_WORD.get(lang_code.lower().split("-")[0], 2.0)
    return n_latin + round(n_other / per_word)


def find_pause_chunks(audio_16k: np.ndarray, t_start: float, t_end: float, sr: int = 16000) -> list[tuple[float, float]]:
    """Split [t_start, t_end] into 16-25s chunks snapped to local energy minima so no word is cut mid-phoneme."""
    hop = int(0.02 * sr)
    s0 = max(0, int(t_start * sr))
    e0 = min(len(audio_16k), int(t_end * sr))
    seg = audio_16k[s0:e0]
    nf = len(seg) // hop
    if nf == 0:
        return []
    frames = seg[: nf * hop].reshape(nf, hop)
    fdb = 10.0 * np.log10(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    smooth = np.convolve(fdb, np.ones(8) / 8.0, mode="same")

    chunks = []
    cur_f = 0
    while (nf - cur_f) * 0.02 > 25.0:
        lo_f = cur_f + int(16.0 / 0.02)
        hi_f = min(nf - int(4.0 / 0.02), cur_f + int(24.5 / 0.02))
        cut_f = lo_f + int(np.argmin(smooth[lo_f : hi_f + 1]))
        chunks.append((round(t_start + cur_f * 0.02, 3), round(t_start + cut_f * 0.02, 3)))
        cur_f = cut_f
    if cur_f < nf:
        chunks.append((round(t_start + cur_f * 0.02, 3), round(t_end, 3)))
    return chunks


def snap_boundary_to_pause(audio_16k: np.ndarray, target_s: float, radius_s: float = 2.2, sr: int = 16000) -> float:
    """Snap a chapter boundary timestamp within +-radius_s to the quietest 200 ms acoustic pause."""
    lo_s = max(0.0, target_s - radius_s)
    hi_s = min(len(audio_16k) / sr, target_s + radius_s)
    seg = audio_16k[int(lo_s * sr) : int(hi_s * sr)]
    hop = int(0.02 * sr)
    nf = len(seg) // hop
    if nf < 10:
        return round(target_s, 3)
    frames = seg[: nf * hop].reshape(nf, hop)
    fdb = 10.0 * np.log10(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    smooth = np.convolve(fdb, np.ones(10) / 10.0, mode="same")
    best_f = int(np.argmin(smooth))
    return round(lo_s + best_f * 0.02, 3)


def ring_speaker_in_span(ring_runs: list[dict], ts: float, te: float) -> str:
    overlap: dict[str, float] = {}
    for r in ring_runs:
        ov = max(0.0, min(te, r["t_end_s"]) - max(ts, r["t_start_s"]))
        if ov > 0:
            overlap[r["speaker"]] = overlap.get(r["speaker"], 0.0) + ov
    if not overlap:
        return "unknown"
    return max(overlap, key=overlap.get)


def load_json3_sub_context(sub_path: Path | None, ts: float, te: float) -> str:
    if not sub_path or not sub_path.exists():
        return ""
    evs = json.loads(sub_path.read_text(encoding="utf-8")).get("events", [])
    parts = []
    for ev in evs:
        es = ev.get("tStartMs", 0) / 1000.0
        ee = es + ev.get("dDurationMs", 0) / 1000.0
        if ee > ts + 0.15 and es < te - 0.15:
            txt = "".join(s.get("utf8", "") for s in (ev.get("segs") or [])).strip()
            if txt:
                parts.append(txt.replace("\n", " "))
    return " ".join(parts)


def apply_glossary_asr_replacements(text: str, glossary_cfg: dict) -> str:
    """Apply optional deterministic regex cleanups configured under [[asr_fixes]] in glossary.toml."""
    out = text
    for fix in glossary_cfg.get("asr_fixes", []):
        flags = re.I if fix.get("ignore_case", True) else 0
        out = re.sub(fix["pattern"], fix["replacement"], out, flags=flags)
    return re.sub(r"\s+", " ", out).strip()


def build_chapter_whisper_prompt(show_cfg: dict, glossary_cfg: dict, episode_cfg: dict, ch_meta: dict) -> str:
    """Build a compact (<90-token) domain-aware Whisper initial_prompt that stays active in every 22s chunk."""
    speakers = ", ".join(s["name"] for s in episode_cfg.get("speakers", []))
    terms = [t.get("target_display", "") for t in glossary_cfg.get("terms", []) if t.get("target_display")][:24]
    ch_title = ch_meta.get("title_source") or ch_meta.get("id", "")
    parts = [f"{show_cfg['show']['name']} ({speakers}).", ch_title]
    if terms:
        parts.append(", ".join(terms) + ".")
    return " ".join(parts)[:380]


def transcribe_episode(
    paths: WorkspacePaths,
    show_cfg: dict,
    glossary_cfg: dict,
    episode_cfg: dict,
    only_chapter: str | None = None,
) -> int:
    """Run pause-chunked Whisper + ring/ECAPA speaker attribution across spoken chapters."""
    import mlx.core as mx
    from mlx_audio.codec.models.ecapa_tdnn.speaker import EcapaSpeakerEmbeddingExtractor
    from mlx_audio.stt.utils import load as load_stt

    t0 = time.perf_counter()
    audio_16k, sr = sf.read(str(paths.work_dir / "audio_16k_mono.wav"), dtype="float32")
    if sr != 16000:
        raise ValueError(f"Expected 16000 Hz audio_16k_mono.wav, got {sr}")

    centroids_path = paths.voices_dir / "speaker_centroids.npz"
    if not centroids_path.exists():
        raise FileNotFoundError(f"Missing {centroids_path}; run `podtrans mine-voices` first.")
    centroids_npz = np.load(str(centroids_path))
    centroids = {k: centroids_npz[k] for k in centroids_npz.files}
    sp_ids = list(centroids.keys())

    scan_path = paths.work_dir / "02_video_scan.json"
    scan = json.loads(scan_path.read_text(encoding="utf-8")) if scan_path.exists() else {"slide_cuts": [], "ring_runs": []}
    cuts_map = {c["chapter_id"]: float(c["time_s"]) for c in scan.get("slide_cuts", [])}

    chapters = sorted(episode_cfg.get("chapters", []), key=lambda c: c["num"])
    music_cfg = episode_cfg.get("music", {})
    outro_cid = music_cfg.get("outro_chapter_id")
    spoken_end_s = float(music_cfg.get("outro_instrumental_start_s", len(audio_16k) / sr))

    spoken_chapters = [c for c in chapters if c["id"] != outro_cid and not c.get("music_only", False)]
    boundaries: dict[int, float] = {}
    for idx, ch in enumerate(spoken_chapters):
        if idx == 0:
            boundaries[idx] = 0.0
        else:
            raw_t = cuts_map.get(ch["id"], float(ch.get("start_s", 0.0)))
            boundaries[idx] = snap_boundary_to_pause(audio_16k, raw_t, radius_s=2.2, sr=sr)
    boundaries[len(spoken_chapters)] = spoken_end_s

    chapter_spans = [
        (ch, boundaries[idx], boundaries[idx + 1])
        for idx, ch in enumerate(spoken_chapters)
        if only_chapter is None or ch["id"] == only_chapter
    ]

    source_lang = show_cfg["show"]["source_language"]
    whisper_repo = show_cfg.get("asr", {}).get("whisper_model", "mlx-community/whisper-large-v3-turbo-asr-fp16")
    whisper = load_stt(whisper_repo)

    words_by_chapter: dict[str, list[dict]] = {}
    for ch_meta, ts, te in chapter_spans:
        cid = ch_meta["id"]
        if (paths.data_dir / f"{cid}_02_utterances.jsonl").exists() and only_chapter is None:
            print(f"[{cid}] Skipping (already reconciled in data/{cid}_02_utterances.jsonl)")
            continue

        chunks = find_pause_chunks(audio_16k, ts, te, sr)
        prompt = build_chapter_whisper_prompt(show_cfg, glossary_cfg, episode_cfg, ch_meta)
        ch_words: list[dict] = []

        for c_idx, (cs, ce) in enumerate(chunks):
            clip = audio_16k[int(cs * sr) : int(ce * sr)]
            tmp_wav = paths.work_dir / f"_tmp_{cid}_{c_idx}.wav"
            sf.write(str(tmp_wav), clip, sr)
            mx.clear_cache()
            res = whisper.generate(
                str(tmp_wav),
                language=source_lang,
                initial_prompt=prompt,
                word_timestamps=True,
                condition_on_previous_text=False,
                verbose=False,
            )
            tmp_wav.unlink(missing_ok=True)
            for seg in getattr(res, "segments", []):
                for w in seg.get("words", []):
                    w_raw = w.get("word", "")
                    w_txt = w_raw.strip()
                    if not w_txt:
                        continue
                    ws = round(cs + float(w["start"]), 3)
                    we = round(cs + float(w["end"]), 3)
                    ch_words.append({
                        "w_id": f"{cid}_w_{len(ch_words)+1:05d}",
                        "t_start_s": ws,
                        "t_end_s": max(ws + 0.04, we),
                        "word": w_txt,
                        "space_before": w_raw[:1].isspace(),
                        "prob": round(float(w.get("probability", 1.0)), 3),
                    })

        words_out = paths.work_dir / f"01_words_{cid}.jsonl"
        words_out.write_text("\n".join(json.dumps(w, ensure_ascii=False) for w in ch_words) + "\n", encoding="utf-8")
        words_by_chapter[cid] = ch_words

    del whisper
    gc.collect()
    mx.clear_cache()

    ecapa = EcapaSpeakerEmbeddingExtractor.from_pretrained()
    subs_auto = paths.work_dir / "ytsubs" / f"subs.{source_lang}.json3"
    subs_creator_matches = sorted((paths.work_dir / "ytsubs").glob(f"subs.{source_lang}-*.json3"))
    subs_creator = subs_creator_matches[0] if subs_creator_matches else None

    total_utts = 0
    for ch_meta, ts, te in chapter_spans:
        cid = ch_meta["id"]
        if cid not in words_by_chapter:
            continue
        words = words_by_chapter[cid]
        ring_runs = [r for r in scan.get("ring_runs", []) if r["t_end_s"] > ts and r["t_start_s"] < te and not r["in_outro"]]
        switch_times = [r["t_start_s"] for r in ring_runs if ts + 0.5 < r["t_start_s"] < te - 0.5]

        utterances: list[dict] = []
        cur_words: list[dict] = []

        def flush_utt(wlist: list[dict]) -> None:
            if not wlist:
                return
            uts = wlist[0]["t_start_s"]
            ute = wlist[-1]["t_end_s"]
            raw_txt = apply_glossary_asr_replacements(join_asr_words(wlist, source_lang), glossary_cfg)
            if not raw_txt:
                return
            ring_sp = ring_speaker_in_span(ring_runs, uts, ute) if ring_runs else "unknown"

            clip16 = audio_16k[int(uts * sr) : int(ute * sr)]
            ecapa_sp = ring_sp if ring_sp in sp_ids else sp_ids[0]
            sims: dict[str, float] = {}
            if len(clip16) >= int(0.85 * sr):
                emb = np.array(ecapa.encode(clip16, sr), dtype=np.float32)
                sims = {s: float(np.dot(emb, centroids[s])) for s in sp_ids}
                ecapa_sp = max(sims, key=sims.get)

            if ring_sp in sp_ids:
                final_sp = ring_sp
                sp_source = "video_ring+ecapa"
                if sims and ecapa_sp != final_sp and len(clip16) >= int(1.25 * sr):
                    if (sims[ecapa_sp] - sims.get(final_sp, 0.0)) > 0.13:
                        final_sp = ecapa_sp
                        sp_source = "ecapa_override"
            else:
                final_sp = ecapa_sp
                sp_source = "ecapa_only"

            utt_ms = int(round(uts * 1000))
            utterances.append({
                "utt_id": f"u_{utt_ms:07d}",
                "chapter_id": cid,
                "t_start_ms": utt_ms,
                "t_end_ms": int(round(ute * 1000)),
                "duration_s": round(ute - uts, 3),
                "speaker": final_sp,
                "ring_speaker": ring_sp,
                "ecapa_top1": ecapa_sp,
                "ecapa_sim": round(sims[final_sp], 4) if sims and final_sp in sims else None,
                "speaker_source": sp_source,
                "track": "main",
                "kind": "speech",
                "source_text": raw_txt,
                "creator_sub_ref": load_json3_sub_context(subs_creator, uts, ute),
                "auto_sub_ref": load_json3_sub_context(subs_auto, uts, ute),
            })

        for i, w in enumerate(words):
            cur_words.append(w)
            if i == len(words) - 1:
                flush_utt(cur_words)
                cur_words = []
                break
            nxt = words[i + 1]
            gap = nxt["t_start_s"] - w["t_end_s"]
            dur = w["t_end_s"] - cur_words[0]["t_start_s"]
            ends_sent, ends_cl = boundary_after(w, nxt, source_lang)
            near_switch = any(abs(sw - w["t_end_s"]) <= 0.55 for sw in switch_times)
            ring_now = ring_speaker_in_span(ring_runs, cur_words[0]["t_start_s"], w["t_end_s"]) if ring_runs else ""
            ring_next = ring_speaker_in_span(ring_runs, nxt["t_start_s"], min(te, nxt["t_start_s"] + 1.5)) if ring_runs else ""

            should_split = (
                (near_switch and ring_next != ring_now and (ends_sent or ends_cl or gap >= 0.14 or dur >= 2.2))
                or (ends_sent and dur >= 4.0)
                or (ends_sent and gap >= 0.28 and dur >= 1.6)
                or ((ends_cl or gap >= 0.32) and dur >= 9.0)
                or (dur >= 12.0 and gap >= 0.10)
            )
            if should_split:
                flush_utt(cur_words)
                cur_words = []

        seen_ids: set[str] = set()
        turn_idx = 0
        for idx, u in enumerate(utterances):
            while u["utt_id"] in seen_ids:
                u["t_start_ms"] += 1
                u["utt_id"] = f"u_{u['t_start_ms']:07d}"
            seen_ids.add(u["utt_id"])
            if idx == 0 or u["speaker"] != utterances[idx - 1]["speaker"]:
                turn_idx += 1
            u["turn_id"] = f"{cid}_turn_{turn_idx:02d}"
            next_ms = utterances[idx + 1]["t_start_ms"] if idx + 1 < len(utterances) else int(round(te * 1000))
            u["pause_after_ms"] = max(0, next_ms - u["t_end_ms"])

        raw_utts_out = paths.work_dir / f"02_utterances_raw_{cid}.jsonl"
        raw_utts_out.write_text("\n".join(json.dumps(u, ensure_ascii=False) for u in utterances) + "\n", encoding="utf-8")
        total_utts += len(utterances)
        print(f"[{cid}] Diarized {len(utterances):3d} utterances across {turn_idx:2d} turns -> {raw_utts_out}")

    print(f"Transcription & diarization completed in {time.perf_counter() - t0:.1f}s ({total_utts} utterances).")
    return total_utts
