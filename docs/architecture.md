# Architecture & Data Contracts

`podcast-translator` (`podtrans`) separates deterministic media/ML processing (Stages 0, 1, 2, 6, 7, 8, 9, 10) from human- or LLM-reviewed linguistic judgement stages (Stages 3a, 3b, 4, 5), connected by strict JSONL and TOML schemas and deterministic validators.

---

## 1. Core Architectural Principles

### Timestamp-Anchored Utterance Spine (`u_<ms>`)
Every utterance is keyed by its source start timestamp in milliseconds (`utt_id = "u_0015180"`, with `.a`/`.b` suffixes if manually split during reconciliation).
- Dropping non-speech interjections (`"action": "drop"`) or splitting an utterance in Chapter 3 never shifts IDs in Chapter 4.
- Vertical-slice pilot runs (`--chapter ch01`) produce the exact same utterance IDs and `sha256` TTS cache keys as full-episode production runs.

### Dual Target Script (`target_display` vs. `target_tts`)
Technical podcasts regularly mix domain acronyms, version numbers, mathematical exponents, and code identifiers that look clean on screen but fail when fed raw into neural TTS models (or look unreadable on screen if written phonetically). Every translated utterance carries two fields:
- **`target_display`**: Canonical written orthography (`"Latency dropped 42.5% under API v2 at 2^16 concurrent connections."`) → drives glossary validation, burned-in video captions, `.srt`/`.vtt` subtitles, and `transcript.{md,html}`.
- **`target_tts`**: Phonetic, digit-free spoken expansion (`"Latency dropped forty-two point five percent under A P I version two at two to the sixteenth concurrent connections."`) → drives Stage 6 TTS generation and round-trip ASR verification.

### Zero-Dead-Air Audio-Driven Video Timeline
Cross-lingual TTS typically speaks cleaner and 15–25% more concisely than unscripted source conversation. Pinning dubbed lines back to source timestamps injects 2–5 second silences mid-thought.
Instead, Stage 7 packs natural `1.00×` synthesized utterances sequentially using configurable conversational pauses:
- `pause_clause_s` (`0.16 s`) — intra-speaker non-terminal clause boundary
- `pause_sentence_s` (`0.32 s`) — intra-speaker sentence boundary (`.`, `?`, `!`)
- `pause_turn_handoff_s` (`0.42 s`) — speaker change (active-speaker avatar highlight switches cleanly at the midpoint of this handoff pause)
- `pause_chapter_s` (`0.60 s`) — chapter transition (visual slide cut occurs at the midpoint of this chapter pause)

To guarantee **`0.000 s` A/V sync drift**, total master audio samples snap to an exact integer multiple of `samples_per_frame = sample_rate_hz // fps` (e.g. `48000 // 25 = 1920` samples/frame).

### Unified-Memory Isolation on Apple Silicon (16 GB Safe)
Running a multi-gigabyte voice-cloning model simultaneously alongside Whisper Large-v3 and ECAPA-TDNN causes unified-memory swap thrashing on 16 GB machines. `podtrans` avoids this at two levels:
1. **Intra-chapter Pass A / Pass B split (`synthesize_chapter`)**: Pass A loads only the TTS model, generates all pending uncached clips, deletes the model, and clears Metal cache (`mx.clear_cache()`). Pass B then loads Whisper + ECAPA to evaluate all 5 QA gates.
2. **Inter-chapter process isolation (`run_chapters_isolated`)**: `podtrans run` spawns a fresh Python child process per chapter (`ch01`..`chNN`), returning 100% of GPU and heap allocations to the OS between chapters while holding a `caffeinate -i` assertion so unattended multi-hour runs never sleep.

### Content-Addressed Per-Utterance Caching
Each synthesized take caches at:
```text
episodes/<episode>/work/cache/tts/<speaker>/<sha256_16>.wav
episodes/<episode>/work/cache/tts/<speaker>/<sha256_16>.json
```
where the hash covers `(engine, model_repo, speaker, voice_ref_sha256, target_tts, attempt)`.
- Crash recovery is automatic down to the individual utterance.
- Updating one line in `ch05_05_script.jsonl` regenerates only that single WAV and re-assembles the episode in minutes.

---

## 2. Stage-by-Stage Data Contracts

### Stage 0 — Ingest (`work/00_ingest.json`)
Probes source media via `ffprobe` and extracts:
- `work/audio_48k_stereo.wav` (`48 kHz` PCM16 stereo — master source for voice cloning & music beds)
- `work/audio_16k_mono.wav` (`16 kHz` PCM16 mono — input for pause-chunked Whisper & ECAPA)

### Stage 1 & 2 — Video Scan, Voice Mining & Diarized Utterances
- **`work/02_video_scan.json`**: Native-FPS active-speaker ring runs and frame-exact slide transition cuts (`ds`).
- **`shows/<show>/voices/<speaker>.{wav,toml}` + `speaker_centroids.npz`**: Pause-snapped `6.3–9.6 s` `48 kHz` mono reference clips leveled to `-20 dBFS` speech-gated RMS, verified for intra-clip split-half ECAPA consistency (`half_sim >= 0.62`) and inter-speaker margin, plus normalized 192-D speaker centroids.
- **`data/<ch>_02_utterances.jsonl`** (one JSON object per utterance):
  ```json
  {
    "utt_id": "u_0012400",
    "chapter_id": "ch01",
    "turn_id": "ch01_turn_02",
    "t_start_ms": 12400,
    "t_end_ms": 18920,
    "pause_after_ms": 340,
    "speaker": "marco",
    "track": "main",
    "kind": "speech",
    "source_text": "En la versión dos logramos reducir la latencia media en un cuarenta por ciento."
  }
  ```

### Stage 5 — Dual Script (`data/<ch>_05_script.jsonl`)
Validated 1-to-1 against `<ch>_02_utterances.jsonl` by `podtrans validate`:
```json
{
  "utt_id": "u_0012400",
  "chapter_id": "ch01",
  "turn_id": "ch01_turn_02",
  "t_start_ms": 12400,
  "t_end_ms": 18920,
  "pause_after_ms": 340,
  "speaker": "marco",
  "action": "speak",
  "source_text": "En la versión dos logramos reducir la latencia media en un cuarenta por ciento.",
  "target_display": "In API v2, we reduced median latency by 40%.",
  "target_tts": "In A P I version two, we reduced median latency by forty percent."
}
```
Set `"action": "drop"` (with empty strings allowed for `target_display` / `target_tts`) to omit non-verbal throat-clears or pure laughter fragments while preserving ID bijection.

### Stage 6 — 5-Gate Audio QA (`work/06_voices_<ch>.jsonl`)
Every candidate clip must pass all five automated gates (up to `max_qa_retries` attempts; if all attempts flag a gate, the highest `composite_score` take is selected and recorded):
1. **Gate 1 (Boundaries & Babble):** Tail `35 ms` RMS `<= -28 dBFS` (no mid-phoneme cutoff) and max internal silence gap `<= 1.15 s` (no autoregressive pause/babble hallucination).
2. **Gate 2 (Round-Trip ASR Intelligibility):** Unprompted Whisper CER `<= 7.0%` (`<= 12.0%` for `< 1.8 s` interjections) against `min(CER(asr, target_tts), CER(asr, target_display))` using dynamic glossary phonetic equivalences.
3. **Gate 3 (Speaker Likeness):** 192-D VoxCeleb ECAPA cosine similarity `>= 0.48` (`>= 0.34` on `< 1.8 s` clips) and top-1 speaker match (within `0.03` margin).
4. **Gate 4 (Acoustic Language ID):** Whisper `detect_language` `P(target_lang) >= 0.72` and `P(source_lang) < 0.15` (relaxed on `< 1.8 s` 1-word interjections), preventing source-language accent collapse.
5. **Gate 5 (DSP Integrity):** Peak `< 0.999`, DC offset `<= 0.01`, max sample jump `<= 0.68`, and `>10 kHz` vs `300–4000 Hz` spectral ratio `<= -2.0 dB` (catches vocoder screech).

### Stages 7–10 — Assembly & Frame-Reuse Compositing
- **Audio Mastering:** Utterances are high-passed at `75 Hz`, speech-gated to `-18.0 LUFS` with `12 ms` Hann fades, placed over a `-62 dBFS` warm room-tone bed (`100–1600 Hz`), master-leveled to `-16.5 LUFS`, and soft-knee true-peak limited at `-1.0 dBTP`.
- **Frame-Byte Reuse Encoding:** Static slide + avatar + caption states change only ~1.4% of frames at `25 fps`. Caching the serialized `1920×1080×3` RGB byte buffer across identical consecutive `(chapter_id, active_speaker, caption_idx)` tuples skips `98.5%+` of NumPy array copies and encodes `1080p25` H.264 (`bt709`) at `250–350+ fps`.
