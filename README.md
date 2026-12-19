# podcast-translator (`podtrans`)

A local, Apple Silicon–native pipeline for dubbing multi-speaker podcasts from any source language into any target language—complete with per-speaker voice cloning, localized `1920×1080` editorial slides, active-speaker highlight sync, zero-dead-air conversational pacing, synced subtitles, side-by-side transcripts, and automated 5-gate audio QA.

---

## Highlights

- **Zero-Dead-Air Audio-Driven Video Sync:** Rather than padding dubbed lines with multi-second silences to match hesitant source-language pacing, `podtrans` packs natural `1.00×` synthesized speech with studio-edited conversational pauses (`0.16 s` clause, `0.32 s` sentence, `0.42 s` speaker handoff, `0.60 s` chapter cut) and drives slide cuts, active-speaker avatar highlights, and burned-in captions directly from the clean target-language audio timeline (`~94–95%` active speech duty cycle, `0.000 s` A/V drift, zero time-stretch artifacts).
- **Three Show Modes (`slides_and_avatars`, `slides_only`, `audio_only`):** Works for full infographic video podcasts with active-speaker avatar rings, slide-deck video podcasts, or pure audio podcasts.
- **Dual Target Script (`target_display` vs. `target_tts`):** Cleanly separates canonical written orthography (`API v2`, `99.95%`, `2^64`, `PostgreSQL 17`) used in captions, `.srt`/`.vtt`, and side-by-side transcripts from deterministic phonetic TTS expansions (`"A P I version two"`, `"ninety-nine point nine five percent"`, `"two to the sixty-fourth"`, `"Postgres Q L seventeen"`).
- **5-Gate Automated Audio QA:** Every synthesized utterance is verified across five gates—DSP mid-phoneme truncation & internal babble checks, unprompted round-trip Whisper WER/CER (with dynamic glossary phonetic equivalences), 192-D VoxCeleb ECAPA cross-lingual speaker similarity, Whisper acoustic language-ID (`P(target)` vs. `P(source)`), and clipping/DC/click/high-frequency screech checks—automatically retrying with alternate seeds/CFG schedules when needed.
- **16 GB Unified-Memory Safe & Crash-Resumable:** Decouples TTS synthesis (Pass A) from MLX verification models (Pass B) inside per-chapter child processes so macOS reclaims 100% of Metal GPU memory between chapters. Every utterance caches by `sha256(engine, model, voice_ref_sha256, target_tts, attempt)`—editing one line regenerates only that single clip.
- **High-Throughput Rendering (`250–350+ fps`):** Headless Chrome/Chromium renders 9 composable HTML/CSS slide primitives (with JS zero-overflow autofit) and batched caption sprite sheets, while a frame-byte reuse pipe feeds `libx264` (`bt709`) without redundant frame serialization.

---

## Pipeline Overview

```mermaid
flowchart TD
    A["Stage 0: Ingest (podtrans ingest)<br/>48 kHz stereo + 16 kHz mono WAVs"] --> B["Stage 2a: Video Scan (podtrans scan-video)<br/>Native-FPS highlight rings, slide cuts & static avatars"]
    A --> C["Stage 2b: Voice Mining (podtrans mine-voices)<br/>Pause-snapped 48 kHz references + 192-D ECAPA centroids"]
    B --> D["Stages 1 & 2c: Transcribe (podtrans transcribe)<br/>22s pause-chunked Whisper + subtitle context + ECAPA diarization"]
    C --> D
    D --> E["Stages 3-5: Judgement & Validation (podtrans validate)<br/>Slide JSONs + chapter-sharded target_display / target_tts scripts"]
    E --> F["Stage 8a: Slide Render (podtrans render-slides)<br/>Headless Chrome 9-primitive HTML/CSS + zero-overflow autofit"]
    E --> G["Stage 6: Voice Synthesis & 5-Gate QA (podtrans synthesize)<br/>Content-addressed MLX TTS + Whisper/ECAPA/DSP verification"]
    F --> H["Stages 7-10: Assemble (podtrans assemble)<br/>Zero-dead-air 48 kHz mix, SRT/VTT, 1080p MP4, transcripts & QA report"]
    G --> H
```

---

## Prerequisites

- **macOS on Apple Silicon** (M1 / M2 / M3 / M4; tested on fanless 16 GB unified memory) for MLX GPU acceleration (`transcribe`, `mine-voices`, `bakeoff`, `synthesize`). Pure validation, slide rendering, and tests also run on CPU/Linux.
- **Python 3.11+**
- **FFmpeg** (`ffmpeg` and `ffprobe` on `PATH`, e.g. `brew install ffmpeg`)
- **Google Chrome or Chromium** (for `slides_and_avatars` / `slides_only` HTML/CSS slide and caption rendering; override path via `CHROME_BIN` if non-standard)

---

## Installation

```bash
git clone https://github.com/Rob1Ham/podcast-translator.git
cd podcast-translator

python3 -m venv .venv
source .venv/bin/activate

# Core package + Apple Silicon MLX speech/TTS stack
pip install -e ".[mlx,dev]"
```

Verify the CLI and test suite:

```bash
podtrans --help
pytest
```

---

## Quickstart

### 1. Scaffold a Show and Episode

A **show** (`shows/<show_id>/`) stores reusable settings across episodes: layout geometry, CSS slide template, speaker voice references (`voices/`), and a shared `glossary.toml`. An **episode** (`episodes/<episode_id>/`) holds per-episode chapters, speakers, intermediate `work/` caches, reviewed `data/` scripts, and final `output/` deliverables.

```bash
podtrans init-show \
  --show systems_roundtable \
  --name "Systems Roundtable" \
  --source-lang es \
  --target-lang en \
  --video-mode slides_and_avatars

podtrans init-episode \
  --show systems_roundtable \
  --episode ep001 \
  --title-source "Sistemas Distribuidos en Producción" \
  --title-target "Distributed Systems in Production"
```

Place or symlink your source media file at `episodes/ep001/work/source.webm` (or update `source_media` in `episodes/ep001/episode.toml`), and configure your speakers and chapters in `episode.toml`.

### 2. Ingest Media, Scan Video Layout & Mine Speaker Voices

```bash
# Stage 0: Extract 48 kHz stereo master WAV and 16 kHz mono ASR WAV
podtrans ingest --episode ep001

# Stage 2a (video modes only): Native-FPS scan of active-speaker rings & slide cuts + avatar extraction
podtrans scan-video --episode ep001 --extract-avatars

# Stage 2b: Mine clean 6-10s 48 kHz voice references and 192-D VoxCeleb ECAPA speaker centroids
podtrans mine-voices --episode ep001
```

*(Optional)* Run a multi-engine voice-cloning bake-off (`VoxCPM2`, `Qwen3-TTS` ICL & x-vector, `Chatterbox`) on 10–15 sample lines before committing to a full episode:

```bash
podtrans bakeoff --episode ep001 --lines episodes/ep001/data/bakeoff_lines.jsonl
```

### 3. Transcribe & Diarize Chapters

```bash
podtrans transcribe --episode ep001
```

This writes raw word timings (`work/01_words_<ch>.jsonl`) and diarized utterances (`work/02_utterances_raw_<ch>.jsonl`) keyed by stable millisecond timestamps (`u_0015180`).

### 4. Reconcile, Translate & Validate (`Stages 3–5`)

Follow [docs/judgement_stages.md](docs/judgement_stages.md) to produce per-chapter reconciled utterances (`data/<ch>_02_utterances.jsonl`), dual display/TTS scripts (`data/<ch>_05_script.jsonl`), and localized slide specs (`data/<ch>_05_slides.json`). Validate all invariants deterministically before starting TTS:

```bash
podtrans validate --episode ep001
podtrans render-slides --episode ep001
```

### 5. Synthesize Voices & Assemble Final Deliverables

Run Stage 6 synthesis + 5-gate QA across all spoken chapters (each chapter isolated in its own child process with `caffeinate` idle-sleep protection) followed by Stages 7–10 zero-dead-air mixing, caption rendering, `1080p` MP4 encoding, transcripts, and QA verification:

```bash
podtrans run --episode ep001
```

Or pilot a single chapter end-to-end first:

```bash
podtrans synthesize --episode ep001 --chapter ch01
podtrans assemble --episode ep001 --chapter ch01
```

### Deliverables Written to `episodes/<episode>/output/`

| File | Description |
|---|---|
| `<episode>-<lang>.mp4` | Standalone `1920×1080` (`bt709`) zero-dead-air video with localized slides, synced active-speaker avatars, burned-in captions, audio language tag, and `[CHAPTER]` markers |
| `<episode>-<lang>-audio.m4a` | Clean `48 kHz` stereo AAC podcast feed (`-16.5 LUFS`, `-1.0 dBTP`) |
| `<episode>-<lang>.srt` / `.vtt` | Frame-quantized subtitles synced to the clean dubbed timeline |
| `transcript.md` / `transcript.html` | Side-by-side source/target transcript listing both dubbed and original timestamps |
| `check_report.md` / `check_report.json` | Automated QA verification report (duty cycle, A/V sync drift, CER, ECAPA likeness, `P(target)`, outliers) |

---

## CLI Reference

| Command | Stage | Purpose |
|---|---|---|
| `podtrans init-show` | Setup | Create `shows/<show>/show.toml`, `glossary.toml`, `voices/`, and `template/slide.css` |
| `podtrans init-episode` | Setup | Create `episodes/<episode>/episode.toml` and `data/`, `work/`, `output/` folders |
| `podtrans ingest` | Stage 0 | Probe container metadata and extract `48 kHz` stereo + `16 kHz` mono WAVs |
| `podtrans scan-video` | Stage 2a | Scan active-speaker highlight rings and exact slide-transition cut frames |
| `podtrans extract-avatars` | Stage 2a | Extract static per-speaker active avatar graphics + composite `neutral.png` |
| `podtrans mine-voices` | Stage 2b | Mine clean `48 kHz` voice reference WAVs + 192-D ECAPA speaker centroids |
| `podtrans transcribe` | Stages 1–2c | Pause-chunked Whisper ASR + external subtitle context + ring/ECAPA diarization |
| `podtrans validate` | Stage 5 | Enforce utterance ID bijection, strict glossary terms, `target_tts` hygiene, and numbers |
| `podtrans render-slides` | Stage 8a | Render 9-primitive HTML/CSS slides to `1920×1080` PNGs via headless Chrome |
| `podtrans bakeoff` | Gate 0 | Benchmark candidate MLX TTS models and generate side-by-side audition montages |
| `podtrans synthesize` | Stage 6 | Content-addressed per-utterance TTS synthesis + decoupled 5-gate MLX QA loop |
| `podtrans assemble` | Stages 7–10 | Zero-dead-air master mix, `.srt`/`.vtt`, `1080p` MP4 encode, transcripts, and QA report |
| `podtrans run` | Stages 6–10 | Execute memory-isolated per-chapter synthesis across all chapters + full assembly |

---

## Documentation

- [Architecture & Data Contracts](docs/architecture.md) — Stage-by-stage technical design, JSONL schemas, unified-memory isolation, and sample-exact A/V sync math.
- [Configuration & Slide Primitives](docs/configuration.md) — Complete reference for `show.toml`, `glossary.toml`, `episode.toml`, and all 9 composable slide JSON primitives.
- [Judgement Stages Playbook](docs/judgement_stages.md) — Operational guide for transcript reconciliation, spoken translation, glossary curation, and `target_tts` phonetic authoring.
- [Example Workspace](examples/) — Ready-to-validate multi-speaker example (`podtrans validate --workspace examples --episode ep001`).

---

## License

Released under the [MIT License](LICENSE). Note that third-party pretrained model weights downloaded at runtime from HuggingFace carry their own licenses (`VoxCPM2`, `Qwen3-TTS`, `Whisper`, and `SpeechBrain ECAPA-VoxCeleb` are Apache-2.0; `Chatterbox` is MIT). Always ensure you have appropriate consent from speakers before cloning voices.
