# Configuration & Slide Primitives Reference

All show and episode settings use UTF-8 `.toml` files (avoiding YAML sexagesimal `1:30:00` timestamp coercion bugs), while slides use structured `.json` and transcripts use line-delimited `.jsonl`.

---

## 1. Show Configuration (`shows/<show>/show.toml`)

```toml
[show]
id = "systems_roundtable"
name = "Systems Roundtable"
source_language = "es"              # ISO-639-1 source code (e.g. "de", "es", "fr", "pt", "ja")
target_language = "en"              # ISO-639-1 target code (e.g. "en", "es", "de", "fr")
audio_language_tag = "eng"          # Optional ISO-639-2 container stream tag (auto-derived if omitted)
disclosure_label = "AI-dubbed English translation"

[video]
# "slides_and_avatars": localized slides + active-speaker avatar cutout + burned-in captions
# "slides_only":        localized slides + burned-in captions (no avatar cutout)
# "audio_only":         pure audio podcast (.m4a + .srt/.vtt + transcripts, skips Chrome/MP4)
mode = "slides_and_avatars"
width = 1920
height = 1080
fps = 25
bg_hex = "#f5efe3"

# Pixel bounding boxes [x1, y1, x2, y2] in full-canvas coordinates
avatar_cutout_xyxy = [36, 860, 676, 1018]
caption_box_xyxy = [688, 880, 1862, 1017]
slide_area_xyxy = [40, 120, 1880, 850]

# Active-speaker ring detection geometry (inner/outer radius around each speaker's center_xy)
avatar_ring_radii_px = [45.5, 50.5]
ring_color_bounds = { r_min = 200, r_max = 255, g_min = 90, g_max = 190, b_min = 0, b_max = 110 }
slide_diff_threshold = 5.0

[asr]
whisper_model = "mlx-community/whisper-large-v3-turbo-asr-fp16"

[tts]
# Supported engines: "voxcpm2", "qwen3_tts_icl", "qwen3_tts_xvec", "chatterbox"
engine = "voxcpm2"
model_repo = "mlx-community/VoxCPM2-8bit"
sample_rate_hz = 48000
max_qa_retries = 4

[audio]
sample_rate_hz = 48000
channels = 2
speaker_target_lufs = -18.0
master_target_lufs = -16.5
true_peak_dbtp = -1.0
room_tone_dbfs = -62.0
clip_fade_ms = 12
lead_in_s = 0.24
pause_clause_s = 0.16
pause_sentence_s = 0.32
pause_turn_handoff_s = 0.42
pause_chapter_s = 0.60
tail_out_s = 0.40
```

**Source languages written without spaces** (`zh`, `ja`, `yue`, also `th`, `lo`, `my`): Whisper returns sub-word pieces for these, so utterance text keeps Whisper's own spacing instead of joining pieces with spaces; full-width `。？！` and `，、；：` count as sentence and clause ends, a space counts as a clause break in Thai and Lao (which write no sentence punctuation), and a mark inside a number Whisper split into pieces (`20,` + `000`) is not a break; and the Stage 5 numeric check reads digits next to CJK characters, full-width digits, and the `千 / 万 萬 만 / 亿 億 억 / 兆 조` multipliers (`2万` = `20000`). Korean is written with spaces and needs none of this.

---

## 2. Shared Show Glossary (`shows/<show>/glossary.toml`)

Controls deterministic Stage 5 validation (`podtrans validate`), optional Stage 1 ASR regex cleanups, and Stage 6 round-trip ASR phonetic equivalences.

```toml
# Identifiers containing digits that should be excluded from prose numeric-parity checks
ignore_number_patterns = ['\bAPI\s*v\d+\b', '\bHTTP/[23]\b']

# Regex patterns forbidden inside target_tts (forces explicit spoken expansion)
forbidden_tts_patterns = ['\^', '\b\d+\b']

# Optional deterministic regex fixes applied to raw Stage 1 Whisper output
[[asr_fixes]]
pattern = '\bkraft\s+consensus\b'
replacement = "Raft consensus"
ignore_case = true

[[terms]]
id = "api_v2"
source_triggers = ['\bapi\s*v2\b', '\bversión\s+dos\s+de\s+la\s+api\b']
target_display = "API v2"
target_allowed = ["API v2"]
target_tts = "A P I version two"
scope = "always"       # "always" | "contextual"
enforce = "strict"     # "strict" (hard error if missing) | "advisory"
rationale = "Canonical display casing with letter-by-letter + spoken number TTS form."
source = "Engineering style guide"
```

---

## 3. Episode Configuration (`episodes/<episode>/episode.toml`)

```toml
[episode]
id = "ep001"
show = "systems_roundtable"
title_source = "Sistemas Distribuidos en Producción"
title_target = "Distributed Systems in Production"
source_media = "work/source.webm"
duration_s = 2400.0
fps = 25

# Optional un-dubbed stereo outro music crossfade
[music]
outro_chapter_id = "ch04"
outro_instrumental_start_s = 2310.0   # Clean instrumental slice point in audio_48k_stereo.wav
outro_vocals_start_s = 2316.5         # Timestamp where video switches to outro slide + neutral avatars
underlap_s = 2.0                      # Seconds of music fade-in underneath the final spoken line
fade_in_s = 2.4
credit_caption = "Outro Theme – Studio Instrumental"

[[speakers]]
slot = 0
id = "elena"
name = "Elena"
tts_name = "Elena"
role = "Host"
center_xy = [112, 936]                # Used in slides_and_avatars mode
# reference_span_s = [45.0, 53.5]     # Optional explicit clean solo span (required for audio_only mode)

[[speakers]]
slot = 1
id = "marco"
name = "Marco"
tts_name = "Marco"
role = "Distributed Systems Lead"
center_xy = [234, 936]

[[chapters]]
num = 1
id = "ch01"
start_s = 0.0
title_source = "Introducción y objetivos"
title_target = "Introduction & Goals"
```

---

## 4. Slide JSON Schema & 9 Composable Block Primitives (`data/<ch>_05_slides.json`)

Each slide JSON defines the editorial header, hero heading, right-hand fact/summary column, footer, and 1–3 stacked composable blocks inside `panel.blocks`:

```json
{
  "chapter_id": "ch01",
  "header_left": "SYSTEMS ROUNDTABLE · EPISODE 01",
  "header_right": "CHAPTER 01 / 04 · 0:00",
  "title": "Introduction & Service-Level Objectives",
  "subtitle": "With Elena, Marco, and Priya · AI-dubbed English translation",
  "panel": {
    "title": "Latency Budget Across Tiers",
    "blocks": []
  },
  "fact": {
    "label": "KEY METRIC",
    "headline": "Tail Latency Dominates",
    "body": "At 12,500 requests per second, p99 amplification across three fan-out services dictates user experience."
  },
  "summary": {
    "label": "IN SHORT",
    "bullets": [
      "Target p99 under 45 ms end-to-end",
      "Bounded retries with jittered backoff",
      "Zero-downtime rolling schema migrations"
    ]
  },
  "footer_left": "Systems Roundtable · Episode #01",
  "footer_right": "example.org"
}
```

### Supported `panel.blocks` Primitives

All toned blocks accept `"tone": "neutral" | "amber" | "green" | "blue" | "red"`. An embedded DOM autofit pass automatically steps font sizes down by `0.5 px` increments if any card or column overflows its container.

1. **`hero_splash`** — Episode title splash with pill, hero title, subtitle, speaker chips (`[{"name": "...", "tag": "..."}]`), and bottom topics bar (`topics_label`, `topics_text`).
2. **`outro_splash`** — Closing splash card with `pill`, highlighted `hero_url`, `subtitle`, `credits`, and `cta` button.
3. **`badge_rows`** — Vertical stack of horizontal rows (`rows: [{"title", "subtitle", "badge", "tone"}]`).
4. **`card_grid`** — Multi-column grid or arrow-connected horizontal process flow (`cols: 2 | 3`, `arrows: true | false`, `cards: [{"pill", "title", "body", "footer", "footer_tone", "tone"}]`).
5. **`metric_bars`** — Horizontal comparison bars (`bars: [{"label", "right_value", "fill_pct", "sublabel", "tone"}]`).
6. **`branch_tree`** — Top root node (`root: {"title", "subtitle"}`) splitting via CSS connectors into two leaf cards (`branches: [{"pill", "title", "bullets": [...], "tone"}]`).
7. **`numbered_list`** — Numbered steps (`boxed: true | false`, `items: [{"num", "title", "body"}]`).
8. **`callout_box`** — Highlighted takeaway banner (`title`, `text`, optional `bullets: [...]`, `tone`).
9. **`footnote`** — Centered caption line at the bottom of the main panel (`text`, optional `"tone": "amber"`).
