"""Configuration loading, ISO language mappings, and workspace scaffolding."""
from __future__ import annotations

import shutil
import tomllib
from dataclasses import dataclass
from pathlib import Path

ISO_639_1_TO_2B: dict[str, str] = {
    "ar": "ara",
    "cs": "ces",
    "da": "dan",
    "de": "deu",
    "el": "ell",
    "en": "eng",
    "es": "spa",
    "fi": "fin",
    "fr": "fra",
    "he": "heb",
    "hi": "hin",
    "hu": "hun",
    "id": "ind",
    "it": "ita",
    "ja": "jpn",
    "ko": "kor",
    "nl": "nld",
    "no": "nor",
    "pl": "pol",
    "pt": "por",
    "ro": "ron",
    "ru": "rus",
    "sv": "swe",
    "tr": "tur",
    "uk": "ukr",
    "vi": "vie",
    "zh": "zho",
}

# Languages where standard prose uses '.' for thousands and ',' for decimals (e.g. 12.500,75)
PERIOD_THOUSANDS_LANGS = {
    "da", "de", "el", "es", "fr", "hu", "id", "it", "nl", "no", "pl", "pt", "ro", "ru", "sv", "tr", "uk", "vi",
}

# Languages written without spaces between words. This is the set Whisper splits on Unicode characters
# instead of spaces when it builds word timestamps, so its "words" are sub-word pieces with no separator.
UNSPACED_LANGS = frozenset({"zh", "ja", "yue", "th", "lo", "my"})


def is_unspaced_lang(lang_code: str) -> bool:
    """True for scripts written without spaces between words (Chinese, Japanese, Cantonese, Thai, Lao, Burmese)."""
    return lang_code.lower().split("-")[0] in UNSPACED_LANGS


@dataclass(frozen=True)
class WorkspacePaths:
    root: Path
    show_dir: Path
    episode_dir: Path
    template_dir: Path
    voices_dir: Path
    data_dir: Path
    work_dir: Path
    output_dir: Path


def bundled_template_dir() -> Path:
    return Path(__file__).resolve().parent / "templates" / "editorial"


def load_toml(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    return tomllib.loads(path.read_text(encoding="utf-8"))


def load_show_config(show_dir: Path) -> dict:
    for candidate in ("show.toml", "profile.toml"):
        p = show_dir / candidate
        if p.exists():
            return load_toml(p)
    raise FileNotFoundError(f"Expected show.toml (or profile.toml) inside {show_dir}")


def load_glossary(show_dir: Path) -> dict:
    p = show_dir / "glossary.toml"
    if not p.exists():
        return {"terms": []}
    return load_toml(p)


def load_episode_config(episode_dir: Path) -> dict:
    return load_toml(episode_dir / "episode.toml")


def resolve_paths(
    workspace: Path,
    episode_id_or_dir: str,
    show_id_or_dir: str | None = None,
) -> tuple[WorkspacePaths, dict, dict, dict]:
    """Resolve show/episode directories and load (paths, show_cfg, glossary_cfg, episode_cfg)."""
    root = workspace.resolve()
    ep_candidate = Path(episode_id_or_dir)
    if ep_candidate.exists() and (ep_candidate / "episode.toml").exists():
        episode_dir = ep_candidate.resolve()
    else:
        episode_dir = (root / "episodes" / episode_id_or_dir).resolve()

    episode_cfg = load_episode_config(episode_dir)

    if show_id_or_dir:
        sh_candidate = Path(show_id_or_dir)
        if sh_candidate.exists():
            show_dir = sh_candidate.resolve()
        else:
            show_dir = (root / "shows" / show_id_or_dir).resolve()
    else:
        show_ref = episode_cfg["episode"]["show"]
        show_dir = (root / "shows" / show_ref).resolve()
        if not show_dir.exists() and (episode_dir.parent.parent / "shows" / show_ref).exists():
            show_dir = (episode_dir.parent.parent / "shows" / show_ref).resolve()

    show_cfg = load_show_config(show_dir)
    glossary_cfg = load_glossary(show_dir)

    custom_tpl = show_dir / "template"
    template_dir = custom_tpl if (custom_tpl / "slide.css").exists() else bundled_template_dir()

    paths = WorkspacePaths(
        root=root,
        show_dir=show_dir,
        episode_dir=episode_dir,
        template_dir=template_dir,
        voices_dir=show_dir / "voices",
        data_dir=episode_dir / "data",
        work_dir=episode_dir / "work",
        output_dir=episode_dir / "output",
    )
    return paths, show_cfg, glossary_cfg, episode_cfg


def iso639_2_tag(lang_code: str, explicit_tag: str | None = None) -> str:
    if explicit_tag:
        return explicit_tag
    base = lang_code.lower().split("-")[0]
    return ISO_639_1_TO_2B.get(base, "und")


def default_number_separators(lang_code: str) -> tuple[str, str]:
    """Return (thousands_sep, decimal_sep) defaults for a given ISO-639-1 language code."""
    base = lang_code.lower().split("-")[0]
    if base in PERIOD_THOUSANDS_LANGS:
        return ".", ","
    return ",", "."


def scaffold_show(
    workspace: Path,
    show_id: str,
    name: str,
    source_lang: str = "de",
    target_lang: str = "en",
    video_mode: str = "slides_and_avatars",
) -> Path:
    """Create a starter show directory with show.toml, glossary.toml, voices/, and template/."""
    show_dir = workspace.resolve() / "shows" / show_id
    (show_dir / "voices").mkdir(parents=True, exist_ok=True)
    (show_dir / "template" / "avatars").mkdir(parents=True, exist_ok=True)
    (show_dir / "template" / "fonts").mkdir(parents=True, exist_ok=True)

    dst_css = show_dir / "template" / "slide.css"
    if not dst_css.exists():
        shutil.copy2(bundled_template_dir() / "slide.css", dst_css)

    tag = iso639_2_tag(target_lang)
    show_toml = show_dir / "show.toml"
    if not show_toml.exists():
        show_toml.write_text(
            f'''[show]
id = "{show_id}"
name = "{name}"
source_language = "{source_lang}"
target_language = "{target_lang}"
audio_language_tag = "{tag}"
disclosure_label = "AI-dubbed translation"

[video]
# Options: "slides_and_avatars", "slides_only", "audio_only"
mode = "{video_mode}"
width = 1920
height = 1080
fps = 25
bg_hex = "#f5efe3"
avatar_cutout_xyxy = [36, 860, 676, 1018]
caption_box_xyxy = [688, 880, 1862, 1017]
slide_area_xyxy = [40, 120, 1880, 850]
avatar_ring_radii_px = [45.5, 50.5]
ring_color_bounds = {{ r_min = 200, g_min = 90, g_max = 190, b_max = 110 }}

[asr]
whisper_model = "mlx-community/whisper-large-v3-turbo-asr-fp16"

[tts]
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
''',
            encoding="utf-8",
        )

    glossary_toml = show_dir / "glossary.toml"
    if not glossary_toml.exists():
        glossary_toml.write_text(
            '''# Shared show glossary: enforces canonical display terminology and spoken TTS expansions.
ignore_number_patterns = []
forbidden_tts_patterns = ['\\^', '\\b\\d+\\b']

# Example term entry:
# [[terms]]
# id = "api_v2"
# source_triggers = ['\\bapi\\s*v2\\b']
# target_display = "API v2"
# target_allowed = ["API v2"]
# target_tts = "A P I version two"
# scope = "always"       # "always" | "contextual"
# enforce = "strict"     # "strict" | "advisory"
# rationale = "Spell out acronym and expand digits for natural TTS prosody."
# source = "Show style guide"
''',
            encoding="utf-8",
        )
    return show_dir


def scaffold_episode(
    workspace: Path,
    show_id: str,
    episode_id: str,
    title_source: str = "Original Episode Title",
    title_target: str = "Translated Episode Title",
) -> Path:
    """Create a starter episode directory with episode.toml, data/, work/, and output/."""
    ep_dir = workspace.resolve() / "episodes" / episode_id
    for sub in ("data", "work", "output"):
        (ep_dir / sub).mkdir(parents=True, exist_ok=True)

    ep_toml = ep_dir / "episode.toml"
    if not ep_toml.exists():
        ep_toml.write_text(
            f'''[episode]
id = "{episode_id}"
show = "{show_id}"
title_source = "{title_source}"
title_target = "{title_target}"
source_media = "work/source.webm"
duration_s = 0.0
fps = 25

# Optional un-dubbed music outro crossfade:
# [music]
# outro_chapter_id = "ch02"
# outro_instrumental_start_s = 1800.0
# outro_vocals_start_s = 1807.0
# underlap_s = 2.0
# fade_in_s = 2.4
# credit_caption = "Outro Theme"

[[speakers]]
slot = 0
id = "host"
name = "Alex"
tts_name = "Alex"
role = "Host"
center_xy = [112, 936]

[[speakers]]
slot = 1
id = "guest"
name = "Sam"
tts_name = "Sam"
role = "Guest"
center_xy = [234, 936]

[[chapters]]
num = 1
id = "ch01"
start_s = 0.0
title_source = "Introduction"
title_target = "Introduction"
''',
            encoding="utf-8",
        )
    return ep_dir
