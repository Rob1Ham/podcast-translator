"""Stage 0: Media ingestion, metadata probing, and 48 kHz / 16 kHz master WAV extraction."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from podcast_translator.config import WorkspacePaths


def probe_media(media_path: Path) -> dict:
    """Run ffprobe to extract duration, stream codecs, fps, and container chapters."""
    if not media_path.exists():
        raise FileNotFoundError(f"Source media file not found: {media_path}")
    raw = subprocess.check_output(
        [
            "ffprobe", "-hide_banner", "-v", "error",
            "-show_format", "-show_streams", "-show_chapters",
            "-of", "json", str(media_path),
        ]
    )
    return json.loads(raw)


def ingest_episode(paths: WorkspacePaths, show_cfg: dict, episode_cfg: dict, force: bool = False) -> dict:
    """Extract 48 kHz stereo master WAV (for voice cloning & music) and 16 kHz mono WAV (for ASR)."""
    paths.work_dir.mkdir(parents=True, exist_ok=True)
    src_rel = episode_cfg["episode"].get("source_media") or episode_cfg["episode"].get("source_video")
    if not src_rel:
        raise ValueError("episode.toml must set episode.source_media (path relative to episode dir or absolute).")

    src_path = Path(src_rel) if Path(src_rel).is_absolute() else (paths.episode_dir / src_rel)
    probe = probe_media(src_path)

    wav_48k = paths.work_dir / "audio_48k_stereo.wav"
    wav_16k = paths.work_dir / "audio_16k_mono.wav"
    master_sr = int(show_cfg.get("audio", {}).get("sample_rate_hz", 48000))

    if force or not wav_48k.exists():
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(src_path),
                "-vn", "-ac", "2", "-ar", str(master_sr), "-c:a", "pcm_s16le",
                str(wav_48k),
            ],
            check=True,
        )

    if force or not wav_16k.exists():
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(wav_48k),
                "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                str(wav_16k),
            ],
            check=True,
        )

    duration_s = float(probe.get("format", {}).get("duration", 0.0))
    has_video = any(s.get("codec_type") == "video" for s in probe.get("streams", []))
    summary = {
        "source_media": str(src_path),
        "duration_s": round(duration_s, 3),
        "has_video": has_video,
        "chapters_in_container": len(probe.get("chapters", [])),
        "audio_48k_stereo": str(wav_48k),
        "audio_16k_mono": str(wav_16k),
    }
    (paths.work_dir / "00_ingest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
