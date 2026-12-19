"""Command-line interface (`podtrans`) for podcast-translator."""
from __future__ import annotations

import argparse
from pathlib import Path

from podcast_translator.config import resolve_paths, scaffold_episode, scaffold_show


def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--workspace", type=Path, default=Path("."), help="Workspace root directory (default: current dir)")
    p.add_argument("--episode", required=True, help="Episode ID under episodes/ or path to episode directory")
    p.add_argument("--show", default=None, help="Optional show ID under shows/ or path to show directory")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="podtrans",
        description="Multi-speaker podcast dubbing, slide localization, zero-dead-air mixing, and side-by-side transcripts.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_init_show = sub.add_parser("init-show", help="Scaffold a new show profile, glossary, and HTML/CSS slide template")
    p_init_show.add_argument("--workspace", type=Path, default=Path("."))
    p_init_show.add_argument("--show", required=True, help="Short show slug (e.g. 'systems_weekly')")
    p_init_show.add_argument("--name", default="My Podcast", help="Human-readable show title")
    p_init_show.add_argument("--source-lang", default="de", help="ISO-639-1 source language code (default: de)")
    p_init_show.add_argument("--target-lang", default="en", help="ISO-639-1 target language code (default: en)")
    p_init_show.add_argument("--video-mode", choices=["slides_and_avatars", "slides_only", "audio_only"], default="slides_and_avatars")

    p_init_ep = sub.add_parser("init-episode", help="Scaffold a new episode directory and episode.toml")
    p_init_ep.add_argument("--workspace", type=Path, default=Path("."))
    p_init_ep.add_argument("--show", required=True, help="Show ID referenced by episode.toml")
    p_init_ep.add_argument("--episode", required=True, help="Episode ID slug (e.g. 'ep001')")
    p_init_ep.add_argument("--title-source", default="Original Episode Title")
    p_init_ep.add_argument("--title-target", default="Translated Episode Title")

    p_ing = sub.add_parser("ingest", help="Stage 0: Probe source media and extract 48 kHz stereo + 16 kHz mono WAVs")
    _add_common_args(p_ing)
    p_ing.add_argument("--force", action="store_true")

    p_scan = sub.add_parser("scan-video", help="Stage 2a: Native-FPS ROI scan of active-speaker rings and slide cuts")
    _add_common_args(p_scan)
    p_scan.add_argument("--extract-avatars", action="store_true", help="Also extract static per-speaker + neutral avatar PNGs")

    p_av = sub.add_parser("extract-avatars", help="Extract static per-speaker + neutral avatar strip PNGs from scanned video")
    _add_common_args(p_av)

    p_mine = sub.add_parser("mine-voices", help="Stage 2b: Mine clean 48 kHz speaker references and 192-D ECAPA centroids")
    _add_common_args(p_mine)

    p_tr = sub.add_parser("transcribe", help="Stages 1 & 2c: Pause-chunked Whisper ASR + ring/ECAPA speaker diarization")
    _add_common_args(p_tr)
    p_tr.add_argument("--chapter", default=None, help="Optional single chapter ID (e.g. ch01)")

    p_val = sub.add_parser("validate", help="Stage 5: Validate ID bijection, glossary terms, TTS hygiene, and numbers")
    _add_common_args(p_val)
    p_val.add_argument("--chapter", default=None, help="Validate a single chapter ID (omit to validate all spoken chapters)")

    p_sl = sub.add_parser("render-slides", help="Stage 8a: Render localized 1920x1080 slides in headless Chrome/Chromium")
    _add_common_args(p_sl)
    p_sl.add_argument("--chapter", default=None, help="Render a single chapter slide (omit to render all chapters)")

    p_bo = sub.add_parser("bakeoff", help="Gate 0: Run multi-engine TTS bake-off and build audition montages")
    _add_common_args(p_bo)
    p_bo.add_argument("--lines", type=Path, required=True, help="JSONL file of sample lines ({speaker, target_display, target_tts})")
    p_bo.add_argument("--engines", nargs="*", default=None, help="Subset of engine IDs to test")

    p_syn = sub.add_parser("synthesize", help="Stage 6: Synthesize & 5-gate QA voices (per chapter or isolated full episode)")
    _add_common_args(p_syn)
    p_syn.add_argument("--chapter", default=None, help="Single chapter ID (if omitted, runs all spoken chapters in isolated child processes)")

    p_asm = sub.add_parser("assemble", help="Stages 7-10: Mix zero-dead-air audio, subtitles, MP4, transcripts, and QA report")
    _add_common_args(p_asm)
    p_asm.add_argument("--chapter", default=None, help="Optional single chapter ID for vertical-slice pilot output")

    p_run = sub.add_parser("run", help="Run memory-isolated Stage 6 synthesis across all spoken chapters + Stages 7-10 assembly")
    _add_common_args(p_run)

    return ap


def _spoken_chapter_ids(episode_cfg: dict) -> list[str]:
    outro_cid = episode_cfg.get("music", {}).get("outro_chapter_id")
    chapters = sorted(episode_cfg.get("chapters", []), key=lambda c: c["num"])
    return [c["id"] for c in chapters if c["id"] != outro_cid and not c.get("music_only", False)]


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "init-show":
        out = scaffold_show(args.workspace, args.show, args.name, args.source_lang, args.target_lang, args.video_mode)
        print(f"Initialized show configuration at {out}")
        return 0

    if args.command == "init-episode":
        out = scaffold_episode(args.workspace, args.show, args.episode, args.title_source, args.title_target)
        print(f"Initialized episode workspace at {out}")
        return 0

    paths, show_cfg, glossary_cfg, episode_cfg = resolve_paths(args.workspace, args.episode, args.show)

    if args.command == "ingest":
        from podcast_translator.ingest import ingest_episode

        res = ingest_episode(paths, show_cfg, episode_cfg, force=args.force)
        print(f"Ingested {res['source_media']} ({res['duration_s']}s) -> {res['audio_48k_stereo']}")
        return 0

    if args.command == "scan-video":
        from podcast_translator.scan_video import extract_avatar_states, scan_episode_video

        res = scan_episode_video(paths, show_cfg, episode_cfg)
        print(f"Scanned {res['total_frames']} frames ({res['duration_s']}s): {len(res['slide_cuts'])} slides, {len(res['ring_runs'])} ring runs.")
        if args.extract_avatars:
            avs = extract_avatar_states(paths, show_cfg, episode_cfg)
            print(f"Extracted {len(avs)} static avatar strip PNGs.")
        return 0

    if args.command == "extract-avatars":
        from podcast_translator.scan_video import extract_avatar_states

        avs = extract_avatar_states(paths, show_cfg, episode_cfg)
        print(f"Extracted {len(avs)} static avatar strip PNGs -> {paths.show_dir / 'template' / 'avatars'}")
        return 0

    if args.command == "mine-voices":
        from podcast_translator.mine_voices import mine_speaker_voices

        wavs = mine_speaker_voices(paths, show_cfg, glossary_cfg, episode_cfg)
        print(f"Mined {len(wavs)} ECAPA-verified speaker reference WAVs -> {paths.voices_dir}")
        return 0

    if args.command == "transcribe":
        from podcast_translator.transcribe import transcribe_episode

        transcribe_episode(paths, show_cfg, glossary_cfg, episode_cfg, only_chapter=args.chapter)
        return 0

    if args.command == "validate":
        from podcast_translator.validate import validate_chapter_files

        cids = [args.chapter] if args.chapter else _spoken_chapter_ids(episode_cfg)
        failed = 0
        tot_u = 0
        for cid in cids:
            rep = validate_chapter_files(
                cid,
                paths.data_dir / f"{cid}_02_utterances.jsonl",
                paths.data_dir / f"{cid}_05_script.jsonl",
                show_cfg,
                glossary_cfg,
            )
            tot_u += rep.voiced_count
            for w in rep.warnings:
                print("WARN :", w)
            for e in rep.errors:
                print("ERROR:", e)
            status = "PASSED" if rep.passed else "FAILED"
            print(f"[{cid}] {status}: {rep.utterances_checked} utterances ({rep.voiced_count} voiced), {len(rep.errors)} error(s), {len(rep.warnings)} warning(s).")
            if not rep.passed:
                failed += 1
        return 1 if failed else 0

    if args.command == "render-slides":
        from podcast_translator.visuals import render_slide_for_chapter

        cids = [args.chapter] if args.chapter else [c["id"] for c in sorted(episode_cfg.get("chapters", []), key=lambda c: c["num"])]
        for cid in cids:
            out_p = render_slide_for_chapter(paths, show_cfg, cid)
            print(f"[{cid}] Rendered slide -> {out_p}")
        return 0

    if args.command == "bakeoff":
        from podcast_translator.bakeoff import run_bakeoff

        rep_p = run_bakeoff(paths, show_cfg, glossary_cfg, episode_cfg, args.lines, args.engines)
        print(f"Wrote bake-off report -> {rep_p}")
        return 0

    if args.command == "synthesize":
        from podcast_translator.synthesize import run_chapters_isolated, synthesize_chapter

        if args.chapter:
            synthesize_chapter(paths, show_cfg, glossary_cfg, episode_cfg, args.chapter)
        else:
            run_chapters_isolated(args.workspace, args.episode, args.show, _spoken_chapter_ids(episode_cfg))
        return 0

    if args.command == "assemble":
        from podcast_translator.assemble import assemble_episode

        rep = assemble_episode(paths, show_cfg, episode_cfg, only_chapter=args.chapter)
        print(f"Assembled {rep['total_duration_hms']} ({rep['dialogue_duty_cycle_pct']}% duty cycle, {rep['mean_cer_pct']}% mean CER).")
        return 0

    if args.command == "run":
        from podcast_translator.assemble import assemble_episode
        from podcast_translator.synthesize import run_chapters_isolated

        run_chapters_isolated(args.workspace, args.episode, args.show, _spoken_chapter_ids(episode_cfg))
        rep = assemble_episode(paths, show_cfg, episode_cfg)
        print(f"Full episode completed: {rep['total_duration_hms']} ({rep['dialogue_duty_cycle_pct']}% duty cycle).")
        return 0

    return 1
