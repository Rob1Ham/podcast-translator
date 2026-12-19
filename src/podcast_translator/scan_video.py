"""Stage 2a: Native-FPS ROI scan of active-speaker highlight rings, slide cuts, and static avatar extraction."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import numpy as np

from podcast_translator.config import WorkspacePaths


def scan_episode_video(paths: WorkspacePaths, show_cfg: dict, episode_cfg: dict) -> dict:
    """Scan cropped avatar ring ROIs and downsampled slide thumbnails at native FPS."""
    t0 = time.time()
    paths.work_dir.mkdir(parents=True, exist_ok=True)

    vid_cfg = show_cfg.get("video", {})
    mode = vid_cfg.get("mode", "slides_and_avatars")
    if mode == "audio_only":
        raise ValueError("scan-video is not applicable when video.mode == 'audio_only'.")

    src_rel = episode_cfg["episode"].get("source_media") or episode_cfg["episode"].get("source_video")
    video_path = Path(src_rel) if Path(src_rel).is_absolute() else (paths.episode_dir / src_rel)
    fps = int(episode_cfg["episode"].get("fps", vid_cfg.get("fps", 25)))

    ring_scores: list[list[float]] = []
    speakers = sorted(episode_cfg.get("speakers", []), key=lambda s: s["slot"])

    if mode == "slides_and_avatars" and speakers:
        ax1, ay1, ax2, ay2 = vid_cfg["avatar_cutout_xyxy"]
        aw, ah = ax2 - ax1, ay2 - ay1
        r_in, r_out = vid_cfg["avatar_ring_radii_px"]
        cb = vid_cfg.get("ring_color_bounds") or {
            "r_min": 200, "g_min": 90, "g_max": 190, "b_max": 110,
        }

        yy, xx = np.mgrid[0:ah, 0:aw]
        masks = []
        for sp in speakers:
            cx, cy = sp["center_xy"]
            d = np.hypot(xx - (cx - ax1), yy - (cy - ay1))
            masks.append((d >= r_in) & (d <= r_out))

        cmd_av = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video_path),
            "-vf", f"crop={aw}:{ah}:{ax1}:{ay1}",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
        frame_bytes = aw * ah * 3
        proc = subprocess.Popen(cmd_av, stdout=subprocess.PIPE, bufsize=frame_bytes * 16)
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(frame_bytes)
            if len(buf) < frame_bytes:
                break
            f = np.frombuffer(buf, np.uint8).reshape(ah, aw, 3)
            r, g, b = f[..., 0], f[..., 1], f[..., 2]
            hit = (
                (r >= cb.get("r_min", 0))
                & (r <= cb.get("r_max", 255))
                & (g >= cb.get("g_min", 0))
                & (g <= cb.get("g_max", 255))
                & (b >= cb.get("b_min", 0))
                & (b <= cb.get("b_max", 255))
            )
            ring_scores.append([round(float(hit[m].mean()), 4) for m in masks])
        proc.wait()

    # Pass 2: downsampled slide area scan for frame-exact slide cuts
    sx1, sy1, sx2, sy2 = vid_cfg["slide_area_xyxy"]
    sw, sh = sx2 - sx1, sy2 - sy1
    tw, th = 160, 64
    cmd_sl = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video_path),
        "-vf", f"crop={sw}:{sh}:{sx1}:{sy1},scale={tw}:{th}:flags=area",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    sl_bytes = tw * th * 3
    proc2 = subprocess.Popen(cmd_sl, stdout=subprocess.PIPE, bufsize=sl_bytes * 32)
    assert proc2.stdout is not None
    slide_diffs: list[float] = []
    prev = None
    while True:
        buf = proc2.stdout.read(sl_bytes)
        if len(buf) < sl_bytes:
            break
        arr = np.frombuffer(buf, np.uint8).reshape(th, tw, 3).astype(np.int16)
        ds = 0.0 if prev is None else float(np.abs(arr - prev).mean())
        prev = arr
        slide_diffs.append(round(ds, 3))
    proc2.wait()

    n_frames = min(len(ring_scores), len(slide_diffs)) if ring_scores else len(slide_diffs)
    music_cfg = episode_cfg.get("music", {})
    outro_cut_s = float(
        music_cfg.get("outro_vocals_start_s")
        or music_cfg.get("outro_visual_cut_s")
        or (n_frames / max(1, fps) + 999.0)
    )

    slide_cuts = [{"chapter_num": 1, "chapter_id": "ch01", "frame": 0, "time_s": 0.0, "ds": 0.0}]
    chapters = sorted(episode_cfg.get("chapters", []), key=lambda c: c["num"])
    last_cut = -fps * 2
    cut_thresh = float(vid_cfg.get("slide_diff_threshold", 5.0))
    for idx in range(1, n_frames):
        if slide_diffs[idx] > cut_thresh and (idx - last_cut) >= fps:
            ch_idx = len(slide_cuts)
            ch_meta = chapters[ch_idx] if ch_idx < len(chapters) else {"num": ch_idx + 1, "id": f"ch{ch_idx+1:02d}"}
            slide_cuts.append({
                "chapter_num": ch_meta["num"],
                "chapter_id": ch_meta["id"],
                "declared_start_s": ch_meta.get("start_s"),
                "frame": idx,
                "time_s": round(idx / fps, 3),
                "ds": slide_diffs[idx],
            })
            last_cut = idx

    ring_runs = []
    if ring_scores and n_frames > 0:
        active_slots = [int(np.argmax(s)) if max(s) > 0.10 else -1 for s in ring_scores[:n_frames]]
        cur_slot = active_slots[0]
        start_f = 0
        for idx in range(1, n_frames + 1):
            is_end = idx == n_frames
            if is_end or active_slots[idx] != cur_slot:
                t_s = round(start_f / fps, 3)
                t_e = round(idx / fps, 3)
                ring_runs.append({
                    "slot": cur_slot,
                    "speaker": speakers[cur_slot]["id"] if cur_slot >= 0 else "none",
                    "start_frame": start_f,
                    "end_frame": idx,
                    "t_start_s": t_s,
                    "t_end_s": t_e,
                    "duration_s": round(t_e - t_s, 3),
                    "in_outro": t_s >= outro_cut_s - 1.0,
                    "mean_score": (
                        round(float(np.mean([ring_scores[k][cur_slot] for k in range(start_f, idx)])), 4)
                        if cur_slot >= 0 else 0.0
                    ),
                })
                if not is_end:
                    cur_slot = active_slots[idx]
                    start_f = idx

    result = {
        "fps": fps,
        "total_frames": n_frames,
        "duration_s": round(n_frames / max(1, fps), 3),
        "elapsed_scan_s": round(time.time() - t0, 2),
        "slide_cuts": slide_cuts,
        "ring_runs": ring_runs,
    }
    out_path = paths.work_dir / "02_video_scan.json"
    out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def extract_avatar_states(paths: WorkspacePaths, show_cfg: dict, episode_cfg: dict) -> list[Path]:
    """Extract clean active-speaker avatar strips + a composite all-dimmed `neutral.png` strip."""
    scan_path = paths.work_dir / "02_video_scan.json"
    if not scan_path.exists():
        raise FileNotFoundError(f"Run scan-video first; missing {scan_path}")
    scan = json.loads(scan_path.read_text(encoding="utf-8"))

    src_rel = episode_cfg["episode"].get("source_media") or episode_cfg["episode"].get("source_video")
    video_path = Path(src_rel) if Path(src_rel).is_absolute() else (paths.episode_dir / src_rel)
    ax1, ay1, ax2, ay2 = show_cfg["video"]["avatar_cutout_xyxy"]
    aw, ah = ax2 - ax1, ay2 - ay1

    av_dir = paths.show_dir / "template" / "avatars"
    av_dir.mkdir(parents=True, exist_ok=True)

    speakers = sorted(episode_cfg.get("speakers", []), key=lambda s: s["slot"])
    patches: dict[str, np.ndarray] = {}
    written: list[Path] = []

    for sp in speakers:
        sp_id = sp["id"]
        runs = [r for r in scan["ring_runs"] if r["speaker"] == sp_id and not r["in_outro"] and r["duration_s"] >= 2.0]
        if not runs:
            raise RuntimeError(f"No clean active-ring run found for speaker '{sp_id}'")
        best = max(runs, key=lambda r: r["duration_s"])
        t_mid = round(0.5 * (best["t_start_s"] + best["t_end_s"]), 2)
        buf = subprocess.check_output([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", str(t_mid),
            "-i", str(video_path), "-frames:v", "1",
            "-vf", f"crop={aw}:{ah}:{ax1}:{ay1}",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ])
        arr = np.frombuffer(buf, np.uint8).reshape(ah, aw, 3).copy()
        patches[sp_id] = arr
        out_p = av_dir / f"{sp_id}.png"
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{aw}x{ah}",
                "-i", "-", str(out_p),
            ],
            input=arr.tobytes(),
            check=True,
        )
        written.append(out_p)

    # Synthesize neutral.png (all slots dimmed) by combining non-overlapping halves of first & last speakers
    if len(speakers) >= 2:
        first_sp = speakers[0]
        last_sp = speakers[-1]
        mid_x = int(round(0.5 * ((first_sp["center_xy"][0] - ax1) + (last_sp["center_xy"][0] - ax1))))
        neutral = patches[last_sp["id"]].copy()
        neutral[:, mid_x:, :] = patches[first_sp["id"]][:, mid_x:, :]
        out_n = av_dir / "neutral.png"
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{aw}x{ah}",
                "-i", "-", str(out_n),
            ],
            input=neutral.tobytes(),
            check=True,
        )
        written.append(out_n)

    return written
