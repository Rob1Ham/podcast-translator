"""Stage 8: 9-Primitive Headless Chrome/Chromium Slide Renderer & Batched Caption Sprite-Sheet Renderer."""
from __future__ import annotations

import html
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from podcast_translator.config import WorkspacePaths

_CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "google-chrome",
    "google-chrome-stable",
    "chromium",
    "chromium-browser",
]


def find_chrome_binary() -> str:
    env_bin = os.environ.get("CHROME_BIN")
    if env_bin and (Path(env_bin).exists() or shutil.which(env_bin)):
        return env_bin
    for cand in _CHROME_CANDIDATES:
        if Path(cand).exists():
            return cand
        resolved = shutil.which(cand)
        if resolved:
            return resolved
    raise FileNotFoundError(
        "Headless Chrome/Chromium not found. Install Google Chrome or Chromium, or set CHROME_BIN=/path/to/chrome."
    )


def decode_png_rgba(png_path: Path, expected_w: int, expected_h: int) -> np.ndarray:
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-i", str(png_path),
        "-vf", f"crop={expected_w}:{expected_h}:0:0",
        "-f", "rawvideo", "-pix_fmt", "rgba", "-",
    ]
    buf = subprocess.check_output(cmd)
    return np.frombuffer(buf, dtype=np.uint8).reshape(expected_h, expected_w, 4).copy()


def encode_png_rgba(arr: np.ndarray, out_path: Path) -> None:
    h, w, c = arr.shape
    if c != 4:
        raise ValueError(f"Expected RGBA array with 4 channels, got shape {arr.shape}")
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{w}x{h}",
        "-i", "-", str(out_path),
    ]
    subprocess.run(cmd, input=arr.tobytes(), check=True)


def run_chrome_screenshot(html_path: Path, out_png: Path, width: int, height: int) -> None:
    chrome = find_chrome_binary()
    with tempfile.TemporaryDirectory() as profile_tmp:
        cmd = [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--hide-scrollbars",
            "--force-device-scale-factor=1",
            f"--user-data-dir={profile_tmp}",
            f"--window-size={width},{height + 120}",
            f"--screenshot={out_png}",
            html_path.resolve().as_uri(),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def render_block_html(block: dict) -> str:
    """Render one of the 9 composable slide primitives into clean semantic HTML."""
    btype = block["type"]

    if btype == "hero_splash":
        chips = "".join(
            f'<div class="speaker-chip">'
            f'  <div class="sp-name">{html.escape(s["name"])}</div>'
            f'  <div class="sp-tag">{html.escape(s["tag"])}</div>'
            f'</div>'
            for s in block.get("speakers", [])
        )
        return (
            f'<div class="splash-wrap check-fit">'
            f'  <div class="splash-pill">{html.escape(block.get("pill", ""))}</div>'
            f'  <div>'
            f'    <div class="splash-title">{html.escape(block.get("hero_title", ""))}</div>'
            f'    <div class="splash-underline"></div>'
            f'  </div>'
            f'  <div class="splash-sub">{html.escape(block.get("hero_subtitle", ""))}</div>'
            f'  <div class="speaker-chips">{chips}</div>'
            f'  <div class="topics-box">'
            f'    <div class="t-lbl">{html.escape(block.get("topics_label", ""))}</div>'
            f'    <div class="t-txt">{html.escape(block.get("topics_text", ""))}</div>'
            f'  </div>'
            f'</div>'
        )

    if btype == "outro_splash":
        return (
            f'<div class="splash-wrap check-fit">'
            f'  <div class="splash-pill">{html.escape(block.get("pill", ""))}</div>'
            f'  <div>'
            f'    <div class="splash-title accent-url">{html.escape(block.get("hero_url", ""))}</div>'
            f'    <div class="splash-underline"></div>'
            f'  </div>'
            f'  <div class="splash-sub">{html.escape(block.get("subtitle", ""))}</div>'
            f'  <div class="splash-sub">{html.escape(block.get("credits", ""))}</div>'
            f'  <div class="splash-cta">{html.escape(block.get("cta", ""))}</div>'
            f'</div>'
        )

    if btype == "badge_rows":
        rows_html = []
        for r in block["rows"]:
            tone = html.escape(r.get("tone", "neutral"))
            rows_html.append(
                f'<div class="badge-row tone-{tone} check-fit">'
                f'  <div class="row-text">'
                f'    <div class="row-title">{html.escape(r["title"])}</div>'
                f'    <div class="row-sub">{html.escape(r["subtitle"])}</div>'
                f'  </div>'
                f'  <div class="badge-pill">{html.escape(r["badge"])}</div>'
                f'</div>'
            )
        return f'<div class="badge-rows">{"".join(rows_html)}</div>'

    if btype == "card_grid":
        cols = int(block.get("cols", 2))
        arrows = bool(block.get("arrows", False))
        cells = []
        for c in block["cards"]:
            tone = html.escape(c.get("tone", "neutral"))
            pill = f'<div class="card-pill">{html.escape(c["pill"])}</div>' if c.get("pill") else ""
            title = f'<div class="card-head">{html.escape(c["title"])}</div>' if c.get("title") else ""
            body = f'<div class="card-body">{html.escape(c.get("body", ""))}</div>' if c.get("body") else ""
            ft_html = ""
            if c.get("footer"):
                ft_tone = f' ft-{html.escape(c["footer_tone"])}' if c.get("footer_tone") else ""
                ft_html = f'<div class="card-footer{ft_tone}">{html.escape(c["footer"])}</div>'
            cells.append(f'<div class="card-cell tone-{tone} check-fit">{pill}{title}{body}{ft_html}</div>')

        if arrows and 1 < len(cells) <= cols:
            interleaved = '<div class="flow-arrow">→</div>'.join(cells)
            return f'<div class="card-flow">{interleaved}</div>'
        return f'<div class="card-grid" style="grid-template-columns: repeat({cols}, 1fr);">{"".join(cells)}</div>'

    if btype == "metric_bars":
        bars_html = []
        for b in block["bars"]:
            tone = html.escape(b.get("tone", "amber"))
            pct = max(4, min(100, int(b.get("fill_pct", 50))))
            sub = html.escape(b.get("sublabel", ""))
            bars_html.append(
                f'<div class="metric-item check-fit">'
                f'  <div class="metric-top">'
                f'    <span class="metric-label">{html.escape(b["label"])}</span>'
                f'    <span class="metric-val v-{tone}">{html.escape(b.get("right_value", ""))}</span>'
                f'  </div>'
                f'  <div class="metric-track">'
                f'    <div class="metric-fill f-{tone}" style="width: {pct}%;">{sub}</div>'
                f'  </div>'
                f'</div>'
            )
        return f'<div class="metric-bars">{"".join(bars_html)}</div>'

    if btype == "branch_tree":
        rt = block["root"]
        branches_html = []
        for br in block["branches"]:
            tone = html.escape(br.get("tone", "neutral"))
            pill = f'<div class="card-pill">{html.escape(br["pill"])}</div>' if br.get("pill") else ""
            title = f'<div class="card-head">{html.escape(br["title"])}</div>' if br.get("title") else ""
            li_html = "".join(f"<li>{html.escape(item)}</li>" for item in br.get("bullets", []))
            branches_html.append(f'<div class="tree-leaf tone-{tone} check-fit">{pill}{title}<ul>{li_html}</ul></div>')
        return (
            f'<div class="branch-tree check-fit">'
            f'  <div class="tree-root">'
            f'    <div class="tr-title">{html.escape(rt.get("title", ""))}</div>'
            f'    <div class="tr-sub">{html.escape(rt.get("subtitle", ""))}</div>'
            f'  </div>'
            f'  <div class="tree-connectors"></div>'
            f'  <div class="tree-branches">{"".join(branches_html)}</div>'
            f'</div>'
        )

    if btype == "numbered_list":
        boxed_cls = " boxed" if block.get("boxed") else ""
        items_html = []
        for it in block["items"]:
            items_html.append(
                f'<div class="num-item check-fit">'
                f'  <div class="num-badge">{html.escape(str(it["num"]))}</div>'
                f'  <div class="num-content">'
                f'    <div class="num-title">{html.escape(it.get("title", ""))}</div>'
                f'    <div class="num-body">{html.escape(it.get("body", ""))}</div>'
                f'  </div>'
                f'</div>'
            )
        return f'<div class="num-list{boxed_cls}">{"".join(items_html)}</div>'

    if btype == "callout_box":
        tone = html.escape(block.get("tone", "green"))
        t_html = f'<div class="callout-title">{html.escape(block["title"])}</div>' if block.get("title") else ""
        p_html = f'<p>{html.escape(block["text"])}</p>' if block.get("text") else ""
        b_html = ""
        if block.get("bullets"):
            lis = "".join(f"<li>• {html.escape(x)}</li>" for x in block["bullets"])
            b_html = f'<ul class="callout-bullets">{lis}</ul>'
        return f'<div class="callout-box tone-{tone} check-fit">{t_html}{p_html}{b_html}</div>'

    if btype == "footnote":
        tone_cls = " fn-amber" if block.get("tone") == "amber" else ""
        return f'<div class="panel-footnote{tone_cls}">{html.escape(block["text"])}</div>'

    raise ValueError(f"Unsupported slide block primitive: '{btype}'")


def build_slide_html(slide_data: dict, template_dir: Path, target_lang: str = "en") -> str:
    css_uri = (template_dir / "slide.css").resolve().as_uri()
    panel_title = slide_data["panel"].get("title", "").strip()
    title_html = f'<div class="panel-title">{html.escape(panel_title)}</div>' if panel_title else ""
    blocks_html = "\n".join(render_block_html(b) for b in slide_data["panel"]["blocks"])
    bullets_html = "\n".join(
        f'<li><span class="bullet-square"></span><span>{html.escape(b)}</span></li>'
        for b in slide_data["summary"]["bullets"]
    )
    autofit_js = """
    <script>
      window.addEventListener('DOMContentLoaded', () => {
        const targets = [...document.querySelectorAll('.check-fit'), document.querySelector('.main-panel'), document.querySelector('.right-col')];
        for (const el of targets) {
          if (!el) continue;
          let guard = 16;
          while ((el.scrollHeight > el.clientHeight + 2 || el.scrollWidth > el.clientWidth + 2) && guard-- > 0) {
            for (const child of el.querySelectorAll('p, div, span, li')) {
              const cur = parseFloat(getComputedStyle(child).fontSize);
              if (cur > 12.5) child.style.fontSize = (cur - 0.5) + 'px';
            }
          }
        }
      });
    </script>
    """
    return f"""<!DOCTYPE html>
<html lang="{html.escape(target_lang)}">
<head>
  <meta charset="utf-8">
  <link rel="stylesheet" href="{css_uri}">
  {autofit_js}
</head>
<body>
  <div class="top-bar"></div>
  <div class="running-header">
    <span class="left">{html.escape(slide_data["header_left"])}</span>
    <span class="right">{html.escape(slide_data["header_right"])}</span>
  </div>
  <div class="header-rule-thick"></div>
  <div class="header-rule-thin"></div>

  <div class="hero-heading">
    <h1>{html.escape(slide_data["title"])}</h1>
    <div class="subtitle">{html.escape(slide_data["subtitle"])}</div>
  </div>
  <div class="sub-divider"></div>

  <div class="main-panel">
    {title_html}
    <div class="panel-blocks">
      {blocks_html}
    </div>
  </div>

  <div class="col-divider"></div>

  <div class="right-col">
    <div class="section-kicker">{html.escape(slide_data["fact"]["label"])}</div>
    <div class="fact-headline">{html.escape(slide_data["fact"]["headline"])}</div>
    <div class="fact-body">{html.escape(slide_data["fact"]["body"])}</div>
    <div class="right-divider"></div>
    <div class="summary-block">
      <div class="section-kicker">{html.escape(slide_data["summary"]["label"])}</div>
      <ul class="bullet-list">
        {bullets_html}
      </ul>
    </div>
  </div>

  <div class="caption-box-empty"></div>

  <div class="footer-bar">
    <span class="footer-left">{html.escape(slide_data["footer_left"])}</span>
    <span class="footer-right">{html.escape(slide_data["footer_right"])}</span>
  </div>
</body>
</html>
"""


def render_caption_patches(
    captions: list[dict],
    template_dir: Path,
    box_w: int,
    box_h: int,
    bg_hex: str = "#f5efe3",
) -> np.ndarray:
    """Batch-render burned-in live caption boxes via headless Chrome vertical sprite sheets."""
    font_path = template_dir / "fonts" / "NotoSerif.ttf"
    font_rule = ""
    if font_path.exists():
        font_uri = font_path.resolve().as_uri()
        font_rule = f"@font-face {{ font-family: 'CaptionSerif'; src: url('{font_uri}') format('truetype'); font-weight: 100 900; }}"

    batch_size = 45
    all_patches = []
    for b0 in range(0, len(captions), batch_size):
        batch = captions[b0 : b0 + batch_size]
        sheet_h = box_h * len(batch)
        boxes_html = "\n".join(
            f'<div class="cap-box"><div class="cap-text">{html.escape(c["text"])}</div></div>'
            for c in batch
        )
        sheet_doc = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<style>
  {font_rule}
  * {{ box-sizing: border-box; margin: 0; padding: 0; -webkit-font-smoothing: antialiased; }}
  html, body {{ width: {box_w}px; height: {sheet_h}px; overflow: hidden; background: {bg_hex}; }}
  .cap-box {{
    width: {box_w}px;
    height: {box_h}px;
    background: #fffbf3;
    border: 1.5px solid #c9c3b5;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 12px 38px;
    text-align: center;
  }}
  .cap-text {{
    font-family: 'CaptionSerif', 'Noto Serif', Georgia, serif;
    font-weight: 700;
    font-size: 28px;
    line-height: 1.34;
    color: #1c1915;
    text-wrap: balance;
    max-width: {max(200, box_w - 85)}px;
  }}
</style>
</head>
<body>
{boxes_html}
</body>
</html>
"""
        with tempfile.TemporaryDirectory() as td:
            html_p = Path(td) / "captions_sheet.html"
            png_p = Path(td) / "captions_sheet.png"
            html_p.write_text(sheet_doc, encoding="utf-8")
            run_chrome_screenshot(html_p, png_p, width=box_w, height=sheet_h)
            rgba = decode_png_rgba(png_p, expected_w=box_w, expected_h=sheet_h)
            rgb = rgba[:, :, :3]
            for i in range(len(batch)):
                all_patches.append(rgb[i * box_h : (i + 1) * box_h, :, :].copy())

    return np.stack(all_patches, axis=0)


def resolve_slide_json_path(data_dir: Path, chapter_id: str) -> Path:
    p = data_dir / f"{chapter_id}_05_slides.json"
    if p.exists():
        return p
    raise FileNotFoundError(f"Missing slide JSON for chapter '{chapter_id}' in {data_dir}")


def render_slide_for_chapter(paths: WorkspacePaths, show_cfg: dict, chapter_id: str) -> Path:
    vid_cfg = show_cfg["video"]
    w = int(vid_cfg["width"])
    h = int(vid_cfg["height"])
    target_lang = show_cfg["show"]["target_language"]

    slide_json = resolve_slide_json_path(paths.data_dir, chapter_id)
    slide_data = json.loads(slide_json.read_text(encoding="utf-8"))

    slides_cache = paths.work_dir / "cache" / "slides"
    slides_cache.mkdir(parents=True, exist_ok=True)

    slide_html = build_slide_html(slide_data, paths.template_dir, target_lang=target_lang)
    html_debug = slides_cache / f"{chapter_id}.html"
    raw_png = slides_cache / f"{chapter_id}_raw.png"
    opaque_png = slides_cache / f"{chapter_id}_opaque.png"

    html_debug.write_text(slide_html, encoding="utf-8")
    run_chrome_screenshot(html_debug, raw_png, width=w, height=h)
    slide_rgba = decode_png_rgba(raw_png, expected_w=w, expected_h=h)
    raw_png.unlink(missing_ok=True)
    encode_png_rgba(slide_rgba, opaque_png)

    if vid_cfg.get("mode", "slides_and_avatars") == "slides_and_avatars" and "avatar_cutout_xyxy" in vid_cfg:
        ax1, ay1, ax2, ay2 = vid_cfg["avatar_cutout_xyxy"]
        cutout_rgba = slide_rgba.copy()
        cutout_rgba[ay1:ay2, ax1:ax2, 3] = 0
        encode_png_rgba(cutout_rgba, slides_cache / f"{chapter_id}_cutout.png")

    return opaque_png
