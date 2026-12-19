"""Tests for all 9 composable HTML/CSS slide primitives and template compilation."""
from __future__ import annotations

import json
from pathlib import Path

from podcast_translator.config import bundled_template_dir
from podcast_translator.visuals import build_slide_html, render_block_html


def test_all_nine_slide_primitives_render_clean_escaped_html() -> None:
    primitives = [
        {
            "type": "hero_splash",
            "pill": "EPISODE #01",
            "hero_title": "Systems & <Scale>",
            "hero_subtitle": "Architecture Deep Dive",
            "speakers": [{"name": "Elena", "tag": "Host"}],
            "topics_label": "TOPICS",
            "topics_text": "Raft · Quorum Leases · Tail Latency",
        },
        {
            "type": "outro_splash",
            "pill": "THANKS",
            "hero_url": "example.org",
            "subtitle": "Episode #01",
            "credits": "Elena, Marco, Priya",
            "cta": "Show notes in description",
        },
        {
            "type": "badge_rows",
            "rows": [{"title": "Tier 1", "subtitle": "Edge cache", "badge": "< 5 ms", "tone": "green"}],
        },
        {
            "type": "card_grid",
            "cols": 2,
            "arrows": True,
            "cards": [
                {"pill": "STEP 1", "title": "Ingest", "body": "Validate schema", "footer": "p99 4ms", "tone": "blue"},
                {"pill": "STEP 2", "title": "Commit", "body": "Quorum write", "footer": "p99 11ms", "tone": "green"},
            ],
        },
        {
            "type": "metric_bars",
            "bars": [{"label": "API v2", "right_value": "42.5%", "fill_pct": 43, "sublabel": "Faster", "tone": "green"}],
        },
        {
            "type": "branch_tree",
            "root": {"title": "Coordinator", "subtitle": "2 paths"},
            "branches": [
                {"tone": "blue", "pill": "PATH A", "title": "Fast Lease", "bullets": ["Single RTT"]},
                {"tone": "amber", "pill": "PATH B", "title": "Failover", "bullets": ["Full election"]},
            ],
        },
        {
            "type": "numbered_list",
            "boxed": True,
            "items": [{"num": 1, "title": "Drain traffic", "body": "Shift regional weights"}],
        },
        {
            "type": "callout_box",
            "tone": "amber",
            "title": "Operational Note",
            "text": "Always bound retry budgets.",
            "bullets": ["Max 2 retries", "Exponential jitter"],
        },
        {
            "type": "footnote",
            "tone": "amber",
            "text": "Measured across 3 availability zones.",
        },
    ]

    for block in primitives:
        rendered = render_block_html(block)
        assert "<Scale>" not in rendered  # HTML-escaped
        assert "class=" in rendered


def test_example_slide_builds_complete_html_document() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    slide_json = repo_root / "examples" / "episodes" / "ep001" / "data" / "ch01_05_slides.json"
    slide_data = json.loads(slide_json.read_text(encoding="utf-8"))
    doc = build_slide_html(slide_data, bundled_template_dir(), target_lang="en")
    assert "<!DOCTYPE html>" in doc
    assert "Tail Latency &amp; Raft Consensus" in doc
    assert "slide.css" in doc
