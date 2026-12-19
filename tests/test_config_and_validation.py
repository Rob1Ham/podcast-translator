"""Tests for configuration scaffolding, locale number extraction, and Stage 5 script validation."""
from __future__ import annotations

import json
from pathlib import Path

from podcast_translator.cli import main as cli_main
from podcast_translator.config import default_number_separators, iso639_2_tag, resolve_paths
from podcast_translator.validate import extract_locale_numbers, validate_chapter_files


def test_iso_and_number_separators() -> None:
    assert iso639_2_tag("en") == "eng"
    assert iso639_2_tag("de") == "deu"
    assert iso639_2_tag("es-MX") == "spa"
    assert iso639_2_tag("xx", explicit_tag="eng") == "eng"
    assert default_number_separators("de") == (".", ",")
    assert default_number_separators("es") == (".", ",")
    assert default_number_separators("en") == (",", ".")


def test_locale_number_extraction_parity() -> None:
    ignore = [r"\bAPI\s*v\d+\b"]
    es_nums = extract_locale_numbers(
        "Con API v2 logramos 12.500 peticiones y 42,5% menos latencia en tres zonas.",
        "es",
        ignore_patterns=ignore,
    )
    en_nums = extract_locale_numbers(
        "With API v2 we achieved 12,500 requests and 42.5% lower latency across three zones.",
        "en",
        ignore_patterns=ignore,
    )
    assert es_nums == {"12500", "42.5", "3"}
    assert es_nums == en_nums


def test_examples_workspace_passes_cli_validation() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    examples_dir = repo_root / "examples"
    rc = cli_main(["validate", "--workspace", str(examples_dir), "--episode", "ep001"])
    assert rc == 0


def test_scaffold_and_validation_catches_errors(tmp_path: Path) -> None:
    assert cli_main(["init-show", "--workspace", str(tmp_path), "--show", "demo_show", "--source-lang", "de", "--target-lang", "en"]) == 0
    assert cli_main(["init-episode", "--workspace", str(tmp_path), "--show", "demo_show", "--episode", "ep01"]) == 0

    (tmp_path / "shows" / "demo_show" / "glossary.toml").write_text(
        '''
forbidden_tts_patterns = ['\\^', '\\b\\d+\\b']
[[terms]]
id = "quorum_lease"
source_triggers = ['\\bquorum[-\\s]*lease\\b']
target_display = "quorum lease"
target_allowed = ["quorum lease"]
target_tts = "quorum lease"
scope = "always"
enforce = "strict"
''',
        encoding="utf-8",
    )

    paths, show_cfg, glossary_cfg, _ = resolve_paths(tmp_path, "ep01")
    utts_p = paths.data_dir / "ch01_02_utterances.jsonl"
    scr_p = paths.data_dir / "ch01_05_script.jsonl"

    utts_p.write_text(
        json.dumps({"utt_id": "u_0001000", "t_start_ms": 1000, "t_end_ms": 4500, "source_text": "Ein Quorum-Lease spart 25 ms."}) + "\n",
        encoding="utf-8",
    )
    # Missing glossary term 'quorum lease' AND raw digit '25' in target_tts
    scr_p.write_text(
        json.dumps({
            "utt_id": "u_0001000",
            "t_start_ms": 1000,
            "t_end_ms": 4500,
            "target_display": "A leader lease saves 25 ms.",
            "target_tts": "A leader lease saves 25 milliseconds.",
        }) + "\n",
        encoding="utf-8",
    )

    rep = validate_chapter_files("ch01", utts_p, scr_p, show_cfg, glossary_cfg)
    assert not rep.passed
    assert len(rep.errors) == 2

    # Fix both issues -> passes cleanly with 0 errors and 0 warnings
    scr_p.write_text(
        json.dumps({
            "utt_id": "u_0001000",
            "t_start_ms": 1000,
            "t_end_ms": 4500,
            "target_display": "A quorum lease saves 25 ms.",
            "target_tts": "A quorum lease saves twenty-five milliseconds.",
        }) + "\n",
        encoding="utf-8",
    )
    rep_ok = validate_chapter_files("ch01", utts_p, scr_p, show_cfg, glossary_cfg)
    assert rep_ok.passed
    assert rep_ok.warnings == []
