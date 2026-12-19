# Judgement Stages Playbook (Stages 3a, 3b, 4, 5)

While `podtrans` automates media ingestion, pause-chunked ASR, ECAPA speaker verification, voice cloning, 5-gate audio QA, mixing, slide rendering, and video encoding, **linguistic fidelity requires structured judgement** across four stages between `podtrans transcribe` and `podtrans synthesize`.

Pairing these steps with `podtrans validate` guarantees that human or LLM-assisted translation shards satisfy deterministic structural, terminology, phonetic, and numeric invariants before GPU voice synthesis begins.

---

## Stage 3a — Slide Extraction & Localization (`data/<ch>_05_slides.json`)

*(Skip for `audio_only` shows.)*

1. Inspect one source frame per chapter slide.
2. Map the main infographic area into 1–3 composable primitives from [docs/configuration.md](configuration.md) (`hero_splash`, `outro_splash`, `card_grid`, `badge_rows`, `metric_bars`, `branch_tree`, `numbered_list`, `callout_box`, `footnote`).
3. Apply canonical `target_display` terms from `shows/<show>/glossary.toml`.
4. Localize numeric punctuation to target-language conventions (e.g. `12.500` → `12,500`; `91,5%` → `91.5%`) and append your `disclosure_label` in `subtitle` if desired.
5. Render all slides via `podtrans render-slides --episode <ep>` and inspect the cached PNGs in `work/cache/slides/` to confirm clean visual hierarchy and zero overflow.

---

## Stage 3b — Chapter-Sharded Reconciliation & Spoken Translation

Always process **one chapter shard at a time** (~20–80 utterances per file) rather than feeding an entire 90-minute transcript into an LLM context window at once. This prevents late-episode summarization drift and makes validation instant.

### 1. Reconcile Source Transcripts (`data/<ch>_02_utterances.jsonl`)
Copy `work/02_utterances_raw_<ch>.jsonl` to `data/<ch>_02_utterances.jsonl` and review:
- **Multi-track ASR cross-check:** Compare `source_text` (local pause-chunked Whisper) against `creator_sub_ref` and `auto_sub_ref` (if external subtitles exist) to fix domain proper nouns, acronyms, and dropped negations.
- **Turn-boundary alignment:** If a visual highlight ring switched `0.5 s` late at a turn handoff, move the trailing/leading words so each utterance belongs to a single speaker and forms a natural `2.5–12 s` breath group.
- **Preserve authentic moments:** Keep genuine speaker self-corrections, jokes, and epistemic hedges (`"probably"`, `"as far as we know"`) intact rather than sanitizing them away.

### 2. Spoken Translation Rubric (`target_display`)
Aim for **semantically faithful, natural spoken target-language prose**—not word-for-word calques:
- Preserve 100% of technical claims, numbers, causal links, caveats, and speaker register.
- Restructure source-language clause order (such as German verb-final clauses or Spanish nested relative clauses) into natural spoken sentence rhythm.
- Collapse bilingual code-switched redundancies where a speaker says an English loanword and immediately paraphrases it in the source language.
- Omit untranslatable source filler particles while keeping conversational transitions crisp.

---

## Stage 4 — Glossary Curation (`shows/<show>/glossary.toml`)

Whenever a chapter introduces a new technical term, product name, person, or ambiguous acronym:
1. Add a `[[terms]]` entry in `shows/<show>/glossary.toml` with regex `source_triggers`, canonical `target_display`, `target_allowed` variants, and phonetic `target_tts`.
2. Set `scope = "always"` and `enforce = "strict"` for unambiguous domain terms so `podtrans validate` fails immediately if any chapter translates the term inconsistently.
3. Set `scope = "contextual"` and `enforce = "advisory"` when a source word has two distinct meanings depending on context, documenting the disambiguation rule in `rationale`.

---

## Stage 5 — Dual-Text Phonetic Authoring (`target_tts`) & Validation

Write `data/<ch>_05_script.jsonl` with identical `utt_id` order to `data/<ch>_02_utterances.jsonl`, populating both `target_display` and `target_tts`:

### Rules for `target_tts`
1. **Zero raw Arabic digits (`0-9`):** Expand every number into natural spoken words matching context:
   - Quantities & decimals: `12,500` → `"twelve thousand five hundred"`, `91.5%` → `"ninety-one point five percent"`
   - Years: `2026` → `"twenty twenty-six"`
   - Exponents: `2^128` → `"two to the one twenty-eighth"`
2. **Explicit acronym & identifier control:**
   - Initialisms spoken letter-by-letter: `API` → `"A P I"`, `UTXO` → `"U T X O"`, `TLS 1.3` → `"T L S one point three"`
   - Acronyms pronounced as words: write lowercase phonetically (`"raft"`, `"scram"`) so the TTS tokenizer never spells out uppercase letters.
   - URLs & filenames: `docs.example.io` → `"docs dot example dot I O"`, `config.toml` → `"config dot toml"`.
3. **Speaker name pronunciations:** Use phonetic spellings in `target_tts` (`tts_name` in `episode.toml`) when a speaker's handle or foreign name would otherwise be mispronounced in the target language, while keeping canonical spelling in `target_display`.
4. **Punctuation for prosody:** Replace em-dashes (`—`), slashes (`/`), and parentheticals with commas or periods so the TTS engine inserts clean micro-pauses.

### Run the Deterministic Validator
```bash
podtrans validate --episode <episode_id>
```
Fix any reported ID mismatches, missing glossary triggers, unexpanded digits/symbols in `target_tts`, or unintended number discrepancies until all chapters report **`0 error(s)`**.
