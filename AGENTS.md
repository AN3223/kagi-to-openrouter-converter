# AGENTS.md

## Project

Converts Kagi Assistant conversation exports (the "Greeting Response" schema) into
OpenRouter chat exports (`orpg.3.0`).

## Layout

- `kagi_to_openrouter.py` — converter library + CLI (stdlib only, Python 3.10+).
- `test_kagi_to_openrouter.py` — unittest suite; no third-party test runner installed.
- `Greeting Response.json` — sample Kagi export (input).
- `OpenRouter Chat Sat Dec 26 2026.json` — reference OpenRouter export (target shape).

## Commands

```bash
python -m unittest test_kagi_to_openrouter -v          # run tests
python kagi_to_openrouter.py 'Greeting Response.json'  # write <stem>-openrouter.json
python kagi_to_openrouter.py in.json -o - --seed 1     # deterministic ids, stdout
```

## Format notes

- OpenRouter stores everything in flat maps: `characters` (one per model),
  `messages` (linked via `parentMessageId`), `items` (message/reasoning payloads
  linked via `messageId`). Artifact collections are always present but empty.
- Every item must be referenced from its message's `items` list or the chat does
  not render it; assistant references carry `outputIndex`/`sequenceIndex`
  (message item `0`, reasoning item `1`).
- Kagi system messages become OpenRouter `system` messages owned by the built-in
  `SYSTEM` character; other non-assistant roles become `user` messages, because
  the schema only accepts `user`, `system` and `developer` for input items.
- `url_citation` annotations require `title`, `start_index` and `end_index`; Kagi
  references carry no offsets, so they are anchored to the whole message text.
- Usage numbers use OpenRouter's own metadata fields (`tokensCount`, `cost` as a
  string, `tokensPerSecond`, `duration`); Kagi-only provenance goes under
  `metadata.kagi`.
- Kagi model names are not OpenRouter slugs, so mapping is explicit
  (`--model-map`) and `modelInfo` metadata comes from `--model-info`; otherwise a
  skeleton with empty values is emitted.
- `validate_export` mirrors the schema OpenRouter parses uploads with: one
  invalid entry (for example a citation without offsets) rejects the whole file,
  so `--check` runs those rules before an upload.
- `test_shape_matches_reference_export` compares key sets against the reference
  export, so any new output field must also exist in that reference file.
