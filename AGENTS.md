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
- Reasoning items are reachable only through `messageId`; the owning message's
  `items` list holds just the message item.
- Kagi model names are not OpenRouter slugs, so mapping is explicit
  (`--model-map`) and `modelInfo` metadata comes from `--model-info`; otherwise a
  skeleton with empty values is emitted.
- `test_shape_matches_reference_export` compares key sets against the reference
  export, so any new output field must also exist in that reference file.
