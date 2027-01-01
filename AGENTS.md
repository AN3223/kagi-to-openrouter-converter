# AGENTS.md

## Project

Converts Kagi Assistant conversation exports (the "Greeting Response" schema) into
OpenRouter chat exports (`orpg.3.0`) and back, and into Open WebUI chat exports.

## Layout

- `kagi_to_openrouter.py` — Kagi <-> OpenRouter converter library + CLI
  (stdlib only, Python 3.10+). `--to-kagi` runs the reverse direction.
- `kagi_to_openwebui.jq` — Kagi -> Open WebUI converter (jq 1.7 filter).
- `test_kagi_to_openrouter.py` — unittest suite; no third-party test runner installed.
- `test_kagi_to_openwebui.py` — unittest suite for the jq filter (skips without jq).
- `Greeting Response.json` — sample Kagi export (input).
- `OpenRouter Chat Sat Dec 26 2026.json` — reference OpenRouter export (target shape).
- `chat-export-*.json` — reference Open WebUI export (target shape); a local
  sample holding real conversation data, so it is not committed.

## Commands

```bash
python -m unittest test_kagi_to_openrouter -v          # run tests (offline)
python kagi_to_openrouter.py 'Greeting Response.json'  # write <stem>-openrouter.json
python kagi_to_openrouter.py in.json -o - --seed 1     # deterministic ids, stdout
python kagi_to_openrouter.py in.json --model-catalog models.json  # offline resolution
python kagi_to_openrouter.py --check 'OpenRouter Chat.json'       # validate a file
python kagi_to_openrouter.py --to-kagi 'OpenRouter Chat.json'  # OpenRouter -> Kagi
jq -f kagi_to_openwebui.jq 'Greeting Response.json' > owui.json  # Kagi -> Open WebUI
python -m unittest test_kagi_to_openwebui -v          # jq filter tests (needs jq 1.7)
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
  string, `tokensPerSecond`, `duration`); Kagi provenance is flat strings
  (`kagiModelName`, `kagiModelVersion`) so the UI never meets an unknown nested
  object in `metadata`.
- Kagi model names are not OpenRouter slugs. Names are resolved against
  `https://openrouter.ai/api/v1/models` by default (punctuation-insensitive, exact
  or near-exact only, version-specific snapshots preferred) and the character's
  `modelInfo` is filled from the catalog. Unresolved names fall back to
  `openrouter/auto`, because a character pointing at an unknown model opens the
  chat broken; `--no-resolve-models` keeps the raw names, `--model-map` and
  `--model-info` still override everything.
- `validate_export` mirrors the schema OpenRouter parses uploads with: one
  invalid entry (for example a citation without offsets) rejects the whole file,
  so `--check` runs those rules before an upload.
- `test_shape_matches_reference_export` compares key sets against the reference
  export, so any new output field must also exist in that reference file.
- The reverse direction keeps the deepest branch of the message tree (a Kagi
  conversation is linear) and prefers a branch that produced text, because a
  failed retry leaves a `refusal` item behind and would otherwise win on
  `createdAt`; `conversation.model_name` prefers `metadata.kagiModelName`, so a
  round trip restores the original Kagi name, and `--model-map` is inverted for
  exports that do not carry it.
- Open WebUI's import dialog posts rows to `/api/v1/chats/import`; the server
  assigns the chat id and the message author, and reads only `chat.title`,
  `chat.history.messages` and `history.currentId`. The jq filter therefore emits
  a linear chain with positional ids (`kagi-1`, `kagi-2`, ...), `content` as the
  joined reply text, `output` items for reasoning/message, Kagi `references` as
  `sources`, and `usage.total_tokens`/`usage.cost` from Kagi's numbers.
- Open WebUI's own export splits the model field: user turns carry `models:
  [slug]`, replies carry `model: slug` plus `modelIdx`. Keep that split, since
  the reference export always looks like this.
