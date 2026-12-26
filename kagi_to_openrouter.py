#!/usr/bin/env python3
"""Convert Kagi Assistant conversation exports to OpenRouter chat exports.

Input ("Greeting Response" schema)::

    {
      "version": 1,
      "exported_at": "2026-12-26T20:08:26.156Z",
      "conversation": {"title": ..., "model_name": ...},
      "messages": [{"role": "user", "content": "..."},
                   {"role": "assistant", "content": "...", "model_name": ..., "tokens": ...}]
    }

Output (OpenRouter ``orpg.3.0`` schema): a flat store of ``characters`` (one per
model), ``messages`` (conversation tree) and ``items`` (message/reasoning
payloads), plus the empty artifact collections OpenRouter always writes.
"""

from __future__ import annotations

import argparse
import json
import random
import string
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

TARGET_VERSION = "orpg.3.0"
CONTEXT = "main-chat"

_ID_ALPHABET = string.ascii_letters + string.digits
_ID_LENGTH = 20

_TEXT_PART_TYPES = frozenset({"text", "input_text", "output_text"})
_REASONING_KEYS = ("reasoning", "reasoning_content", "thinking")
_ASSISTANT_METRIC_KEYS = (
    "model_name",
    "model_version",
    "tokens",
    "tokens_per_second",
    "cost_usd",
    "duration_ms",
)


class ConversionError(ValueError):
    """Raised when the Kagi export cannot be converted."""


# --------------------------------------------------------------------------- #
# Timestamps and IDs
# --------------------------------------------------------------------------- #


def parse_timestamp(value: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp; naive values are treated as UTC."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def format_timestamp(moment: datetime) -> str:
    """Format a timestamp the way OpenRouter does: millisecond precision, ``Z``."""
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + (
        f"{moment.microsecond // 1000:03d}Z"
    )


class _IdFactory:
    """Generate unique OpenRouter-style ids such as ``msg-1798315765-Ag0A4F...``."""

    def __init__(self, rng: random.Random | None = None) -> None:
        self._rng = rng or random.SystemRandom()
        self._used: set[str] = set()

    def new(self, prefix: str, moment: datetime) -> str:
        epoch = int(moment.timestamp())
        while True:
            suffix = "".join(self._rng.choice(_ID_ALPHABET) for _ in range(_ID_LENGTH))
            candidate = f"{prefix}-{epoch}-{suffix}"
            if candidate not in self._used:
                self._used.add(candidate)
                return candidate


# --------------------------------------------------------------------------- #
# Reading Kagi message content
# --------------------------------------------------------------------------- #


def extract_text(content: Any) -> str:
    """Flatten Kagi message content (string or list of parts) into plain text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks = []
        for part in content:
            if isinstance(part, str):
                chunks.append(part)
            elif isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str) and part.get("type") in _TEXT_PART_TYPES:
                    chunks.append(text)
        return "\n".join(chunk for chunk in chunks if chunk)
    raise ConversionError(
        f"unsupported message content type: {type(content).__name__}"
    )


def extract_reasoning(message: Mapping[str, Any]) -> str:
    for key in _REASONING_KEYS:
        value = message.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def references_to_annotations(references: Any) -> list[dict[str, Any]]:
    """Map Kagi source references onto OpenRouter ``url_citation`` annotations."""
    if not isinstance(references, list):
        return []
    annotations = []
    for reference in references:
        if isinstance(reference, str):
            url, title = reference, None
        elif isinstance(reference, dict):
            url = reference.get("url") or reference.get("link") or reference.get("href")
            title = reference.get("title") or reference.get("name")
        else:
            continue
        if not isinstance(url, str) or not url:
            continue
        annotation: dict[str, Any] = {"type": "url_citation", "url": url}
        if isinstance(title, str) and title:
            annotation["title"] = title
        annotations.append(annotation)
    return annotations


# --------------------------------------------------------------------------- #
# OpenRouter model metadata
# --------------------------------------------------------------------------- #


def default_model_info(slug: str) -> dict[str, Any]:
    """Return a complete ``modelInfo`` skeleton with unknown fields left empty."""
    author = slug.split("/", 1)[0] if "/" in slug else None
    short_name = slug.rsplit("/", 1)[-1]
    return {
        "slug": slug,
        "hf_slug": None,
        "updated_at": None,
        "created_at": None,
        "hf_updated_at": None,
        "name": short_name,
        "short_name": short_name,
        "author": author,
        "author_display_name": None,
        "author_icon_uri": None,
        "description": "",
        "model_version_group_id": None,
        "context_length": None,
        "input_modalities": ["text"],
        "output_modalities": ["text"],
        "has_text_output": True,
        "group": None,
        "instruct_type": None,
        "default_system": None,
        "default_stops": [],
        "hidden": False,
        "router": None,
        "warning_message": "",
        "promotion_message": "",
        "routing_error_message": "",
        "required_attestation_types": [],
        "is_private": False,
        "permaslug": slug,
        "supports_reasoning": False,
        "reasoning_config": None,
        "features": {},
        "default_parameters": {},
        "default_order": [],
        "quick_start_example_type": None,
        "previews_by_modality": {},
        "preview_thumbnail_url": None,
        "preview_audio": None,
        "author_flagship_modalities": [],
        "is_trainable_text": None,
        "is_trainable_image": None,
        "knowledge_cutoff": None,
        "limit_rpm": None,
        "limit_rpd": None,
        "endpoint": None,
        "display_required_attestation_types": [],
        "variant_deprecation_date": None,
        "request_paths": [],
    }


def _deep_merge(base: dict[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _sampling_parameters(model_info: Mapping[str, Any]) -> dict[str, Any]:
    defaults = model_info.get("default_parameters")
    if not isinstance(defaults, Mapping):
        return {}
    return {key: value for key, value in defaults.items() if value is not None}


def _build_character(
    character_id: str,
    slug: str,
    first_seen: datetime,
    last_seen: datetime,
    reasoning_enabled: bool,
    overrides: Mapping[str, Any],
) -> dict[str, Any]:
    model_info = _deep_merge(default_model_info(slug), overrides)
    return {
        "id": character_id,
        "model": slug,
        "modelInfo": model_info,
        "description": "",
        "includeDefaultSystemPrompt": True,
        "isStreaming": True,
        "samplingParameters": _sampling_parameters(model_info),
        "isDisabled": False,
        "isRemoved": False,
        "createdAt": format_timestamp(first_seen),
        "updatedAt": format_timestamp(last_seen),
        "reasoning": {"enabled": reasoning_enabled},
        "plugins": [],
    }


# --------------------------------------------------------------------------- #
# Conversion
# --------------------------------------------------------------------------- #


def _prepare_messages(
    messages: Iterable[Any], fallback_timestamp: datetime, fallback_model: str | None
) -> list[dict[str, Any]]:
    prepared = []
    for index, raw in enumerate(messages):
        if not isinstance(raw, Mapping):
            raise ConversionError(f"messages[{index}] is not a JSON object")
        role = raw.get("role")
        if not isinstance(role, str) or not role:
            raise ConversionError(f'messages[{index}] is missing a "role"')
        role = role.strip().lower()
        model_name = raw.get("model_name") or raw.get("model")
        if not isinstance(model_name, str) or not model_name:
            model_name = fallback_model if role == "assistant" else None
        prepared.append(
            {
                "role": role,
                "text": extract_text(raw.get("content")),
                "reasoning": extract_reasoning(raw),
                "annotations": references_to_annotations(raw.get("references")),
                "model_name": model_name,
                "timestamp": parse_timestamp(raw.get("created_at")) or fallback_timestamp,
                "metrics": {
                    key: raw[key] for key in _ASSISTANT_METRIC_KEYS if key in raw
                },
            }
        )
    return prepared


def convert_export(
    export: Mapping[str, Any],
    *,
    title: str | None = None,
    model_map: Mapping[str, str] | None = None,
    model_info: Mapping[str, Mapping[str, Any]] | None = None,
    rng: random.Random | None = None,
) -> dict[str, Any]:
    """Convert a Kagi conversation export into an OpenRouter ``orpg.3.0`` export.

    ``model_map`` maps Kagi model names to OpenRouter slugs; ``model_info`` maps
    either a Kagi model name or an OpenRouter slug to partial ``modelInfo``
    overrides. ``rng`` makes the generated ids reproducible.
    """
    if not isinstance(export, Mapping):
        raise ConversionError("Kagi export must be a JSON object")
    raw_messages = export.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ConversionError('Kagi export must contain a non-empty "messages" array')

    conversation = export.get("conversation")
    if not isinstance(conversation, Mapping):
        conversation = {}
    model_map = dict(model_map or {})
    model_info = dict(model_info or {})

    fallback_timestamp = (
        parse_timestamp(export.get("exported_at")) or datetime.now(timezone.utc)
    )
    fallback_model = conversation.get("model_name")
    if not isinstance(fallback_model, str) or not fallback_model:
        fallback_model = None

    prepared = _prepare_messages(raw_messages, fallback_timestamp, fallback_model)
    ids = _IdFactory(rng)

    characters: dict[str, dict[str, Any]] = {}
    character_ids: dict[str, str] = {}
    spans: dict[str, dict[str, Any]] = {}

    for message in prepared:
        if message["role"] != "assistant":
            continue
        slug = model_map.get(message["model_name"], message["model_name"])
        if not slug:
            raise ConversionError(
                "assistant message has no model name; set one or use "
                "conversation.model_name"
            )
        message["slug"] = slug
        span = spans.setdefault(
            slug,
            {
                "name": message["model_name"],
                "first": message["timestamp"],
                "last": message["timestamp"],
                "reasoning": False,
            },
        )
        span["first"] = min(span["first"], message["timestamp"])
        span["last"] = max(span["last"], message["timestamp"])
        span["reasoning"] = span["reasoning"] or bool(message["reasoning"])

    for slug, span in spans.items():
        character_id = ids.new("char", span["first"])
        character_ids[slug] = character_id
        overrides = model_info.get(slug) or model_info.get(span["name"]) or {}
        characters[character_id] = _build_character(
            character_id,
            slug,
            span["first"],
            span["last"],
            span["reasoning"],
            overrides,
        )

    out_messages: dict[str, dict[str, Any]] = {}
    out_items: dict[str, dict[str, Any]] = {}
    parent_id: str | None = None

    for message in prepared:
        timestamp = message["timestamp"]
        message_id = ids.new("msg", timestamp)
        is_assistant = message["role"] == "assistant"
        entry: dict[str, Any] = {"id": message_id}
        if parent_id is not None:
            entry["parentMessageId"] = parent_id
        entry.update(
            {
                "context": CONTEXT,
                "contentType": "text",
                "characterId": character_ids[message["slug"]]
                if is_assistant
                else "USER",
                "createdAt": format_timestamp(timestamp),
                "updatedAt": format_timestamp(timestamp),
                "isEdited": False,
                "isRetrying": False,
                "isCollapsed": False,
                "type": "assistant" if is_assistant else "user",
            }
        )

        item_entry: dict[str, Any] = {"type": "message"}
        if is_assistant:
            item_id = ids.new("a-msg-item", timestamp)
            out_items[item_id] = {
                "id": item_id,
                "messageId": message_id,
                "data": {
                    "id": item_id,
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "output_text",
                            "text": message["text"],
                            "annotations": message["annotations"],
                            "logprobs": [],
                        }
                    ],
                },
            }
            metadata: dict[str, Any] = {
                "plugins": [],
                "variantSlug": message["slug"],
                "requestedModel": message["slug"],
                "serverTools": {"webSearchEngine": "auto", "webFetchEngine": "auto"},
            }
            if message["metrics"]:
                metadata["kagi"] = dict(message["metrics"])
            entry["isGenerating"] = False
            entry["metadata"] = metadata
            item_entry.update({"outputIndex": 0, "sequenceIndex": 0})

            if message["reasoning"]:
                # OpenRouter links reasoning items through messageId only; the
                # message's own item list keeps just the message item.
                reasoning_id = ids.new("rs", timestamp)
                out_items[reasoning_id] = {
                    "id": reasoning_id,
                    "messageId": message_id,
                    "data": {
                        "id": reasoning_id,
                        "type": "reasoning",
                        "status": "completed",
                        "summary": [
                            {"type": "summary_text", "text": message["reasoning"]}
                        ],
                    },
                }
        else:
            item_id = ids.new("item", timestamp)
            out_items[item_id] = {
                "id": item_id,
                "messageId": message_id,
                "data": {
                    "type": "message",
                    "role": message["role"],
                    "content": [{"type": "input_text", "text": message["text"]}],
                },
            }

        entry["items"] = [{"id": item_id, **item_entry}]

        out_messages[message_id] = entry
        parent_id = message_id

    return {
        "version": TARGET_VERSION,
        "title": title
        or conversation.get("title")
        or export.get("title")
        or "Kagi conversation",
        "characters": characters,
        "messages": out_messages,
        "items": out_items,
        "artifacts": {},
        "artifactFiles": {},
        "artifactVersions": {},
        "artifactFileContents": {},
    }


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #


def validate_export(export: Mapping[str, Any]) -> list[str]:
    """Return a list of consistency problems found in an OpenRouter export."""
    problems: list[str] = []

    if export.get("version") != TARGET_VERSION:
        problems.append(f'version should be "{TARGET_VERSION}"')
    for key in ("characters", "messages", "items"):
        if not isinstance(export.get(key), dict):
            problems.append(f'"{key}" must be an object')
    if problems:
        return problems

    characters = export["characters"]
    messages = export["messages"]
    items = export["items"]

    for key, character in characters.items():
        if character.get("id") != key:
            problems.append(f"character {key}: id does not match key")
        if not character.get("model"):
            problems.append(f"character {key}: missing model")

    item_owner: dict[str, str] = {}
    for key, item in items.items():
        if item.get("id") != key:
            problems.append(f"item {key}: id does not match key")
        owner = item.get("messageId")
        if owner not in messages:
            problems.append(f"item {key}: unknown messageId {owner!r}")
        else:
            item_owner[key] = owner

    for key, message in messages.items():
        if message.get("id") != key:
            problems.append(f"message {key}: id does not match key")
        character_id = message.get("characterId")
        if character_id != "USER" and character_id not in characters:
            problems.append(f"message {key}: unknown characterId {character_id!r}")
        parent = message.get("parentMessageId")
        if parent is not None and parent not in messages:
            problems.append(f"message {key}: unknown parentMessageId {parent!r}")
        for reference in message.get("items") or []:
            item_id = reference.get("id")
            if item_id not in items:
                problems.append(f"message {key}: unknown item {item_id!r}")
            elif item_owner.get(item_id) != key:
                problems.append(
                    f"message {key}: item {item_id!r} belongs to another message"
                )
        if not message.get("items"):
            problems.append(f"message {key}: has no items")

    return problems


# --------------------------------------------------------------------------- #
# Command line interface
# --------------------------------------------------------------------------- #


def _read_json(path: str, label: str) -> Any:
    try:
        if path == "-":
            return json.load(sys.stdin)
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConversionError(f"cannot read {label} {path!r}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ConversionError(f"{label} {path!r} is not valid JSON: {exc}") from exc


def _default_output(input_path: str) -> str:
    source = Path(input_path)
    return str(source.with_name(f"{source.stem}-openrouter.json"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kagi_to_openrouter.py",
        description=(
            "Convert a Kagi conversation export into an OpenRouter chat export "
            f"({TARGET_VERSION})."
        ),
        epilog=(
            "examples:\n"
            "  kagi_to_openrouter.py 'Greeting Response.json'\n"
            "  kagi_to_openrouter.py export.json -o chat.json --seed 7\n"
            "  kagi_to_openrouter.py export.json --model-map models.json\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("input", help='Kagi export file ("-" reads stdin)')
    parser.add_argument(
        "-o",
        "--output",
        help='output file ("-" writes stdout; default: "<input>-openrouter.json")',
    )
    parser.add_argument("-t", "--title", help="override the conversation title")
    parser.add_argument(
        "--model-map",
        metavar="FILE",
        help='JSON object mapping Kagi model names to OpenRouter slugs, e.g. '
        '{"deepseek-v4-1-flash": "deepseek/deepseek-v3.2"}',
    )
    parser.add_argument(
        "--model-info",
        metavar="FILE",
        help="JSON object mapping model slugs (or Kagi model names) to partial "
        "OpenRouter modelInfo objects",
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="seed for deterministic id generation",
    )
    parser.add_argument(
        "--indent",
        type=int,
        default=2,
        help="output indentation (default: 2)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="validate the generated export and fail if it is inconsistent",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        source = _read_json(args.input, "input file")
        model_map = _read_json(args.model_map, "model map") if args.model_map else {}
        model_info = _read_json(args.model_info, "model info") if args.model_info else {}
        if not isinstance(model_map, dict):
            raise ConversionError("model map must be a JSON object")
        if not isinstance(model_info, dict):
            raise ConversionError("model info must be a JSON object")

        export = convert_export(
            source,
            title=args.title,
            model_map=model_map,
            model_info=model_info,
            rng=random.Random(args.seed) if args.seed is not None else None,
        )
    except ConversionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.check:
        problems = validate_export(export)
        if problems:
            for problem in problems:
                print(f"error: {problem}", file=sys.stderr)
            return 1

    rendered = json.dumps(export, indent=args.indent, ensure_ascii=False) + "\n"
    output = args.output or _default_output(args.input)
    if output == "-":
        sys.stdout.write(rendered)
    else:
        Path(output).write_text(rendered, encoding="utf-8")
        print(f"wrote {output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
