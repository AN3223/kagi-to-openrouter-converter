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

With ``--to-kagi`` the conversion runs the other way: an OpenRouter export is
turned back into a Kagi conversation, keeping the longest branch of the message
tree, the reasoning text, the citations and the usage numbers.

Kagi model names are not OpenRouter ids, so each one is resolved against
OpenRouter's public model catalog by default and the character gets the real
``modelInfo``; a chat whose character points at a model OpenRouter does not know
opens broken in the UI, so unresolved names fall back to ``openrouter/auto``
(see ``--model-map``, ``--fallback-model`` and ``--no-resolve-models``).
"""

from __future__ import annotations

import argparse
import difflib
import json
import random
import re
import string
import sys
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

TARGET_VERSION = "orpg.3.0"
CONTEXT = "main-chat"
CATALOG_URL = "https://openrouter.ai/api/v1/models"
FALLBACK_MODEL_SLUG = "openrouter/auto"
_VARIANT_SUFFIX = re.compile(r":[a-z0-9-]+$")
_RESOLVE_RATIO = 0.9

_ID_ALPHABET = string.ascii_letters + string.digits
_ID_LENGTH = 20

_TEXT_PART_TYPES = frozenset({"text", "input_text", "output_text"})
_REASONING_KEYS = ("reasoning", "reasoning_content", "thinking")
_REFERENCE_KEYS = ("references", "citations", "sources", "search_results")
_ASSISTANT_METRIC_KEYS = (
    "model_name",
    "model_version",
    "tokens",
    "tokens_per_second",
    "cost_usd",
    "duration_ms",
)

# Enumerations OpenRouter's export schema validates against.
_MESSAGE_TYPES = frozenset({"user", "assistant", "system"})
_CONTEXTS = frozenset({"main-chat", "artifact-chat"})
_CONTENT_TYPES = frozenset({"text", "artifact", "artifact-version"})
_STATUSES = frozenset({"completed", "incomplete", "in_progress"})
_INPUT_ROLES = frozenset({"user", "system", "developer"})
_SPECIAL_CHARACTERS = frozenset({"USER", "SYSTEM", "DELETED"})


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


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


def references_to_annotations(references: Any, text: str) -> list[dict[str, Any]]:
    """Map Kagi source references onto OpenRouter ``url_citation`` annotations.

    OpenRouter's ``url_citation`` requires ``title``, ``start_index`` and
    ``end_index``; a reference missing them is anchored to the whole message,
    because Kagi does not record citation offsets.
    """
    if not isinstance(references, list):
        return []
    text_length = len(text)
    annotations = []
    for reference in references:
        if isinstance(reference, str):
            url, title, start, end = reference, None, None, None
        elif isinstance(reference, dict):
            url = reference.get("url") or reference.get("link") or reference.get("href")
            title = reference.get("title") or reference.get("name")
            start = reference.get("start_index")
            end = reference.get("end_index")
        else:
            continue
        if not isinstance(url, str) or not url:
            continue
        start_index = min(start, text_length) if isinstance(start, int) else 0
        end_index = end if isinstance(end, int) else text_length
        annotations.append(
            {
                "type": "url_citation",
                "url": url,
                "title": title if isinstance(title, str) and title else url,
                "start_index": max(start_index, 0),
                "end_index": min(max(end_index, start_index), text_length),
            }
        )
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


def load_model_catalog(source: str | None = None) -> list[dict[str, Any]]:
    """Load OpenRouter's model catalog from a file, stdin, or the public API."""
    try:
        if source == "-":
            payload = json.load(sys.stdin)
        elif source:
            payload = json.loads(Path(source).read_text(encoding="utf-8"))
        else:
            with urllib.request.urlopen(CATALOG_URL, timeout=20) as response:
                payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise ConversionError(f"cannot download the model catalog: {exc}") from exc
    except OSError as exc:
        raise ConversionError(f"cannot read the model catalog: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ConversionError(f"the model catalog is not valid JSON: {exc}") from exc
    entries = payload.get("data") if isinstance(payload, Mapping) else payload
    if not isinstance(entries, list):
        raise ConversionError('model catalog must be a list or {"data": [...]}')
    return [
        entry
        for entry in entries
        if isinstance(entry, Mapping) and isinstance(entry.get("id"), str)
    ]


def _slug_key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").lower())


def resolve_model_slug(
    name: str, catalog: Sequence[Mapping[str, Any]]
) -> str | None:
    """Return the OpenRouter model id for a Kagi model name, if it is unambiguous.

    Kagi names such as ``deepseek-v4-1-flash`` differ from OpenRouter ids only in
    punctuation, so comparison ignores punctuation and case. Variant ids
    (``:batch``, ``:free``) are only used when nothing plainer matches, and a
    near-tie between two models counts as unresolved rather than a guess.
    """
    key = _slug_key(name.rsplit("/", 1)[-1]) or _slug_key(name)
    if not key:
        return None

    plain: dict[str, str] = {}
    variants: dict[str, str] = {}
    for entry in catalog:
        model_id = entry["id"]
        base = _VARIANT_SUFFIX.sub("", model_id)
        target = plain if base == model_id else variants
        for value in (
            model_id,
            model_id.rsplit("/", 1)[-1],
            base,
            base.rsplit("/", 1)[-1],
            entry.get("name"),
            entry.get("canonical_slug"),
        ):
            token = _slug_key(value)
            if token:
                target.setdefault(token, model_id)

    for index in (plain, variants):
        if key in index:
            return index[key]

    # Score plain ids only: every :batch/:tee variant of a model scores the same
    # as the model itself, which would otherwise make every match look ambiguous.
    scores: dict[str, float] = {}
    for token, model_id in plain.items():
        ratio = difflib.SequenceMatcher(None, key, token).ratio()
        if ratio > scores.get(model_id, 0.0):
            scores[model_id] = ratio
    ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    if not ranked or ranked[0][1] < _RESOLVE_RATIO:
        return None
    if len(ranked) > 1 and ranked[1][1] > ranked[0][1] - 0.02:
        return None
    return ranked[0][0]


def _epoch_to_timestamp(value: Any) -> str | None:
    if not _is_number(value):
        return None
    return format_timestamp(datetime.fromtimestamp(value, timezone.utc))


def model_info_from_catalog(entry: Mapping[str, Any]) -> dict[str, Any]:
    """Turn a catalog entry into the ``modelInfo`` object an export stores."""
    model_id = entry["id"]
    author = model_id.split("/", 1)[0]
    name = entry.get("name") if isinstance(entry.get("name"), str) else ""
    architecture = (
        entry.get("architecture")
        if isinstance(entry.get("architecture"), Mapping)
        else {}
    )
    supported = (
        entry.get("supported_parameters")
        if isinstance(entry.get("supported_parameters"), list)
        else []
    )
    reasoning = (
        entry.get("reasoning") if isinstance(entry.get("reasoning"), Mapping) else {}
    )
    info = default_model_info(model_id)
    output_modalities = architecture.get("output_modalities")
    if not isinstance(output_modalities, list) or not output_modalities:
        output_modalities = info["output_modalities"]
    input_modalities = architecture.get("input_modalities")
    if not isinstance(input_modalities, list) or not input_modalities:
        input_modalities = info["input_modalities"]
    created = _epoch_to_timestamp(entry.get("created"))
    info.update(
        {
            "name": name or info["name"],
            "short_name": name.split(": ", 1)[-1] if name else info["short_name"],
            "author": author,
            "author_display_name": (
                name.split(": ", 1)[0] if ": " in name else author
            ),
            "permaslug": entry.get("canonical_slug") or model_id,
            "hf_slug": entry.get("hugging_face_id"),
            "description": entry.get("description") or "",
            "context_length": entry.get("context_length"),
            "input_modalities": input_modalities,
            "output_modalities": output_modalities,
            "has_text_output": "text" in output_modalities,
            "instruct_type": architecture.get("instruct_type"),
            "default_parameters": entry.get("default_parameters") or {},
            "knowledge_cutoff": entry.get("knowledge_cutoff"),
            "supports_reasoning": bool(reasoning) or "reasoning" in supported,
            "created_at": created,
            "updated_at": created,
        }
    )
    return info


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


def _first_list(message: Mapping[str, Any]) -> Any:
    for key in _REFERENCE_KEYS:
        value = message.get(key)
        if isinstance(value, list):
            return value
    return None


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
        text = extract_text(raw.get("content"))
        prepared.append(
            {
                "role": role,
                "text": text,
                "reasoning": extract_reasoning(raw),
                "annotations": references_to_annotations(_first_list(raw), text),
                "model_name": model_name,
                "timestamp": parse_timestamp(raw.get("created_at")) or fallback_timestamp,
                "metrics": {
                    key: raw[key] for key in _ASSISTANT_METRIC_KEYS if key in raw
                },
            }
        )
    return prepared


def _native_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Map Kagi usage numbers onto the metadata fields OpenRouter itself writes."""
    native: dict[str, Any] = {}
    tokens = metrics.get("tokens")
    if _is_int(tokens):
        native["tokensCount"] = tokens
    cost = metrics.get("cost_usd")
    if _is_number(cost):
        native["cost"] = f"{cost:.10f}".rstrip("0").rstrip(".") or "0"
    speed = metrics.get("tokens_per_second")
    if _is_number(speed):
        native["tokensPerSecond"] = speed
    duration = metrics.get("duration_ms")
    if _is_number(duration):
        native["duration"] = duration
    return native


def _item_references(
    created: list[tuple[str, str]], *, indexed: bool
) -> list[dict[str, Any]]:
    """Build the message's item references; assistant items carry their order."""
    references = []
    for index, (item_id, item_type) in enumerate(created):
        reference: dict[str, Any] = {"id": item_id, "type": item_type}
        if indexed:
            reference.update({"outputIndex": index, "sequenceIndex": index})
        references.append(reference)
    return references


def convert_export(
    export: Mapping[str, Any],
    *,
    title: str | None = None,
    model_map: Mapping[str, str] | None = None,
    model_info: Mapping[str, Mapping[str, Any]] | None = None,
    catalog: Sequence[Mapping[str, Any]] | None = None,
    fallback_model: str | None = None,
    keep_model_names: bool = False,
    rng: random.Random | None = None,
    warn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Convert a Kagi conversation export into an OpenRouter ``orpg.3.0`` export.

    ``model_map`` maps Kagi model names to OpenRouter slugs; ``model_info`` maps
    either a Kagi model name or an OpenRouter slug to partial ``modelInfo``
    overrides. ``catalog`` is OpenRouter's model list, used to resolve Kagi model
    names to real ids and to fill ``modelInfo`` from real data; unresolved names
    fall back to ``fallback_model`` unless ``keep_model_names`` is set, because a
    chat whose character points at an unknown model breaks the OpenRouter UI.
    ``rng`` makes the generated ids reproducible and ``warn`` receives messages
    about models that could not be resolved.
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
    conversation_model = conversation.get("model_name")
    if not isinstance(conversation_model, str) or not conversation_model:
        conversation_model = None

    prepared = _prepare_messages(raw_messages, fallback_timestamp, conversation_model)
    ids = _IdFactory(rng)

    characters: dict[str, dict[str, Any]] = {}
    character_ids: dict[str, str] = {}
    spans: dict[str, dict[str, Any]] = {}

    entries = {entry["id"]: entry for entry in catalog or ()}

    def resolve(message: Mapping[str, Any]) -> tuple[str, str]:
        """Return the model name as written and the catalog id to store."""
        mapped = model_map.get(message["model_name"], message["model_name"])
        if not mapped:
            raise ConversionError(
                "assistant message has no model name; set one or use "
                "conversation.model_name"
            )
        if not catalog:
            return mapped, mapped
        for candidate in (message["metrics"].get("model_version"), mapped):
            if isinstance(candidate, str) and candidate:
                found = resolve_model_slug(candidate, catalog)
                if found:
                    return mapped, found
        if keep_model_names or "/" in mapped:
            if warn:
                warn(f"model {mapped!r} is not in the OpenRouter catalog")
            return mapped, mapped
        fallback = fallback_model or FALLBACK_MODEL_SLUG
        if warn:
            warn(
                f"model {mapped!r} is not in the OpenRouter catalog; using "
                f"{fallback!r} so the chat opens (map it with --model-map)"
            )
        return mapped, fallback

    for message in prepared:
        if message["role"] != "assistant":
            continue
        mapped, slug = resolve(message)
        message["slug"] = slug
        span = spans.setdefault(
            slug,
            {
                "name": message["model_name"],
                "mapped": mapped,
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
        keys = [slug]
        if catalog:
            # A version-specific snapshot resolves to e.g. "...-1214", but the
            # user can only know the plain catalog id, so honour that key too.
            keys.append(resolve_model_slug(span["mapped"], catalog))
        keys.extend([span["mapped"], span["name"]])
        overrides = next(
            (dict(model_info[key]) for key in keys if key and key in model_info),
            {},
        )
        entry = entries.get(slug)
        if entry is not None:
            overrides = _deep_merge(model_info_from_catalog(entry), overrides)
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
        role = message["role"]
        is_assistant = role == "assistant"
        is_system = role == "system"
        message_type = "assistant" if is_assistant else "system" if is_system else "user"
        if is_assistant:
            character_id = character_ids[message["slug"]]
        else:
            character_id = "SYSTEM" if is_system else "USER"

        entry: dict[str, Any] = {"id": message_id}
        if parent_id is not None:
            entry["parentMessageId"] = parent_id
        entry.update(
            {
                "context": CONTEXT,
                "contentType": "text",
                "characterId": character_id,
                "createdAt": format_timestamp(timestamp),
                "updatedAt": format_timestamp(timestamp),
                "isEdited": False,
                "isRetrying": False,
                "isCollapsed": False,
                "type": message_type,
            }
        )

        created: list[tuple[str, str]] = []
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
            created.append((item_id, "message"))

            metadata: dict[str, Any] = {
                "plugins": [],
                "variantSlug": message["slug"],
                "requestedModel": message["slug"],
                "serverTools": {"webSearchEngine": "auto", "webFetchEngine": "auto"},
            }
            metadata.update(_native_metrics(message["metrics"]))
            # Provenance stays flat: metadata is rendered by the UI, so a nested
            # object of unknown shape is the one thing worth avoiding.
            for key, field in (
                ("model_name", "kagiModelName"),
                ("model_version", "kagiModelVersion"),
            ):
                value = message["metrics"].get(key)
                if isinstance(value, str) and value:
                    metadata[field] = value
            entry["isGenerating"] = False
            entry["metadata"] = metadata

            if message["reasoning"]:
                reasoning_id = ids.new("rs", timestamp)
                out_items[reasoning_id] = {
                    "id": reasoning_id,
                    "messageId": message_id,
                    "data": {
                        "id": reasoning_id,
                        "type": "reasoning",
                        "status": "completed",
                        "content": [
                            {"type": "reasoning_text", "text": message["reasoning"]}
                        ],
                        "summary": [
                            {"type": "summary_text", "text": message["reasoning"]}
                        ],
                    },
                }
                created.append((reasoning_id, "reasoning"))
        else:
            item_id = ids.new("item", timestamp)
            out_items[item_id] = {
                "id": item_id,
                "messageId": message_id,
                "data": {
                    "type": "message",
                    # OpenRouter only accepts user, system and developer here.
                    "role": role if role in _INPUT_ROLES else "user",
                    "content": [{"type": "input_text", "text": message["text"]}],
                },
            }
            created.append((item_id, "message"))

        entry["items"] = _item_references(created, indexed=is_assistant)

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
# Reverse direction: OpenRouter chat export -> Kagi Assistant export
# --------------------------------------------------------------------------- #


def format_kagi_timestamp(moment: datetime) -> str:
    """Format a timestamp the way Kagi writes it: microseconds, no offset."""
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")


def _conversation_chain(
    messages: Mapping[str, Mapping[str, Any]],
    items: Mapping[str, Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    """Return the root-to-leaf chain to keep, oldest first.

    OpenRouter chats are trees (a retry adds a sibling), while a Kagi
    conversation is a single line. Prefer the deepest branch, then one that
    actually produced text: a failed retry leaves a ``refusal`` item behind and
    must not shadow the reply that worked. The latest branch wins what is left.
    """
    children: dict[str, list[str]] = {message_id: [] for message_id in messages}
    roots: list[str] = []
    for message_id, entry in messages.items():
        parent = entry.get("parentMessageId")
        if isinstance(parent, str) and parent in messages:
            children[parent].append(message_id)
        else:
            roots.append(message_id)
    if not roots:
        raise ConversionError("OpenRouter export has no root message")

    best: list[str] = []
    best_key: tuple[int, bool, float] | None = None
    stack: list[tuple[str, list[str]]] = [(root, [root]) for root in roots]
    while stack:
        message_id, path = stack.pop()
        if not children[message_id]:
            entry = messages[message_id]
            leaf_items = _message_items(entry, items)
            text = _parts_text(leaf_items, "message", _TEXT_PART_TYPES)
            moment = parse_timestamp(entry.get("createdAt"))
            key = (len(path), bool(text), moment.timestamp() if moment else 0.0)
            if best_key is None or key > best_key:
                best_key, best = key, path
            continue
        for child in children[message_id]:
            stack.append((child, path + [child]))
    return [messages[message_id] for message_id in best]


def _message_items(
    entry: Mapping[str, Any], items: Mapping[str, Mapping[str, Any]]
) -> list[Mapping[str, Any]]:
    """Return an entry's items in output order, referenced or attributed."""
    references = entry.get("items")
    ordered: list[Mapping[str, Any]] = []
    if isinstance(references, list) and references:
        indexed = [
            (index, reference)
            for index, reference in enumerate(references)
            if isinstance(reference, Mapping) and isinstance(reference.get("id"), str)
        ]
        if indexed and all(_is_int(ref.get("outputIndex")) for _, ref in indexed):
            indexed.sort(
                key=lambda pair: (
                    pair[1]["outputIndex"],
                    pair[1].get("sequenceIndex", 0)
                    if _is_int(pair[1].get("sequenceIndex"))
                    else 0,
                )
            )
        for _, reference in indexed:
            item = items.get(reference["id"])
            if isinstance(item, Mapping):
                ordered.append(item)
    if ordered:
        return ordered
    message_id = entry.get("id")
    return [
        item
        for item in items.values()
        if isinstance(item, Mapping) and item.get("messageId") == message_id
    ]


def _text_parts(content: Any, wanted: frozenset[str]) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    return "\n".join(
        part["text"]
        for part in content
        if isinstance(part, Mapping)
        and part.get("type") in wanted
        and isinstance(part.get("text"), str)
        and part["text"]
    )


def _parts_text(items: Iterable[Any], item_type: str, part_types: Iterable[str]) -> str:
    """Join the text parts of every item of ``item_type``, in order.

    A reasoning item carries its text in ``content`` or, when the model only
    produced a summary, in ``summary``.
    """
    wanted = frozenset(part_types)
    chunks: list[str] = []
    for item in items:
        data = item.get("data")
        if not isinstance(data, Mapping) or data.get("type") != item_type:
            continue
        text = _text_parts(data.get("content"), wanted) or _text_parts(
            data.get("summary"), wanted
        )
        if text:
            chunks.append(text)
    return "\n".join(chunks)


def _refusal_text(items: Iterable[Any]) -> str:
    """Return the message a failed generation left behind, if that is all there is."""
    for item in items:
        data = item.get("data")
        if not isinstance(data, Mapping) or data.get("type") != "message":
            continue
        content = data.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, Mapping) or part.get("type") != "refusal":
                continue
            refusal = part.get("refusal")
            if isinstance(refusal, str) and refusal:
                return refusal
    return ""


def _items_to_references(items: Iterable[Any]) -> list[dict[str, Any]]:
    """Collect ``url_citation`` annotations back into Kagi references."""
    references: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in items:
        data = item.get("data")
        if not isinstance(data, Mapping) or data.get("type") != "message":
            continue
        content = data.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, Mapping):
                continue
            annotations = part.get("annotations")
            if not isinstance(annotations, list):
                continue
            for annotation in annotations:
                if not isinstance(annotation, Mapping):
                    continue
                if annotation.get("type") != "url_citation":
                    continue
                url = annotation.get("url")
                if not isinstance(url, str) or not url or url in seen:
                    continue
                seen.add(url)
                title = annotation.get("title")
                reference: dict[str, Any] = {
                    "title": title if isinstance(title, str) and title else url,
                    "url": url,
                }
                for key in ("start_index", "end_index"):
                    if _is_int(annotation.get(key)):
                        reference[key] = annotation[key]
                references.append(reference)
    return references


def _kagi_model_name(
    entry: Mapping[str, Any],
    characters: Mapping[str, Mapping[str, Any]],
    reverse_map: Mapping[str, str],
) -> str:
    """Recover the model name the way Kagi writes it."""
    metadata = entry.get("metadata")
    metadata = metadata if isinstance(metadata, Mapping) else {}
    recorded = metadata.get("kagiModelName")
    if isinstance(recorded, str) and recorded:
        return recorded
    character = characters.get(entry.get("characterId"))
    slug = character.get("model") if isinstance(character, Mapping) else None
    if not isinstance(slug, str) or not slug:
        slug = metadata.get("requestedModel") or metadata.get("variantSlug") or ""
        slug = slug if isinstance(slug, str) else ""
    if not slug:
        return ""
    return reverse_map.get(slug, slug)


def convert_to_kagi(
    export: Mapping[str, Any],
    *,
    title: str | None = None,
    model_map: Mapping[str, str] | None = None,
    exported_at: datetime | None = None,
    warn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Convert an OpenRouter ``orpg.3.0`` export back into a Kagi export.

    Only the deepest branch of the message tree survives, because a Kagi
    conversation has no branches; ``model_map`` is inverted so slugs map back to
    the Kagi names they were converted from.
    """
    if not isinstance(export, Mapping):
        raise ConversionError("OpenRouter export must be a JSON object")
    raw_messages = export.get("messages")
    if not isinstance(raw_messages, Mapping) or not raw_messages:
        raise ConversionError(
            'OpenRouter export must contain a non-empty "messages" object'
        )
    messages = {
        message_id: entry
        for message_id, entry in raw_messages.items()
        if isinstance(entry, Mapping)
    }
    characters = export.get("characters")
    characters = characters if isinstance(characters, Mapping) else {}
    raw_items = export.get("items")
    items = raw_items if isinstance(raw_items, Mapping) else {}
    reverse_map = {slug: name for name, slug in dict(model_map or {}).items()}

    chain = _conversation_chain(messages, items)
    now = exported_at or datetime.now(timezone.utc)
    last_timestamp: datetime | None = None
    out_messages: list[dict[str, Any]] = []

    for entry in chain:
        moment = parse_timestamp(entry.get("createdAt"))
        if moment is None:
            moment = (
                last_timestamp + timedelta(seconds=1)
                if last_timestamp
                else parse_timestamp(export.get("exportedAt"))
            )
        timestamp = moment or now
        last_timestamp = timestamp

        entry_items = _message_items(entry, items)
        role = entry.get("type")
        role = role if role in _MESSAGE_TYPES else "user"
        is_assistant = role == "assistant"
        text = _parts_text(
            entry_items,
            "message",
            {"output_text"} if is_assistant else _TEXT_PART_TYPES,
        ) or (_refusal_text(entry_items) if is_assistant else "")
        message: dict[str, Any] = {
            "role": role,
            "content": text,
        }
        if is_assistant:
            metadata = entry.get("metadata")
            metadata = metadata if isinstance(metadata, Mapping) else {}
            message["model_name"] = _kagi_model_name(entry, characters, reverse_map)
            character = characters.get(entry.get("characterId"))
            model_info = (
                character.get("modelInfo") if isinstance(character, Mapping) else None
            )
            version = metadata.get("kagiModelVersion")
            if not (isinstance(version, str) and version) and isinstance(
                model_info, Mapping
            ):
                version = model_info.get("permaslug")
            if isinstance(version, str) and version:
                message["model_version"] = version
            speed = metadata.get("tokensPerSecond")
            if _is_number(speed):
                message["tokens_per_second"] = speed
            tokens = metadata.get("tokensCount")
            if _is_int(tokens):
                message["tokens"] = tokens
            cost = metadata.get("cost")
            if isinstance(cost, str):
                try:
                    cost = float(cost)
                except ValueError:
                    cost = None
            if _is_number(cost):
                message["cost_usd"] = cost
            duration = metadata.get("duration")
            if _is_number(duration):
                message["duration_ms"] = duration
            reasoning = _parts_text(
                entry_items, "reasoning", {"reasoning_text", "summary_text"}
            )
            if reasoning:
                message["reasoning"] = reasoning
        message["created_at"] = format_kagi_timestamp(timestamp)
        if is_assistant:
            message["references"] = _items_to_references(entry_items)
        out_messages.append(message)

    conversation = export.get("conversation")
    conversation = conversation if isinstance(conversation, Mapping) else {}
    conversation_title = (
        title
        or conversation.get("title")
        or export.get("title")
        or "OpenRouter chat"
    )
    model_name = ""
    for message in out_messages:
        if message["role"] == "assistant" and message.get("model_name"):
            model_name = message["model_name"]
    if not model_name:
        model_name = conversation.get("model_name") or ""
        if not isinstance(model_name, str):
            model_name = ""
        else:
            model_name = reverse_map.get(model_name, model_name)
    if warn and not model_name:
        warn("no assistant message with a model; conversation.model_name is empty")

    return {
        "version": 1,
        "exported_at": format_kagi_timestamp(now),
        "conversation": {
            "title": conversation_title,
            "model_name": model_name,
            "is_saved": False,
            "is_shared": False,
            "created_at": out_messages[0]["created_at"],
        },
        "messages": out_messages,
    }


def validate_kagi_export(export: Mapping[str, Any]) -> list[str]:
    """Check that an object still looks like a Kagi conversation export."""
    problems: list[str] = []
    if not isinstance(export, Mapping):
        return ["export must be a JSON object"]
    if "version" not in export:
        problems.append('missing "version"')
    conversation = export.get("conversation")
    if not isinstance(conversation, Mapping):
        problems.append('missing "conversation" object')
    else:
        if not isinstance(conversation.get("title"), str):
            problems.append("conversation.title must be a string")
        if not isinstance(conversation.get("model_name"), str):
            problems.append("conversation.model_name must be a string")
    messages = export.get("messages")
    if not isinstance(messages, list) or not messages:
        problems.append('"messages" must be a non-empty array')
        return problems
    for index, message in enumerate(messages):
        where = f"messages[{index}]"
        if not isinstance(message, Mapping):
            problems.append(f"{where} must be an object")
            continue
        role = message.get("role")
        if role not in _MESSAGE_TYPES:
            problems.append(f'{where}.role must be one of {sorted(_MESSAGE_TYPES)}')
        content = message.get("content")
        if not isinstance(content, (str, list)):
            problems.append(f"{where}.content must be a string or a list of parts")
        if parse_timestamp(message.get("created_at")) is None:
            problems.append(f"{where}.created_at is not an ISO timestamp")
        if role == "assistant":
            if not isinstance(message.get("model_name"), str) or not message.get(
                "model_name"
            ):
                problems.append(f"{where}.model_name must be a non-empty string")
            references = message.get("references")
            if references is not None:
                if not isinstance(references, list):
                    problems.append(f"{where}.references must be an array")
                else:
                    for ref_index, reference in enumerate(references):
                        url = (
                            reference.get("url")
                            if isinstance(reference, Mapping)
                            else None
                        )
                        if not isinstance(url, str) or not url:
                            problems.append(
                                f"{where}.references[{ref_index}].url must be a "
                                "non-empty string"
                            )
    return problems


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #


def validate_export(export: Mapping[str, Any]) -> list[str]:
    """Check an export against the constraints OpenRouter's importer enforces.

    OpenRouter parses uploads with a schema that requires specific keys and
    literal values (``url_citation.title``, ``start_index``/``end_index``, message
    item roles, and so on). One invalid entry rejects the whole upload, so every
    check here mirrors a rule from that schema.
    """
    problems: list[str] = []

    if export.get("version") != TARGET_VERSION:
        problems.append(f'version should be "{TARGET_VERSION}"')
    if "title" in export and not isinstance(export["title"], str):
        problems.append('"title" must be a string')
    for key in ("characters", "messages", "items"):
        if not isinstance(export.get(key), dict):
            problems.append(f'"{key}" must be an object')
    for key in ("artifacts", "artifactFiles", "artifactVersions", "artifactFileContents"):
        if key in export and not isinstance(export[key], dict):
            problems.append(f'"{key}" must be an object')
    if problems:
        return problems

    characters = export["characters"]
    messages = export["messages"]
    items = export["items"]

    for key, character in characters.items():
        where = f"character {key}"
        if not isinstance(character, dict):
            problems.append(f"{where}: must be an object")
            continue
        if character.get("id") != key:
            problems.append(f"{where}: id does not match key")
        for field in ("createdAt", "updatedAt"):
            if not isinstance(character.get(field), (str, int, float)):
                problems.append(f"{where}: {field} must be a string")
        if not isinstance(character.get("model", ""), str):
            problems.append(f"{where}: model must be a string")
        sampling = character.get("samplingParameters")
        if sampling is not None:
            if not isinstance(sampling, dict):
                problems.append(f"{where}: samplingParameters must be an object")
            else:
                for name, value in sampling.items():
                    if not _is_number(value):
                        problems.append(
                            f"{where}: samplingParameters.{name} must be a number"
                        )
        reasoning = character.get("reasoning")
        if reasoning is not None:
            if not isinstance(reasoning, dict):
                problems.append(f"{where}: reasoning must be an object")
            elif "enabled" in reasoning and not isinstance(reasoning["enabled"], bool):
                problems.append(f"{where}: reasoning.enabled must be a boolean")

    item_owner: dict[str, str] = {}
    for key, item in items.items():
        where = f"item {key}"
        if not isinstance(item, dict):
            problems.append(f"{where}: must be an object")
            continue
        if item.get("id") != key:
            problems.append(f"{where}: id does not match key")
        if not isinstance(item.get("messageId"), str):
            problems.append(f"{where}: messageId must be a string")
        elif item["messageId"] not in messages:
            problems.append(f"{where}: unknown messageId {item['messageId']!r}")
        else:
            item_owner[key] = item["messageId"]
        data = item.get("data")
        if not isinstance(data, dict):
            problems.append(f"{where}: data must be an object")
            continue
        problems.extend(_validate_item_data(where, data))

    for key, message in messages.items():
        where = f"message {key}"
        if not isinstance(message, dict):
            problems.append(f"{where}: must be an object")
            continue
        if message.get("id") != key:
            problems.append(f"{where}: id does not match key")
        message_type = message.get("type")
        if message_type not in _MESSAGE_TYPES:
            problems.append(f"{where}: unknown type {message_type!r}")
        for field in ("createdAt", "updatedAt"):
            if not isinstance(message.get(field), (str, int, float)):
                problems.append(f"{where}: {field} must be a string")
        character_id = message.get("characterId")
        if not isinstance(character_id, str):
            problems.append(f"{where}: characterId must be a string")
        elif character_id not in _SPECIAL_CHARACTERS and character_id not in characters:
            problems.append(f"{where}: unknown characterId {character_id!r}")
        elif character_id == "SYSTEM" and message_type != "system":
            problems.append(f'{where}: SYSTEM character requires type "system"')
        elif character_id == "USER" and message_type != "user":
            problems.append(f'{where}: USER character requires type "user"')
        parent = message.get("parentMessageId")
        if parent is not None and parent not in messages:
            problems.append(f"{where}: unknown parentMessageId {parent!r}")
        if message.get("context") not in _CONTEXTS:
            problems.append(f"{where}: context must be one of {sorted(_CONTEXTS)}")
        if message.get("contentType") not in _CONTENT_TYPES:
            problems.append(
                f"{where}: contentType must be one of {sorted(_CONTENT_TYPES)}"
            )
        metadata = message.get("metadata")
        if metadata is not None:
            if not isinstance(metadata, dict):
                problems.append(f"{where}: metadata must be an object")
            elif "cost" in metadata and not isinstance(metadata["cost"], str):
                problems.append(f"{where}: metadata.cost must be a string")

        references = message.get("items")
        if not isinstance(references, list) or not references:
            problems.append(f"{where}: items must be a non-empty array")
            continue
        for reference in references:
            if not isinstance(reference, dict) or not isinstance(
                reference.get("id"), str
            ):
                problems.append(f"{where}: item reference must have a string id")
                continue
            item_id = reference["id"]
            if item_id not in items:
                problems.append(f"{where}: unknown item {item_id!r}")
            elif item_owner.get(item_id) != key:
                problems.append(f"{where}: item {item_id!r} belongs to another message")
            for field in ("outputIndex", "sequenceIndex"):
                if field in reference and not _is_int(reference[field]):
                    problems.append(f"{where}: {field} must be an integer")

    referenced = {
        reference["id"]
        for message in messages.values()
        if isinstance(message, dict)
        for reference in message.get("items") or []
        if isinstance(reference, dict) and isinstance(reference.get("id"), str)
    }
    for item_id in items:
        if item_id not in referenced:
            problems.append(
                f"item {item_id}: not referenced by its message, so it is not rendered"
            )

    return problems


def _validate_item_data(where: str, data: Mapping[str, Any]) -> list[str]:
    problems: list[str] = []
    item_type = data.get("type")

    if item_type == "message":
        role = data.get("role")
        content = data.get("content")
        if role == "assistant":
            if "id" in data and not isinstance(data["id"], str):
                problems.append(f"{where}: assistant message item id must be a string")
            if "status" in data and data["status"] not in _STATUSES:
                problems.append(f"{where}: unknown status {data['status']!r}")
            if not isinstance(content, list):
                return problems + [f"{where}: assistant content must be an array"]
            for part in content:
                if not isinstance(part, dict):
                    problems.append(f"{where}: content part must be an object")
                elif part.get("type") == "output_text":
                    problems.extend(_validate_output_text(where, part))
                elif part.get("type") == "refusal":
                    if not isinstance(part.get("refusal"), str):
                        problems.append(f"{where}: refusal text must be a string")
                else:
                    problems.append(
                        f"{where}: unsupported assistant content {part.get('type')!r}"
                    )
        else:
            if role not in _INPUT_ROLES:
                problems.append(f"{where}: input message role {role!r} is not allowed")
            if isinstance(content, str) or content is None:
                pass
            elif isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        problems.append(f"{where}: content part must be an object")
                    elif part.get("type") == "input_text":
                        if not isinstance(part.get("text"), str):
                            problems.append(f"{where}: input_text needs a string text")
                    elif part.get("type") not in {"input_image", "input_file"}:
                        problems.append(
                            f"{where}: unsupported input content {part.get('type')!r}"
                        )
            else:
                problems.append(f"{where}: content must be an array or string")
    elif item_type == "reasoning":
        if "id" in data and not isinstance(data["id"], str):
            problems.append(f"{where}: reasoning item id must be a string")
        if "status" in data and data["status"] not in _STATUSES:
            problems.append(f"{where}: unknown status {data['status']!r}")
        summary = data.get("summary")
        if not isinstance(summary, list):
            problems.append(f"{where}: reasoning summary must be an array")
        else:
            for part in summary:
                if not isinstance(part, dict) or part.get("type") != "summary_text":
                    problems.append(f"{where}: summary parts must be summary_text")
                elif not isinstance(part.get("text"), str):
                    problems.append(f"{where}: summary_text needs a string text")
        content = data.get("content")
        if content is not None:
            if not isinstance(content, list):
                problems.append(f"{where}: reasoning content must be an array")
            else:
                for part in content:
                    if not isinstance(part, dict) or part.get("type") != "reasoning_text":
                        problems.append(f"{where}: content parts must be reasoning_text")
        if "encrypted_content" in data and not (
            data["encrypted_content"] is None
            or isinstance(data["encrypted_content"], str)
        ):
            problems.append(f"{where}: encrypted_content must be a string or null")

    return problems


def _validate_output_text(where: str, part: Mapping[str, Any]) -> list[str]:
    problems: list[str] = []
    if not isinstance(part.get("text"), str):
        problems.append(f"{where}: output_text needs a string text")
    annotations = part.get("annotations")
    if annotations is None:
        return problems
    if not isinstance(annotations, list):
        return problems + [f"{where}: annotations must be an array"]
    for annotation in annotations:
        if not isinstance(annotation, dict):
            problems.append(f"{where}: annotation must be an object")
        elif annotation.get("type") == "url_citation":
            for field in ("url", "title"):
                if not isinstance(annotation.get(field), str):
                    problems.append(f"{where}: url_citation.{field} must be a string")
            for field in ("start_index", "end_index"):
                if not _is_int(annotation.get(field)):
                    problems.append(f"{where}: url_citation.{field} must be an integer")
        elif annotation.get("type") == "file_citation":
            for field in ("file_id", "filename"):
                if not isinstance(annotation.get(field), str):
                    problems.append(f"{where}: file_citation.{field} must be a string")
            if not _is_int(annotation.get("index")):
                problems.append(f"{where}: file_citation.index must be an integer")
        elif annotation.get("type") == "file_path":
            if not isinstance(annotation.get("file_id"), str):
                problems.append(f"{where}: file_path.file_id must be a string")
            if not _is_int(annotation.get("index")):
                problems.append(f"{where}: file_path.index must be an integer")
        else:
            problems.append(
                f"{where}: unsupported annotation {annotation.get('type')!r}"
            )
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


def _is_kagi_export(data: Any) -> bool:
    return (
        isinstance(data, Mapping)
        and isinstance(data.get("messages"), list)
        and isinstance(data.get("conversation"), Mapping)
    )


def _default_output(input_path: str, suffix: str) -> str:
    source = Path(input_path)
    return str(source.with_name(f"{source.stem}{suffix}.json"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kagi_to_openrouter.py",
        description=(
            "Convert a Kagi conversation export into an OpenRouter chat export "
            f"({TARGET_VERSION}), or back with --to-kagi."
        ),
        epilog=(
            "examples:\n"
            "  kagi_to_openrouter.py 'Greeting Response.json'\n"
            "  kagi_to_openrouter.py export.json -o chat.json --seed 7\n"
            "  kagi_to_openrouter.py export.json --model-map models.json\n"
            "  kagi_to_openrouter.py --check 'OpenRouter Chat.json'\n"
            "  kagi_to_openrouter.py export.json --model-catalog models.json\n"
            "  kagi_to_openrouter.py --to-kagi 'OpenRouter Chat.json'\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "input", help='Kagi export file, or an OpenRouter one with --to-kagi ("-" reads stdin)'
    )
    parser.add_argument(
        "--to-kagi",
        action="store_true",
        help="read an OpenRouter export and write a Kagi conversation "
        "(model catalog options are ignored; --model-map is inverted)",
    )
    parser.add_argument(
        "-o",
        "--output",
        help='output file ("-" writes stdout; default: "<input>-openrouter.json", '
        'or "<input>-kagi.json" with --to-kagi)', 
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
        "--model-catalog",
        metavar="FILE",
        help="JSON model list to resolve names against instead of downloading "
        f"{CATALOG_URL}",
    )
    parser.add_argument(
        "--no-resolve-models",
        action="store_true",
        help="keep Kagi model names as-is instead of resolving them against the "
        "OpenRouter catalog",
    )
    parser.add_argument(
        "--fallback-model",
        metavar="SLUG",
        default=FALLBACK_MODEL_SLUG,
        help="model used when a Kagi name cannot be resolved (default: "
        f"{FALLBACK_MODEL_SLUG}); ignored with --no-resolve-models",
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
        help="validate the export and fail if it is inconsistent (an existing "
        f"{TARGET_VERSION} export is validated in place)",
    )
    return parser


def _is_openrouter_export(data: Any) -> bool:
    return (
        isinstance(data, Mapping)
        and data.get("version") == TARGET_VERSION
        and isinstance(data.get("messages"), dict)
    )


def _report_problems(problems: list[str]) -> bool:
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    return bool(problems)


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        source = _read_json(args.input, "input file")
        # --check alone validates an existing export in place; with --to-kagi the
        # input is always converted and it is the result that gets checked.
        if args.check and not args.to_kagi and _is_openrouter_export(source):
            return _report_problems(validate_export(source))
        model_map = _read_json(args.model_map, "model map") if args.model_map else {}
        model_info = _read_json(args.model_info, "model info") if args.model_info else {}
        if not isinstance(model_map, dict):
            raise ConversionError("model map must be a JSON object")
        if not isinstance(model_info, dict):
            raise ConversionError("model info must be a JSON object")

        if args.to_kagi:
            if _is_kagi_export(source):
                raise ConversionError(
                    "input already looks like a Kagi export; drop --to-kagi"
                )
            export = convert_to_kagi(
                source,
                title=args.title,
                model_map=model_map,
                warn=lambda message: print(f"warning: {message}", file=sys.stderr),
            )
        else:
            if _is_openrouter_export(source):
                raise ConversionError(
                    "input looks like an OpenRouter export; add --to-kagi to "
                    "convert it back into a Kagi conversation"
                )
            catalog = None
            if not args.no_resolve_models:
                try:
                    catalog = load_model_catalog(args.model_catalog)
                except ConversionError as exc:
                    if args.model_catalog:
                        raise
                    print(f"warning: {exc}; keeping Kagi model names", file=sys.stderr)

            export = convert_export(
                source,
                title=args.title,
                model_map=model_map,
                model_info=model_info,
                catalog=catalog,
                fallback_model=args.fallback_model,
                keep_model_names=args.no_resolve_models,
                rng=random.Random(args.seed) if args.seed is not None else None,
                warn=lambda message: print(f"warning: {message}", file=sys.stderr),
            )
    except ConversionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.check:
        problems = validate_kagi_export(export) if args.to_kagi else validate_export(export)
        if _report_problems(problems):
            return 1

    rendered = json.dumps(export, indent=args.indent, ensure_ascii=False) + "\n"
    output = args.output or _default_output(
        args.input, "-kagi" if args.to_kagi else "-openrouter"
    )
    if output == "-":
        sys.stdout.write(rendered)
    else:
        Path(output).write_text(rendered, encoding="utf-8")
        print(f"wrote {output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
