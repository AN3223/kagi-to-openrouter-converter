"""Tests for the Kagi -> OpenRouter export converter."""

from __future__ import annotations

import io
import json
import random
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

import kagi_to_openrouter as k2o

HERE = Path(__file__).resolve().parent
SAMPLE = HERE / "Greeting Response.json"
REFERENCE = HERE / "OpenRouter Chat Sat Dec 26 2026.json"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def convert(export: dict, **kwargs) -> dict:
    kwargs.setdefault("rng", random.Random(1234))
    return k2o.convert_export(export, **kwargs)


CATALOG = [
    {
        "id": "deepseek/deepseek-v4.1-flash",
        "canonical_slug": "deepseek/deepseek-v4.1-flash-20260910",
        "name": "DeepSeek: DeepSeek V4.1 Flash",
        "description": "A flash model.",
        "created": 1797250980,
        "context_length": 1048576,
        "hugging_face_id": "deepseek-ai/DeepSeek-V4.1-Flash",
        "knowledge_cutoff": None,
        "default_parameters": {},
        "architecture": {
            "input_modalities": ["text", "image"],
            "output_modalities": ["text"],
            "instruct_type": None,
        },
        "supported_parameters": ["temperature", "reasoning"],
        "reasoning": {"default_enabled": True},
    },
    {
        "id": "deepseek/deepseek-v4.1-flash-1214",
        "canonical_slug": "deepseek/deepseek-v4.1-flash-20261214",
        "name": "DeepSeek: DeepSeek V4.1 Flash 1214",
        "created": 1797250980,
        "context_length": 1048576,
        "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
        "supported_parameters": ["temperature"],
    },
    {
        "id": "deepseek/deepseek-v4.1-flash:batch",
        "name": "DeepSeek: DeepSeek V4.1 Flash (batch)",
        "created": 1797250980,
        "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
        "supported_parameters": [],
    },
    {
        "id": "openrouter/auto",
        "canonical_slug": "openrouter/auto",
        "name": "Auto Router",
        "created": 1699401600,
        "context_length": 2000000,
        "architecture": {
            "input_modalities": ["text", "image"],
            "output_modalities": ["text"],
        },
        "supported_parameters": [],
    },
]


def messages_in_order(export: dict) -> list[dict]:
    chain = [next(m for m in export["messages"].values() if "parentMessageId" not in m)]
    while True:
        children = [
            m
            for m in export["messages"].values()
            if m.get("parentMessageId") == chain[-1]["id"]
        ]
        if not children:
            return chain
        chain.append(children[0])


def item_data(export: dict, message: dict) -> list[dict]:
    return [export["items"][ref["id"]]["data"] for ref in message["items"]]


class ConvertSampleTest(unittest.TestCase):
    def setUp(self) -> None:
        self.export = convert(load(SAMPLE))

    def test_top_level_shape(self) -> None:
        self.assertEqual(self.export["version"], "orpg.3.0")
        self.assertEqual(self.export["title"], "Greeting Response")
        self.assertEqual(
            set(self.export),
            {
                "version",
                "title",
                "characters",
                "messages",
                "items",
                "artifacts",
                "artifactFiles",
                "artifactVersions",
                "artifactFileContents",
            },
        )
        for key in ("artifacts", "artifactFiles", "artifactVersions", "artifactFileContents"):
            self.assertEqual(self.export[key], {})

    def test_validates(self) -> None:
        self.assertEqual(k2o.validate_export(self.export), [])

    def test_single_character_for_model(self) -> None:
        self.assertEqual(len(self.export["characters"]), 1)
        (character,) = self.export["characters"].values()
        self.assertEqual(character["model"], "deepseek-v4-1-flash")
        self.assertEqual(character["modelInfo"]["slug"], "deepseek-v4-1-flash")
        self.assertFalse(character["reasoning"]["enabled"])
        self.assertEqual(character["samplingParameters"], {})
        self.assertFalse(character["isRemoved"])

    def test_message_chain_and_content(self) -> None:
        chain = messages_in_order(self.export)
        self.assertEqual([m["type"] for m in chain], ["user", "assistant"])
        self.assertEqual(chain[0]["characterId"], "USER")
        self.assertIn(chain[1]["characterId"], self.export["characters"])

        user_item = item_data(self.export, chain[0])[0]
        self.assertEqual(user_item["role"], "user")
        self.assertEqual(user_item["content"], [{"type": "input_text", "text": 'Respond "Hi"'}])

        assistant_item = item_data(self.export, chain[1])[0]
        self.assertEqual(assistant_item["role"], "assistant")
        self.assertEqual(assistant_item["status"], "completed")
        self.assertEqual(assistant_item["content"][0]["text"], "Hi")
        self.assertEqual(assistant_item["content"][0]["annotations"], [])

    def test_kagi_metrics_use_native_metadata_fields(self) -> None:
        chain = messages_in_order(self.export)
        metadata = chain[1]["metadata"]
        self.assertEqual(metadata["tokensCount"], 5516)
        self.assertEqual(metadata["cost"], "0.000558")
        self.assertEqual(metadata["tokensPerSecond"], 12.43)
        self.assertEqual(metadata["duration"], 1168)
        self.assertEqual(metadata["kagiModelName"], "deepseek-v4-1-flash")
        self.assertEqual(
            metadata["kagiModelVersion"],
            "accounts/fireworks/models/deepseek-v4p1-flash-1214",
        )
        self.assertNotIn("kagi", metadata)
        self.assertEqual(metadata["requestedModel"], "deepseek-v4-1-flash")
        self.assertNotIn("metadata", chain[0])

    def test_timestamps_use_openrouter_format(self) -> None:
        for message in self.export["messages"].values():
            self.assertRegex(message["createdAt"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")
        chain = messages_in_order(self.export)
        self.assertEqual(chain[0]["createdAt"], "2026-12-26T20:08:18.739Z")

    def test_ids_are_unique_and_referenced(self) -> None:
        all_ids = (
            list(self.export["characters"])
            + list(self.export["messages"])
            + list(self.export["items"])
        )
        self.assertEqual(len(all_ids), len(set(all_ids)))

    def test_shape_matches_reference_export(self) -> None:
        reference = load(REFERENCE)
        self.assertEqual(set(self.export), set(reference))

        (character,) = self.export["characters"].values()
        ref_character = next(iter(reference["characters"].values()))
        self.assertEqual(set(character), set(ref_character))
        self.assertEqual(set(character["modelInfo"]), set(ref_character["modelInfo"]))

        for message in self.export["messages"].values():
            ref_type = message["type"]
            ref_message = next(
                m for m in reference["messages"].values() if m["type"] == ref_type
            )
            self.assertEqual(set(message), set(ref_message), ref_type)

        for item in self.export["items"].values():
            candidates = [
                i
                for i in reference["items"].values()
                if i["data"].get("role") == item["data"].get("role")
                and ("id" in i["data"]) == ("id" in item["data"])
            ]
            self.assertTrue(candidates)
            ref_item = candidates[0]
            self.assertEqual(set(item), set(ref_item))
            self.assertEqual(set(item["data"]), set(ref_item["data"]))


class ConversionBehaviourTest(unittest.TestCase):
    def build_export(self) -> dict:
        return {
            "version": 1,
            "exported_at": "2026-01-01T00:00:00.000Z",
            "conversation": {"title": "Multi model", "model_name": "kagi-fast"},
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": [{"type": "text", "text": "Hello"}, {"type": "text", "text": "there"}]},
                {
                    "role": "assistant",
                    "content": "Hi there",
                    "model_name": "kagi-fast",
                    "reasoning": "Thinking about greetings",
                    "references": [
                        {"title": "Example", "url": "https://example.com"},
                        "https://kagi.com",
                        {"title": "no url"},
                    ],
                    "tokens": 12,
                    "created_at": "2026-01-01T00:00:02.000000",
                },
                {"role": "user", "content": "And again", "created_at": "2026-01-01T00:00:03Z"},
                {
                    "role": "assistant",
                    "content": "Sure",
                    "model_name": "kagi-slow",
                    "created_at": "2026-01-01T00:00:04.500000+01:00",
                },
            ],
        }

    def test_multi_model_and_turns(self) -> None:
        export = convert(self.build_export())
        self.assertEqual(k2o.validate_export(export), [])
        self.assertEqual(len(export["characters"]), 2)
        models = sorted(c["model"] for c in export["characters"].values())
        self.assertEqual(models, ["kagi-fast", "kagi-slow"])

        chain = messages_in_order(export)
        self.assertEqual(len(chain), 5)
        self.assertEqual(
            [m["type"] for m in chain],
            ["system", "user", "assistant", "user", "assistant"],
        )
        self.assertEqual(chain[0]["characterId"], "SYSTEM")
        self.assertEqual(item_data(export, chain[0])[0]["role"], "system")
        for parent, child in zip(chain, chain[1:]):
            self.assertEqual(child["parentMessageId"], parent["id"])

    def test_reasoning_item_is_referenced_with_plaintext(self) -> None:
        export = convert(self.build_export())
        chain = messages_in_order(export)
        assistant = chain[2]

        reasoning_items = [
            item
            for item in export["items"].values()
            if item["data"]["type"] == "reasoning"
        ]
        self.assertEqual(len(reasoning_items), 1)
        reasoning = reasoning_items[0]
        self.assertEqual(reasoning["messageId"], assistant["id"])
        self.assertEqual(
            reasoning["data"]["summary"],
            [{"type": "summary_text", "text": "Thinking about greetings"}],
        )
        self.assertEqual(
            reasoning["data"]["content"],
            [{"type": "reasoning_text", "text": "Thinking about greetings"}],
        )
        self.assertEqual(
            assistant["items"],
            [
                {
                    "id": item_data(export, assistant)[0]["id"],
                    "type": "message",
                    "outputIndex": 0,
                    "sequenceIndex": 0,
                },
                {
                    "id": reasoning["id"],
                    "type": "reasoning",
                    "outputIndex": 1,
                    "sequenceIndex": 1,
                },
            ],
        )

        fast_character = next(
            c for c in export["characters"].values() if c["model"] == "kagi-fast"
        )
        self.assertTrue(fast_character["reasoning"]["enabled"])

    def test_annotations_satisfy_url_citation_schema(self) -> None:
        export = convert(self.build_export())
        chain = messages_in_order(export)
        text = item_data(export, chain[2])[0]["content"][0]["text"]
        annotations = item_data(export, chain[2])[0]["content"][0]["annotations"]
        self.assertEqual(
            annotations,
            [
                {
                    "type": "url_citation",
                    "url": "https://example.com",
                    "title": "Example",
                    "start_index": 0,
                    "end_index": len(text),
                },
                {
                    "type": "url_citation",
                    "url": "https://kagi.com",
                    "title": "https://kagi.com",
                    "start_index": 0,
                    "end_index": len(text),
                },
            ],
        )
        self.assertEqual(k2o.validate_export(export), [])

    def test_reference_offsets_are_kept_and_clamped(self) -> None:
        export = convert(
            {
                "messages": [
                    {"role": "user", "content": "hi"},
                    {
                        "role": "assistant",
                        "content": "abcdef",
                        "model_name": "m",
                        "references": [
                            {"url": "https://a.test", "start_index": 2, "end_index": 4},
                            {"url": "https://b.test", "start_index": 3, "end_index": 999},
                        ],
                    },
                ]
            }
        )
        annotations = item_data(export, messages_in_order(export)[1])[0]["content"][0][
            "annotations"
        ]
        self.assertEqual(
            [(a["start_index"], a["end_index"]) for a in annotations], [(2, 4), (3, 6)]
        )

    def test_unknown_input_role_becomes_user(self) -> None:
        export = convert(
            {
                "messages": [
                    {"role": "tool", "content": "tool output"},
                    {"role": "assistant", "content": "ok", "model_name": "m"},
                ]
            }
        )
        chain = messages_in_order(export)
        self.assertEqual(chain[0]["type"], "user")
        self.assertEqual(item_data(export, chain[0])[0]["role"], "user")
        self.assertEqual(k2o.validate_export(export), [])

    def test_content_parts_are_joined(self) -> None:
        export = convert(self.build_export())
        chain = messages_in_order(export)
        self.assertEqual(
            item_data(export, chain[1])[0]["content"],
            [{"type": "input_text", "text": "Hello\nthere"}],
        )

    def test_naive_timestamps_are_utc(self) -> None:
        export = convert(self.build_export())
        chain = messages_in_order(export)
        self.assertEqual(chain[2]["createdAt"], "2026-01-01T00:00:02.000Z")
        self.assertEqual(chain[4]["createdAt"], "2025-12-31T23:00:04.500Z")

    def test_falls_back_to_conversation_model(self) -> None:
        export = convert(
            {
                "conversation": {"model_name": "fallback-model"},
                "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}],
            }
        )
        (character,) = export["characters"].values()
        self.assertEqual(character["model"], "fallback-model")
        self.assertEqual(export["title"], "Kagi conversation")

    def test_model_map_and_model_info_overrides(self) -> None:
        export = convert(
            self.build_export(),
            title="Custom title",
            model_map={"kagi-fast": "deepseek/deepseek-v3.2"},
            model_info={
                "deepseek/deepseek-v3.2": {
                    "name": "DeepSeek: DeepSeek V3.2",
                    "context_length": 163840,
                    "default_parameters": {"temperature": 1, "top_p": 0.95, "top_k": None},
                },
                "kagi-slow": {"context_length": 32000},
            },
        )
        self.assertEqual(export["title"], "Custom title")
        characters = {c["model"]: c for c in export["characters"].values()}
        self.assertEqual(
            set(characters), {"deepseek/deepseek-v3.2", "kagi-slow"}
        )
        fast = characters["deepseek/deepseek-v3.2"]
        self.assertEqual(fast["modelInfo"]["name"], "DeepSeek: DeepSeek V3.2")
        self.assertEqual(fast["modelInfo"]["context_length"], 163840)
        self.assertEqual(fast["samplingParameters"], {"temperature": 1, "top_p": 0.95})
        self.assertEqual(characters["kagi-slow"]["samplingParameters"], {})
        self.assertEqual(characters["kagi-slow"]["modelInfo"]["context_length"], 32000)

        chain = messages_in_order(export)
        self.assertEqual(chain[2]["metadata"]["requestedModel"], "deepseek/deepseek-v3.2")
        self.assertEqual(chain[2]["metadata"]["kagiModelName"], "kagi-fast")

    def test_seeded_conversion_is_deterministic(self) -> None:
        first = convert(self.build_export(), rng=random.Random(7))
        second = convert(self.build_export(), rng=random.Random(7))
        third = convert(self.build_export(), rng=random.Random(8))
        self.assertEqual(first, second)
        self.assertNotEqual(list(first["messages"]), list(third["messages"]))

    def test_rejects_invalid_exports(self) -> None:
        with self.assertRaises(k2o.ConversionError):
            k2o.convert_export([])
        with self.assertRaises(k2o.ConversionError):
            k2o.convert_export({"messages": []})
        with self.assertRaises(k2o.ConversionError):
            k2o.convert_export({"messages": [{"content": "no role"}]})
        with self.assertRaises(k2o.ConversionError):
            k2o.convert_export({"messages": [{"role": "user", "content": 42}]})
        with self.assertRaises(k2o.ConversionError):
            k2o.convert_export({"messages": [{"role": "assistant", "content": "hi"}]})


class ValidationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.export = convert(load(SAMPLE))

    def test_detects_unknown_character(self) -> None:
        message = next(m for m in self.export["messages"].values() if m["type"] == "assistant")
        message["characterId"] = "char-missing"
        self.assertTrue(any("unknown characterId" in p for p in k2o.validate_export(self.export)))

    def test_detects_unknown_parent_and_item(self) -> None:
        message = next(m for m in self.export["messages"].values() if m["type"] == "user")
        message["parentMessageId"] = "msg-missing"
        message["items"][0]["id"] = "item-missing"
        problems = k2o.validate_export(self.export)
        self.assertTrue(any("unknown parentMessageId" in p for p in problems))
        self.assertTrue(any("unknown item" in p for p in problems))

    def test_detects_bad_version(self) -> None:
        self.export["version"] = "orpg.2.0"
        self.assertTrue(any("version" in p for p in k2o.validate_export(self.export)))

    def test_detects_incomplete_url_citation(self) -> None:
        assistant = next(
            m for m in self.export["messages"].values() if m["type"] == "assistant"
        )
        part = self.export["items"][assistant["items"][0]["id"]]["data"]["content"][0]
        part["annotations"] = [{"type": "url_citation", "url": "https://example.com"}]
        problems = k2o.validate_export(self.export)
        self.assertTrue(any("url_citation.title must be a string" in p for p in problems))
        self.assertTrue(any("start_index must be an integer" in p for p in problems))
        self.assertTrue(any("end_index must be an integer" in p for p in problems))

    def test_detects_unreferenced_item(self) -> None:
        assistant = next(
            m for m in self.export["messages"].values() if m["type"] == "assistant"
        )
        assistant["items"] = []
        problems = k2o.validate_export(self.export)
        self.assertTrue(any("items must be a non-empty array" in p for p in problems))
        self.assertTrue(any("not referenced by its message" in p for p in problems))

    def test_detects_wrong_character_for_message_type(self) -> None:
        assistant = next(
            m for m in self.export["messages"].values() if m["type"] == "assistant"
        )
        assistant["characterId"] = "USER"
        self.assertTrue(
            any("USER character requires type" in p for p in k2o.validate_export(self.export))
        )

    def test_detects_reasoning_without_summary(self) -> None:
        export = convert(
            {
                "messages": [
                    {"role": "user", "content": "hi"},
                    {
                        "role": "assistant",
                        "content": "yo",
                        "model_name": "m",
                        "reasoning": "pondering",
                    },
                ]
            }
        )
        reasoning = next(
            item for item in export["items"].values() if item["data"]["type"] == "reasoning"
        )
        del reasoning["data"]["summary"]
        self.assertTrue(
            any("summary must be an array" in p for p in k2o.validate_export(export))
        )


class CliTest(unittest.TestCase):
    def run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = k2o.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_writes_default_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "Greeting Response.json"
            source.write_text(SAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
            code, _, err = self.run_cli([str(source), "--check", "--seed", "3"])
            self.assertEqual(code, 0, err)
            target = Path(tmp) / "Greeting Response-openrouter.json"
            self.assertTrue(target.exists())
            self.assertEqual(load(target)["version"], "orpg.3.0")

    def test_stdout_output(self) -> None:
        code, out, _ = self.run_cli([str(SAMPLE), "-o", "-", "--seed", "3"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["title"], "Greeting Response")

    def test_reports_invalid_input(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "bad.json"
            source.write_text("{}", encoding="utf-8")
            code, _, err = self.run_cli([str(source)])
            self.assertEqual(code, 2)
            self.assertIn("messages", err)

    def test_reports_bad_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "broken.json"
            source.write_text("{not json", encoding="utf-8")
            code, _, err = self.run_cli([str(source)])
            self.assertEqual(code, 2)
            self.assertIn("not valid JSON", err)

    def test_check_validates_existing_openrouter_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            export = convert(load(SAMPLE), rng=random.Random(1))
            path = Path(tmp) / "chat.json"
            path.write_text(json.dumps(export), encoding="utf-8")

            code, _, err = self.run_cli([str(path), "--check"])
            self.assertEqual(code, 0, err)

            assistant = next(
                m for m in export["messages"].values() if m["type"] == "assistant"
            )
            export["items"][assistant["items"][0]["id"]]["data"]["content"][0][
                "annotations"
            ] = [{"type": "url_citation", "url": "https://example.com"}]
            path.write_text(json.dumps(export), encoding="utf-8")

            code, _, err = self.run_cli([str(path), "--check"])
            self.assertEqual(code, 1)
            self.assertIn("url_citation.title", err)


class ModelResolutionTest(unittest.TestCase):
    def test_punctuation_only_difference_resolves(self) -> None:
        self.assertEqual(
            k2o.resolve_model_slug("deepseek-v4-1-flash", CATALOG),
            "deepseek/deepseek-v4.1-flash",
        )

    def test_version_prefers_the_exact_snapshot(self) -> None:
        self.assertEqual(
            k2o.resolve_model_slug(
                "accounts/fireworks/models/deepseek-v4p1-flash-1214", CATALOG
            ),
            "deepseek/deepseek-v4.1-flash-1214",
        )

    def test_variant_ids_are_not_preferred(self) -> None:
        self.assertEqual(
            k2o.resolve_model_slug("deepseek-v4.1-flash:batch", CATALOG),
            "deepseek/deepseek-v4.1-flash:batch",
        )

    def test_unrelated_names_stay_unresolved(self) -> None:
        self.assertIsNone(k2o.resolve_model_slug("kagi-fast", CATALOG))

    def test_resolution_uses_model_version_first(self) -> None:
        export = convert(
            {
                "messages": [
                    {
                        "role": "assistant",
                        "content": "hi",
                        "model_name": "deepseek-v4-1-flash",
                        "model_version": "accounts/fireworks/models/"
                        "deepseek-v4p1-flash-1214",
                    }
                ]
            },
            catalog=CATALOG,
        )
        character = next(iter(export["characters"].values()))
        self.assertEqual(character["model"], "deepseek/deepseek-v4.1-flash-1214")

    def test_character_model_info_comes_from_catalog(self) -> None:
        export = convert(load(SAMPLE), catalog=CATALOG)
        character = next(iter(export["characters"].values()))
        self.assertEqual(character["model"], "deepseek/deepseek-v4.1-flash-1214")
        info = character["modelInfo"]
        self.assertEqual(info["name"], "DeepSeek: DeepSeek V4.1 Flash 1214")
        self.assertEqual(info["author"], "deepseek")
        self.assertEqual(info["context_length"], 1048576)
        self.assertEqual(info["input_modalities"], ["text"])
        self.assertEqual(info["output_modalities"], ["text"])
        self.assertEqual(
            info["permaslug"], "deepseek/deepseek-v4.1-flash-20261214"
        )
        self.assertEqual(k2o.validate_export(export), [])

    def test_unresolved_model_falls_back_to_a_real_slug(self) -> None:
        warnings: list[str] = []
        export = convert(
            {"messages": [{"role": "assistant", "content": "x", "model_name": "kagi-fast"}]},
            catalog=CATALOG,
            warn=warnings.append,
        )
        character = next(iter(export["characters"].values()))
        self.assertEqual(character["model"], "openrouter/auto")
        self.assertEqual(len(warnings), 1)
        self.assertIn("kagi-fast", warnings[0])

    def test_fallback_ignores_the_conversation_model_name(self) -> None:
        export = convert(
            {
                "conversation": {"model_name": "kagi-fast"},
                "messages": [{"role": "assistant", "content": "x"}],
            },
            catalog=CATALOG,
        )
        character = next(iter(export["characters"].values()))
        self.assertEqual(character["model"], "openrouter/auto")

    def test_keep_model_names_disables_the_fallback(self) -> None:
        export = convert(
            {"messages": [{"role": "assistant", "content": "x", "model_name": "kagi-fast"}]},
            catalog=CATALOG,
            keep_model_names=True,
        )
        character = next(iter(export["characters"].values()))
        self.assertEqual(character["model"], "kagi-fast")

    def test_model_info_overrides_win_over_the_catalog(self) -> None:
        export = convert(
            load(SAMPLE),
            catalog=CATALOG,
            model_info={"deepseek/deepseek-v4.1-flash": {"context_length": 4096}},
        )
        character = next(iter(export["characters"].values()))
        self.assertEqual(character["modelInfo"]["context_length"], 4096)
        self.assertEqual(character["modelInfo"]["author"], "deepseek")


class ReverseConversionTest(unittest.TestCase):
    def openrouter_export(self, **kwargs) -> dict:
        kwargs.setdefault("rng", random.Random(7))
        return convert(load(SAMPLE), **kwargs)

    def test_converts_a_real_openrouter_export(self) -> None:
        # This export holds three retries of one answer; two are failed streams
        # that must not be mistaken for the reply.
        kagi = k2o.convert_to_kagi(load(REFERENCE))
        self.assertEqual(kagi["version"], 1)
        self.assertEqual(kagi["conversation"]["title"], load(REFERENCE)["title"])
        self.assertEqual([m["role"] for m in kagi["messages"]], ["user", "assistant"])
        self.assertEqual(kagi["messages"][0]["content"], 'Just say "Hi" please')
        self.assertEqual(kagi["messages"][1]["content"], "Hi")
        self.assertEqual(
            kagi["messages"][1]["model_name"], "~google/gemini-flash-latest"
        )
        self.assertEqual(kagi["messages"][1]["tokens"], 11)
        self.assertAlmostEqual(kagi["messages"][1]["cost_usd"], 0.001086)
        self.assertEqual(k2o.validate_kagi_export(kagi), [])

    def test_failed_stream_text_is_kept_when_nothing_else_remains(self) -> None:
        export = load(REFERENCE)
        del export["messages"]["msg-1798315765-9XmvqIEKUANKxp7GUPTA"]
        kagi = k2o.convert_to_kagi(export)
        self.assertEqual(len(kagi["messages"]), 2)
        self.assertIn("Failed to stream response", kagi["messages"][1]["content"])

    def test_round_trip_preserves_kagi_fields(self) -> None:
        original = load(SAMPLE)
        back = k2o.convert_to_kagi(self.openrouter_export())
        self.assertEqual(back["conversation"]["title"], original["conversation"]["title"])
        self.assertEqual(
            back["conversation"]["model_name"], original["conversation"]["model_name"]
        )
        self.assertEqual(len(back["messages"]), len(original["messages"]))
        for before, after in zip(original["messages"], back["messages"]):
            for key in (
                "role",
                "content",
                "model_name",
                "model_version",
                "tokens",
                "cost_usd",
                "tokens_per_second",
                "duration_ms",
            ):
                self.assertEqual(after.get(key), before.get(key), key)
            # OpenRouter timestamps stop at milliseconds, so compare to that.
            self.assertEqual(
                after["created_at"][:23], before["created_at"][:23], "created_at"
            )

    def test_keeps_reasoning_and_citations(self) -> None:
        export = self.openrouter_export()
        assistant = next(
            m for m in export["messages"].values() if m["type"] == "assistant"
        )
        reasoning_id = "rs-test"
        export["items"][reasoning_id] = {
            "id": reasoning_id,
            "messageId": assistant["id"],
            "data": {
                "id": reasoning_id,
                "type": "reasoning",
                "status": "completed",
                "content": [{"type": "reasoning_text", "text": "Thinking it over."}],
                "summary": [],
            },
        }
        message_item = next(
            item
            for item in export["items"].values()
            if item["messageId"] == assistant["id"]
            and item["data"]["type"] == "message"
        )
        message_item["data"]["content"][0]["annotations"] = [
            {
                "type": "url_citation",
                "url": "https://example.org/apl",
                "title": "APL",
                "start_index": 2,
                "end_index": 5,
            }
        ]
        assistant["items"] = [
            {"id": reasoning_id, "type": "reasoning", "outputIndex": 0, "sequenceIndex": 0},
            {
                "id": message_item["id"],
                "type": "message",
                "outputIndex": 1,
                "sequenceIndex": 1,
            },
        ]

        kagi = k2o.convert_to_kagi(export)
        reply = kagi["messages"][1]
        self.assertEqual(reply["reasoning"], "Thinking it over.")
        self.assertEqual(
            reply["references"],
            [
                {
                    "title": "APL",
                    "url": "https://example.org/apl",
                    "start_index": 2,
                    "end_index": 5,
                }
            ],
        )

    def test_keeps_the_deepest_branch(self) -> None:
        export = self.openrouter_export()
        assistant = next(
            m for m in export["messages"].values() if m["type"] == "assistant"
        )
        retry = {
            **assistant,
            "id": "msg-retry",
            "createdAt": "2026-12-26T20:08:30.000Z",
            "items": [],
        }
        export["messages"]["msg-retry"] = retry
        follow_up = {
            "id": "msg-follow",
            "parentMessageId": "msg-retry",
            "context": "main-chat",
            "contentType": "text",
            "characterId": "USER",
            "createdAt": "2026-12-26T20:09:00.000Z",
            "updatedAt": "2026-12-26T20:09:00.000Z",
            "isEdited": False,
            "isRetrying": False,
            "isCollapsed": False,
            "type": "user",
            "items": [{"id": "item-follow", "type": "message"}],
        }
        export["messages"]["msg-follow"] = follow_up
        export["items"]["item-follow"] = {
            "id": "item-follow",
            "messageId": "msg-follow",
            "data": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Try again"}],
            },
        }

        kagi = k2o.convert_to_kagi(export)
        self.assertEqual(len(kagi["messages"]), 3)
        self.assertEqual(kagi["messages"][-1]["content"], "Try again")

    def test_missing_timestamps_stay_ordered(self) -> None:
        export = self.openrouter_export()
        for message in export["messages"].values():
            message.pop("createdAt", None)
        kagi = k2o.convert_to_kagi(
            export, exported_at=datetime(2026, 1, 1, tzinfo=timezone.utc)
        )
        first, second = (m["created_at"] for m in kagi["messages"])
        self.assertEqual(first, "2026-01-01T00:00:00.000000")
        self.assertEqual(second, "2026-01-01T00:00:01.000000")

    def test_model_map_is_inverted_for_unrecorded_models(self) -> None:
        export = self.openrouter_export(model_map={"deepseek-v4-1-flash": "vendor/slug"})
        for message in export["messages"].values():
            if isinstance(message.get("metadata"), dict):
                message["metadata"].pop("kagiModelName", None)
        kagi = k2o.convert_to_kagi(
            export, model_map={"deepseek-v4-1-flash": "vendor/slug"}
        )
        self.assertEqual(kagi["messages"][1]["model_name"], "deepseek-v4-1-flash")

    def test_rejects_a_kagi_export_as_input(self) -> None:
        with self.assertRaises(k2o.ConversionError):
            k2o.convert_to_kagi(load(SAMPLE))

    def test_validate_kagi_export_reports_problems(self) -> None:
        problems = k2o.validate_kagi_export(
            {
                "version": 1,
                "conversation": {"title": 1, "model_name": "x"},
                "messages": [{"role": "tool", "content": 5, "created_at": "nope"}],
            }
        )
        self.assertTrue(any("conversation.title" in p for p in problems))
        self.assertTrue(any("role" in p for p in problems))
        self.assertTrue(any("content" in p for p in problems))
        self.assertTrue(any("created_at" in p for p in problems))


class ReverseCliTest(unittest.TestCase):
    def run_cli(self, argv: list[str]) -> tuple[int, str, str]:
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = k2o.main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_writes_kagi_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "OpenRouter Chat.json"
            source.write_text(REFERENCE.read_text(encoding="utf-8"), encoding="utf-8")
            code, _, err = self.run_cli(["--to-kagi", str(source), "--check"])
            self.assertEqual(code, 0, err)
            target = Path(tmp) / "OpenRouter Chat-kagi.json"
            self.assertTrue(target.exists())
            self.assertEqual(load(target)["conversation"]["title"], "Just say \"Hi\" please")

    def test_hints_at_to_kagi_for_an_openrouter_export(self) -> None:
        code, _, err = self.run_cli([str(REFERENCE), "-o", "-"])
        self.assertEqual(code, 2)
        self.assertIn("--to-kagi", err)

    def test_hints_at_dropping_to_kagi_for_a_kagi_export(self) -> None:
        code, _, err = self.run_cli(["--to-kagi", str(SAMPLE), "-o", "-"])
        self.assertEqual(code, 2)
        self.assertIn("drop --to-kagi", err)

class HelperTest(unittest.TestCase):
    def test_parse_timestamp(self) -> None:
        self.assertEqual(
            k2o.parse_timestamp("2026-01-01T00:00:00Z"),
            datetime(2026, 1, 1, tzinfo=timezone.utc),
        )
        self.assertEqual(
            k2o.parse_timestamp("2026-01-01T01:00:00+01:00"),
            datetime(2026, 1, 1, tzinfo=timezone.utc),
        )
        self.assertIsNone(k2o.parse_timestamp("not a date"))
        self.assertIsNone(k2o.parse_timestamp(None))

    def test_format_timestamp(self) -> None:
        self.assertEqual(
            k2o.format_timestamp(datetime(2026, 1, 1, 0, 0, 0, 123456, tzinfo=timezone.utc)),
            "2026-01-01T00:00:00.123Z",
        )


if __name__ == "__main__":
    unittest.main()
