"""Tests for kagi_to_openwebui.jq, the Kagi -> Open WebUI converter.

The jq output is checked against what Open WebUI's importer actually reads:
`/api/v1/chats/import` takes `{chats: [...]}`, keeps `chat.title`, loads
`chat.history.messages`, and falls back to `history.currentId` for the open
message, so those are the invariants asserted here.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "kagi_to_openwebui.jq"
SAMPLE = HERE / "Greeting Response.json"
JQ = shutil.which("jq")


def run_jq(payload: object | None = None, path: Path | None = None) -> list[dict]:
    assert JQ, "jq is required for these tests"
    if path is None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "input.json"
            source.write_text(json.dumps(payload), encoding="utf-8")
            return run_jq(path=source)
    result = subprocess.run(
        [JQ, "-f", str(SCRIPT), str(path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        raise AssertionError(f"jq failed: {result.stderr}")
    return json.loads(result.stdout)


def import_form(row: dict) -> dict:
    """Mirror the settings dialog: rows are posted as ChatImportForm objects."""
    return {
        "chat": row["chat"],
        "meta": row.get("meta", {}),
        "variables": row.get("variables", {}),
        "pinned": row.get("pinned", False),
        "archived": row.get("archived", False),
        "folder_id": row.get("folder_id"),
        "created_at": row.get("created_at"),
        "updated_at": row.get("updated_at"),
    }


def loaded_messages(form: dict) -> dict[str, dict]:
    """Mirror Chats._history_messages: history.messages is what gets stored."""
    return form["chat"]["history"]["messages"]


def current_message_id(form: dict) -> str | None:
    """Mirror Chats.get_current_message_id."""
    history = form["chat"]["history"]
    return form.get("current_message_id") or history.get("currentId")


def assert_importable(testcase: unittest.TestCase, row: dict) -> None:
    """Assert the row satisfies every field the importer dereferences."""
    form = import_form(row)
    chat = form["chat"]
    testcase.assertIsInstance(chat, dict)
    testcase.assertIsInstance(chat["title"], str)
    testcase.assertIsInstance(chat["models"], list)
    testcase.assertIsInstance(chat["timestamp"], int)
    if form["created_at"] is not None:
        testcase.assertIsInstance(form["created_at"], int)
    if form["updated_at"] is not None:
        testcase.assertIsInstance(form["updated_at"], int)

    messages = loaded_messages(form)
    testcase.assertTrue(messages)
    for message_id, message in messages.items():
        testcase.assertEqual(message["id"], message_id)
        testcase.assertIsInstance(message["role"], str)
        testcase.assertIsInstance(message["content"], str)
        testcase.assertIsInstance(message["timestamp"], int)
        parent = message.get("parentId")
        if parent is not None:
            testcase.assertIn(parent, messages)
            testcase.assertIn(
                message_id, messages[parent]["childrenIds"], "parent links back"
            )
        for child in message.get("childrenIds", []):
            testcase.assertIn(child, messages)
            testcase.assertEqual(messages[child]["parentId"], message_id)
        if message["role"] == "assistant":
            testcase.assertTrue(message["done"])
            testcase.assertIsInstance(message["output"], list)
            for item in message["output"]:
                testcase.assertIn(item["type"], {"reasoning", "message"})
                testcase.assertIsInstance(item["content"], list)
                for part in item["content"]:
                    testcase.assertIn("type", part)
                    testcase.assertIsInstance(part["text"], str)

    current = current_message_id(form)
    testcase.assertIn(current, messages)
    testcase.assertEqual(messages[current]["childrenIds"], [])

    roots = [m for m in messages.values() if m.get("parentId") is None]
    testcase.assertEqual(len(roots), 1, "a linear chain has a single root")


@unittest.skipUnless(JQ, "jq is required to run the Open WebUI converter")
class SampleConversionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = run_jq(path=SAMPLE)
        self.row = self.rows[0]
        self.messages = self.row["chat"]["history"]["messages"]

    def test_emits_a_single_importable_row(self) -> None:
        self.assertEqual(len(self.rows), 1)
        assert_importable(self, self.row)

    def test_keeps_title_and_models(self) -> None:
        self.assertEqual(self.row["title"], "Greeting Response")
        self.assertEqual(self.row["chat"]["title"], "Greeting Response")
        self.assertEqual(self.row["chat"]["models"], ["deepseek-v4-1-flash"])

    def test_links_messages_in_order(self) -> None:
        first, second = (self.messages[key] for key in sorted(self.messages))
        self.assertEqual([first["role"], second["role"]], ["user", "assistant"])
        self.assertEqual(first["content"], 'Respond "Hi"')
        self.assertEqual(second["content"], "Hi")
        self.assertIsNone(first["parentId"])
        self.assertEqual(second["parentId"], first["id"])
        self.assertEqual(first["childrenIds"], [second["id"]])
        self.assertEqual(self.row["chat"]["history"]["currentId"], second["id"])

    def test_maps_usage_and_timing(self) -> None:
        assistant = next(m for m in self.messages.values() if m["role"] == "assistant")
        self.assertEqual(assistant["usage"]["total_tokens"], 5516)
        self.assertAlmostEqual(assistant["usage"]["cost"], 0.000558)
        self.assertEqual(assistant["model"], "deepseek-v4-1-flash")
        started = assistant["meta"]["response_started_at"]
        self.assertAlmostEqual(
            assistant["meta"]["response_ended_at"] - started, 1.168, places=3
        )

    def test_timestamps_are_epoch_seconds(self) -> None:
        self.assertEqual(self.row["created_at"], 1798315698)
        self.assertEqual(self.row["chat"]["timestamp"], 1798315698000)


@unittest.skipUnless(JQ, "jq is required to run the Open WebUI converter")
class RicherInputTest(unittest.TestCase):
    def test_reasoning_sources_and_parts(self) -> None:
        rows = run_jq(
            {
                "version": 1,
                "conversation": {"title": "Rich", "model_name": "kagi-fast"},
                "messages": [
                    {"role": "system", "content": "Be terse."},
                    {"role": "user", "content": [
                        {"type": "text", "text": "Part one "},
                        {"type": "text", "text": "part two"},
                    ]},
                    {
                        "role": "assistant",
                        "content": "An array language.",
                        "model_name": "gemini-3-pro",
                        "reasoning": "The user wants a one-liner.",
                        "references": [
                            {
                                "title": "APL Wiki",
                                "url": "https://aplwiki.com/",
                                "snippet": "APL is a programming language.",
                            },
                            {"url": "https://example.org/apl"},
                        ],
                        "tokens": 120,
                        "cost_usd": 0.0021,
                        "duration_ms": 4200,
                    },
                ],
            }
        )
        row = rows[0]
        assert_importable(self, row)
        messages = row["chat"]["history"]["messages"]
        self.assertEqual([m["role"] for m in messages.values()], ["system", "user", "assistant"])
        self.assertEqual(messages["kagi-2"]["content"], "Part one part two")
        reply = messages["kagi-3"]
        self.assertEqual([item["type"] for item in reply["output"]], ["reasoning", "message"])
        self.assertEqual(reply["output"][0]["content"][0]["text"], "The user wants a one-liner.")
        self.assertEqual(reply["model"], "gemini-3-pro")

        sources = reply["sources"]
        self.assertEqual(sources[0]["source"]["id"], "https://aplwiki.com/")
        self.assertEqual(sources[0]["source"]["name"], "APL Wiki")
        self.assertEqual(sources[0]["document"], ["APL is a programming language."])
        self.assertEqual(sources[0]["citation_ids"], [1])
        self.assertEqual(sources[1]["metadata"][0]["url"], "https://example.org/apl")
        self.assertNotIn("document", sources[1])
        self.assertEqual(row["chat"]["models"], ["gemini-3-pro"])

    def test_missing_timestamps_inherit_the_previous_one(self) -> None:
        rows = run_jq(
            {
                "conversation": {"title": "Ordered", "created_at": "2026-12-30T09:58:01.5"},
                "messages": [
                    {"role": "user", "content": "a", "created_at": "2026-12-30T09:58:02"},
                    {"role": "assistant", "content": "b"},
                    {"role": "user", "content": "c"},
                ],
            }
        )
        row = rows[0]
        assert_importable(self, row)
        stamps = [m["timestamp"] for m in row["chat"]["history"]["messages"].values()]
        self.assertEqual(stamps, sorted(stamps))
        self.assertEqual(stamps[0], 1798624682)
        self.assertEqual(row["updated_at"], stamps[-1])

    def test_accepts_a_list_of_conversations(self) -> None:
        rows = run_jq(
            [
                {"conversation": {"title": "One"}, "messages": [{"role": "user", "content": "a"}]},
                {"conversation": {"title": "Two"}, "messages": [{"role": "user", "content": "b"}]},
            ]
        )
        self.assertEqual([row["title"] for row in rows], ["One", "Two"])
        for row in rows:
            assert_importable(self, row)

    def test_survives_an_export_without_conversation_metadata(self) -> None:
        rows = run_jq({"messages": [{"role": "assistant", "content": "hi"}]})
        row = rows[0]
        assert_importable(self, row)
        self.assertEqual(row["chat"]["models"], [])


if __name__ == "__main__":
    unittest.main()
