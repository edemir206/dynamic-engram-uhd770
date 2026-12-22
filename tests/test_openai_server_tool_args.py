"""Regression tests for Qwen4 tool-argument normalization in the API adapter."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import openai_server as srv  # noqa: E402


MANAGE_ARTIFACT_SCHEMA = {
    "type": "object",
    "properties": {
        "method": {"type": "string", "enum": ["view", "create", "update", "delete"]},
        "id": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "title": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "operations": {
            "anyOf": [{"type": "array", "items": {"type": "object"}}, {"type": "null"}]
        },
        "path": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "commit_message": {"anyOf": [{"type": "string"}, {"type": "null"}]},
        "open": {"anyOf": [{"type": "boolean"}, {"type": "null"}]},
    },
}


class ToolArgumentRepairTest(unittest.TestCase):
    def test_recovers_failed_qwen4_manage_artifact_call(self) -> None:
        # Shape emitted by Qwen4-35B-A3B for the landing-page request in Open WebUI.
        failed = {
            "commit_message": "Landing page inicial",
            "operations": json.dumps(
                [
                    {
                        "path": "index.html",
                        "content": "<!doctype html><html><title>Viagem</title></html>",
                    }
                ]
            ),
            "path": "index.html",
            "title": "Agência de Turismo — Landing Page</title>\n<parameter=open>\ntrue",
        }
        allowed = set(MANAGE_ARTIFACT_SCHEMA["properties"])
        repaired = srv.repair_tool_arguments(
            "manage_artifact", failed, allowed, MANAGE_ARTIFACT_SCHEMA
        )

        self.assertEqual(repaired["method"], "create")
        self.assertEqual(repaired["title"], "Agência de Turismo — Landing Page")
        self.assertIs(repaired["open"], True)
        self.assertIsInstance(repaired["operations"], list)
        self.assertEqual(repaired["operations"][0]["op"], "put")
        self.assertEqual(repaired["operations"][0]["path"], "index.html")

    def test_keeps_valid_manage_artifact_call_unchanged(self) -> None:
        valid = {
            "method": "create",
            "title": "Demo",
            "operations": [{"op": "put", "path": "a.html", "content": "<p>ok</p>"}],
        }
        allowed = set(MANAGE_ARTIFACT_SCHEMA["properties"])
        self.assertEqual(
            srv.repair_tool_arguments("manage_artifact", valid, allowed, MANAGE_ARTIFACT_SCHEMA),
            valid,
        )


if __name__ == "__main__":
    unittest.main()
