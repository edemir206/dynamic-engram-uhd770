"""Regression tests for Qwen4 thinking levels and aliases."""
from __future__ import annotations

import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import openai_server as srv  # noqa: E402


class ThinkingLevelsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.adapter = object.__new__(srv.OpenAIAdapter)
        self.adapter.model_id = "qwen4-35b-a3b"
        self.adapter.default_no_think = True
        self.adapter.default_think_budget = 512
        self.adapter.model_aliases = self.adapter._build_model_aliases()

    def test_official_aliases_only(self) -> None:
        self.assertEqual(
            list(self.adapter.model_aliases),
            [
                "qwen4-35b-a3b",
                "qwen4-35b-a3b-think-off",
                "qwen4-35b-a3b-think-low",
                "qwen4-35b-a3b-think-high",
                "qwen4-35b-a3b-think-xhigh",
            ],
        )
        self.assertNotIn("qwen4-35b-a3b-think-medium", self.adapter.model_aliases)

    def test_alias_budgets_and_legacy_alias_rejected(self) -> None:
        self.assertEqual(self.adapter._resolve_thinking({}, "qwen4-35b-a3b"), (True, 512))
        self.assertEqual(self.adapter._resolve_thinking({}, "qwen4-35b-a3b-think-off"), (True, 512))
        self.assertEqual(self.adapter._resolve_thinking({}, "qwen4-35b-a3b-think-low"), (False, 256))
        self.assertEqual(self.adapter._resolve_thinking({}, "qwen4-35b-a3b-think-high"), (False, 4096))
        self.assertEqual(self.adapter._resolve_thinking({}, "qwen4-35b-a3b-think-xhigh"), (False, 8192))
        with self.assertRaises(srv.ModelError):
            self.adapter._resolve_thinking({}, "qwen4-35b-a3b-think-medium")

    def test_reasoning_effort_matches_gguf_template(self) -> None:
        for effort, budget in (("low", 256), ("high", 4096), ("xhigh", 8192)):
            self.assertEqual(
                self.adapter._resolve_thinking({"reasoning_effort": effort}, "qwen4-35b-a3b"),
                (False, budget),
            )
        self.assertEqual(
            self.adapter._resolve_thinking(
                {"reasoning_effort": "xhigh"}, "qwen4-35b-a3b-think-low"
            ),
            (False, 8192),
        )
        self.assertEqual(
            self.adapter._resolve_thinking(
                {"reasoning_effort": "off"}, "qwen4-35b-a3b-think-xhigh"
            ),
            (True, 8192),
        )
        for effort in ("medium", "max"):
            with self.assertRaises(srv.ModelError):
                self.adapter._resolve_thinking(
                    {"reasoning_effort": effort}, "qwen4-35b-a3b"
                )

    def test_effort_label_in_chatml(self) -> None:
        cases = ((True, 512, "off"), (False, 256, "low"), (False, 4096, "high"), (False, 8192, "xhigh"))
        for no_think, budget, expected in cases:
            chatml = self.adapter._build_chatml(
                [{"role": "user", "content": "oi"}], [], no_think, budget
            )
            self.assertIn(f"Reasoning effort is set to {expected}.", chatml)


if __name__ == "__main__":
    unittest.main()
