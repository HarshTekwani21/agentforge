"""Smoke tests for AgentForge. Runs via pytest or directly:

    python tests/test_smoke.py
    python -m pytest tests/test_smoke.py
"""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from agentforge.agents import ExecutorAgent, PlannerAgent, ResearcherAgent, ReviewerAgent
from agentforge.backends import OpenAICompatibleBackend, RuleBasedBackend
from agentforge.blackboard import Blackboard
from agentforge.orchestrator import Orchestrator
from agentforge.tools import (
    SafeCalculator,
    SandboxedReader,
    SandboxError,
    TextTools,
    read_sandboxed,
    resolve_sandboxed_path,
)


class TestCalculator(unittest.TestCase):
    def setUp(self):
        self.calc = SafeCalculator()

    def test_arithmetic_precedence(self):
        self.assertEqual(self.calc.evaluate("2 + 3 * 4"), 14)
        self.assertEqual(self.calc.evaluate("(2 + 3) * 4"), 20)
        self.assertEqual(self.calc.evaluate("42 * 17 + 8"), 722)
        self.assertAlmostEqual(self.calc.evaluate("7 / 2"), 3.5)
        self.assertEqual(self.calc.evaluate("-3 + 5"), 2)
        self.assertEqual(self.calc.evaluate("2 ** 10"), 1024)

    def test_division_by_zero_raises(self):
        for expr in ("1 / 0", "1 // 0", "5 % 0"):
            with self.assertRaises(ZeroDivisionError, msg=expr):
                self.calc.evaluate(expr)

    def test_disallowed_nodes_raise(self):
        bad = [
            "open('secrets.txt')",
            "__import__('os')",
            "x + 1",
            "abs(-1)",
            "[1, 2, 3][0]",
            "().__class__.__bases__",
            "'string'",
            "2; import os",
        ]
        for expr in bad:
            with self.assertRaises(ValueError, msg=expr):
                self.calc.evaluate(expr)


class TestPlanner(unittest.TestCase):
    def test_produces_at_least_two_steps(self):
        bb = Blackboard(task="Explain photosynthesis and calculate 42 * 17 + 8")
        steps = PlannerAgent().run(bb)
        self.assertGreaterEqual(len(steps), 2)
        self.assertEqual(steps, bb.plan)

    def test_short_task_still_two_steps(self):
        bb = Blackboard(task="Say hello")
        steps = PlannerAgent().run(bb)
        self.assertGreaterEqual(len(steps), 2)


class TestResearcher(unittest.TestCase):
    def test_finds_french_revolution_doc(self):
        researcher = ResearcherAgent(docs_dir=PROJECT_ROOT / "docs")
        evidence = researcher.search("How did the French Revolution change France?")
        docs = {ev["doc"] for ev in evidence}
        self.assertIn("french_revolution.txt", docs)
        self.assertTrue(evidence[0]["snippet"])

    def test_finds_photosynthesis_doc(self):
        bb = Blackboard(task="Explain photosynthesis")
        evidence = ResearcherAgent(docs_dir=PROJECT_ROOT / "docs").run(bb)
        self.assertIn("photosynthesis.txt", {ev["doc"] for ev in evidence})


class TestTextTools(unittest.TestCase):
    def test_word_count_and_summarize(self):
        tools = TextTools()
        self.assertEqual(tools.word_count("one two three"), 3)
        text = "Cats are animals. Cats sleep a lot. Dogs are animals. Birds can fly high."
        summary = tools.summarize(text, 2)
        self.assertTrue(summary)
        self.assertLessEqual(len(tools.sentences(summary)), 2)


class TestBackends(unittest.TestCase):
    def test_rule_based_is_deterministic(self):
        backend = RuleBasedBackend()
        self.assertEqual(backend.complete("hello"), backend.complete("hello"))

    def test_openai_backend_falls_back_without_env_key(self):
        env = {k: v for k, v in os.environ.items()
               if k not in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL")}
        with mock.patch.dict(os.environ, env, clear=True):
            backend = OpenAICompatibleBackend()
            self.assertFalse(backend.available)
            out = backend.complete("Explain gravity")
            self.assertTrue(out)
            self.assertIn("gravity", out.lower())


class TestSandbox(unittest.TestCase):
    def test_read_inside_project_ok(self):
        text = read_sandboxed("docs/photosynthesis.txt", root=PROJECT_ROOT)
        self.assertIn("Photosynthesis", text)

    def test_read_outside_project_blocked(self):
        outside = PROJECT_ROOT.parent / "outside_secret.txt"
        with self.assertRaises(SandboxError):
            resolve_sandboxed_path(outside, root=PROJECT_ROOT)
        with self.assertRaises(SandboxError):
            SandboxedReader(root=PROJECT_ROOT).read_text("../outside_secret.txt")
        with self.assertRaises(PermissionError):
            read_sandboxed(str(Path.home()), root=PROJECT_ROOT)


class TestReviewer(unittest.TestCase):
    def test_bad_numeric_claim_fails(self):
        bb = Blackboard(task="dummy")
        bb.set_draft("The answer is 2 + 2 = 5 [photosynthesis.txt]")
        bb.set_evidence([{"doc": "photosynthesis.txt", "snippet": "x", "score": 1.0}])
        review = ReviewerAgent().run(bb)
        self.assertEqual(review["verdict"], "FAIL")

    def test_unknown_citation_fails(self):
        bb = Blackboard(task="dummy")
        bb.set_draft("Plants are green [nonexistent.txt]")
        bb.set_evidence([{"doc": "photosynthesis.txt", "snippet": "x", "score": 1.0}])
        review = ReviewerAgent().run(bb)
        self.assertEqual(review["verdict"], "FAIL")


class TestFullPipeline(unittest.TestCase):
    def test_demo_task_passes_review(self):
        orchestrator = Orchestrator(
            backend=RuleBasedBackend(),
            project_root=PROJECT_ROOT,
            docs_dir=PROJECT_ROOT / "docs",
        )
        result = orchestrator.run(
            "Explain photosynthesis and calculate 42 * 17 + 8",
            output_path=PROJECT_ROOT / "outputs" / "trace.json",
        )
        self.assertEqual(result["verdict"], "PASS", result["review"])
        self.assertGreaterEqual(len(result["plan"]), 2)
        self.assertTrue(any(c["tool"] == "SafeCalculator" for c in result["tool_calls"]))
        self.assertTrue(Path(result["trace_path"]).is_file())
        self.assertIn("722", result["draft"])

    def test_demo_task_two_passes_review(self):
        orchestrator = Orchestrator(
            backend=RuleBasedBackend(),
            project_root=PROJECT_ROOT,
            docs_dir=PROJECT_ROOT / "docs",
        )
        result = orchestrator.run(
            "Explain gravity and the water cycle, then calculate 144 / 12 and summarize the evidence",
            output_path=PROJECT_ROOT / "outputs" / "trace.json",
        )
        self.assertEqual(result["verdict"], "PASS", result["review"])

    def test_executor_uses_calculator_tool(self):
        bb = Blackboard(task="calculate 6 * 7")
        ExecutorAgent().run(bb)
        calc_calls = [t for t in bb.tool_results if t["tool"] == "SafeCalculator"]
        self.assertTrue(calc_calls)
        self.assertEqual(calc_calls[0]["output"], 42)


if __name__ == "__main__":
    unittest.main(verbosity=2)
