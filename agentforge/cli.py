"""AgentForge CLI.

Usage:
  python main.py demo
  python main.py run "<task>"

The demo and tests run fully offline with the rule-based backend.
If LLM_API_KEY is set in the environment, the OpenAI-compatible
backend is used instead (see README); otherwise it falls back to
the deterministic rule-based backend with no network I/O.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentforge.backends import OpenAICompatibleBackend
from agentforge.orchestrator import Orchestrator

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEMO_TASKS = [
    "Explain photosynthesis and calculate 42 * 17 + 8",
    "Explain gravity and the water cycle, then calculate 144 / 12 and summarize the evidence",
]


def build_orchestrator():
    backend = OpenAICompatibleBackend()
    return Orchestrator(backend=backend, project_root=PROJECT_ROOT)


def print_result(result, index=None):
    heading = f"--- Task {index} ---" if index is not None else "--- Task ---"
    print(heading)
    print(f"Task: {result['task']}")
    print("Plan:")
    for i, step in enumerate(result["plan"], 1):
        print(f"  {i}. {step}")
    print("Evidence:")
    if result["evidence"]:
        for ev in result["evidence"]:
            print(f"  [{ev['doc']}] (score {ev['score']}) {ev['snippet']}")
    else:
        print("  (none)")
    print("Tool calls:")
    if result["tool_calls"]:
        for call in result["tool_calls"]:
            print(f"  {call['tool']} input={call['input']!r} output={call['output']!r} error={call['error']!r}")
    else:
        print("  (none)")
    print("Draft:")
    print(result["draft"])
    review = result["review"] or {}
    print(f"Verdict: {result['verdict']}")
    for reason in review.get("reasons", []):
        print(f"  - {reason}")
    print(f"Attempts: {result['attempts']}  Trace: {result['trace_path']}")
    print()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="main.py", description="AgentForge multi-agent task system")
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("demo", help="run 2 canned tasks end-to-end")
    run_parser = sub.add_parser("run", help="run one task")
    run_parser.add_argument("task", help="the task string, e.g. \"Explain photosynthesis and calculate 42 * 17\"")
    args = parser.parse_args(argv)

    if args.command == "demo":
        orchestrator = build_orchestrator()
        results = []
        for i, task in enumerate(DEMO_TASKS, 1):
            result = orchestrator.run(task)
            print_result(result, index=i)
            results.append(result)
        verdicts = ", ".join(r["verdict"] for r in results)
        print(f"Demo summary: {len(results)} tasks, verdicts: {verdicts}")
        print(f"Trace written to: {results[-1]['trace_path']}")
        return 0 if all(r["verdict"] == "PASS" for r in results) else 1
    if args.command == "run":
        orchestrator = build_orchestrator()
        result = orchestrator.run(args.task)
        print_result(result)
        return 0 if result["verdict"] == "PASS" else 1
    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
