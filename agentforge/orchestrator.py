"""Orchestrator: Planner -> Researcher -> Executor -> Reviewer.

Writes a full JSON trace (steps, tool calls, review) to
``outputs/trace.json`` under the project root. On a FAIL verdict the
executor is retried exactly once.
"""

import json
from pathlib import Path

from agentforge.agents import ExecutorAgent, PlannerAgent, ResearcherAgent, ReviewerAgent
from agentforge.backends import RuleBasedBackend
from agentforge.blackboard import Blackboard

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Orchestrator:
    def __init__(self, backend=None, docs_dir=None, project_root=None, output_path=None):
        self.project_root = Path(project_root) if project_root else PROJECT_ROOT
        self.docs_dir = Path(docs_dir) if docs_dir else self.project_root / "docs"
        self.output_path = Path(output_path) if output_path else self.project_root / "outputs" / "trace.json"
        self.backend = backend or RuleBasedBackend()
        self.planner = PlannerAgent(backend=self.backend)
        self.researcher = ResearcherAgent(docs_dir=self.docs_dir, backend=self.backend)
        self.executor = ExecutorAgent(backend=self.backend, sandbox_root=self.project_root)
        self.reviewer = ReviewerAgent(backend=self.backend)

    def _backend_name(self):
        name = getattr(self.backend, "effective_name", None)
        if callable(name):
            name = name()
        return name or type(self.backend).__name__

    def run(self, task, output_path=None):
        if not task or not str(task).strip():
            raise ValueError("task must not be empty")
        task = str(task)
        blackboard = Blackboard(task=task)
        steps = []

        def record(agent, action, detail=None):
            steps.append({
                "agent": agent,
                "action": action,
                "detail": detail or {},
                "attempt": blackboard.attempts,
            })

        record("orchestrator", "start", {"backend": self._backend_name(), "task": task})

        self.planner.run(blackboard)
        record("planner", "plan", {"plan": list(blackboard.plan)})

        self.researcher.run(blackboard)
        record("researcher", "search", {
            "docs_dir": str(self.docs_dir),
            "evidence_count": len(blackboard.evidence),
            "docs": sorted({ev["doc"] for ev in blackboard.evidence}),
            "evidence": list(blackboard.evidence),
        })

        executor_runs = 0
        for attempt in (0, 1):
            blackboard.attempts = attempt
            self.executor.run(blackboard)
            executor_runs += 1
            record("executor", "draft", {
                "tool_calls": [dict(t) for t in blackboard.tool_results],
            })
            self.reviewer.run(blackboard)
            record("reviewer", "review", {
                "verdict": blackboard.review["verdict"],
                "reasons": list(blackboard.review["reasons"]),
            })
            if blackboard.review["verdict"] == "PASS":
                break
            if attempt == 0:
                record("orchestrator", "retry_executor_once", {
                    "reason": "reviewer FAIL; retrying executor once",
                })

        verdict = blackboard.review["verdict"] if blackboard.review else "FAIL"
        out_path = Path(output_path) if output_path else self.output_path
        trace = {
            "task": task,
            "backend": self._backend_name(),
            "plan": list(blackboard.plan),
            "evidence": list(blackboard.evidence),
            "tool_calls": list(blackboard.tool_results),
            "tool_results": list(blackboard.tool_results),
            "draft": blackboard.draft,
            "review": blackboard.review,
            "verdict": verdict,
            "attempts": executor_runs,
            "retries": blackboard.attempts,
            "steps": steps,
            "trace_path": str(out_path),
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")
        record("orchestrator", "write_trace", {"trace_path": str(out_path), "verdict": verdict})
        trace["steps"] = steps
        # Rewrite so the file also contains the final write_trace step.
        out_path.write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")

        return {
            "task": task,
            "plan": list(blackboard.plan),
            "evidence": list(blackboard.evidence),
            "tool_calls": list(blackboard.tool_results),
            "draft": blackboard.draft,
            "review": blackboard.review,
            "verdict": verdict,
            "attempts": executor_runs,
            "retries": blackboard.attempts,
            "trace_path": str(out_path),
            "trace": trace,
            "blackboard": blackboard,
        }

    # Alias.
    def run_pipeline(self, task, output_path=None):
        return self.run(task, output_path=output_path)
