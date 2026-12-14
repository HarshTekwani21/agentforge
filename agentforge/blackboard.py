"""Shared blackboard / memory for the agent pipeline."""

from dataclasses import dataclass, field


@dataclass
class Blackboard:
    """Mutable shared state passed between agents.

    Holds the task, the plan, retrieved evidence, tool results, the
    current draft, and the latest review verdict.
    """

    task: str
    plan: list = field(default_factory=list)
    evidence: list = field(default_factory=list)
    tool_results: list = field(default_factory=list)
    draft: str = ""
    review: dict = None
    attempts: int = 0

    def set_plan(self, plan):
        self.plan = list(plan)
        return self.plan

    def add_evidence(self, item):
        self.evidence.append(dict(item))
        return item

    def set_evidence(self, evidence):
        self.evidence = [dict(e) for e in evidence]
        return self.evidence

    def add_tool_result(self, tool, input_value, output=None, error=None):
        entry = {
            "tool": tool,
            "input": input_value,
            "output": output,
            "error": error,
        }
        self.tool_results.append(entry)
        return entry

    def set_draft(self, draft):
        self.draft = draft
        return self.draft

    def set_review(self, review):
        self.review = dict(review)
        return self.review

    @property
    def verdict(self):
        if not self.review:
            return None
        return self.review.get("verdict")

    def to_dict(self):
        return {
            "task": self.task,
            "plan": list(self.plan),
            "evidence": list(self.evidence),
            "tool_results": list(self.tool_results),
            "draft": self.draft,
            "review": dict(self.review) if self.review else None,
            "verdict": self.verdict,
            "attempts": self.attempts,
        }
