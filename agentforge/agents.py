"""The four agents: Planner, Researcher, Executor, Reviewer."""

import re
from abc import ABC, abstractmethod
from collections import Counter
from pathlib import Path

from agentforge.backends import RuleBasedBackend
from agentforge.blackboard import Blackboard
from agentforge.tools import (
    STOPWORDS,
    SandboxError,
    SandboxedReader,
    SafeCalculator,
    TextTools,
    format_number,
    read_sandboxed,
    tokenize,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "docs"

_TOPIC_HINTS = [
    ("photosynthesis", "Explain how photosynthesis converts light, water and carbon dioxide into sugars and oxygen"),
    ("gravity", "Explain gravity as the attraction between masses and its effect on falling objects and orbits"),
    ("water cycle", "Explain evaporation, condensation, precipitation and collection in the water cycle"),
    ("french revolution", "Explain the causes and main events of the French Revolution"),
    ("electricity", "Explain electric circuits, current, voltage and resistance"),
    ("volcano", "Explain how volcanoes form and erupt"),
    ("volcanoes", "Explain how volcanoes form and erupt"),
]


class Agent(ABC):
    """Base agent protocol: each agent reads/writes the blackboard."""

    name = "agent"

    def __init__(self, backend=None):
        self.backend = backend or RuleBasedBackend()

    @abstractmethod
    def run(self, blackboard: Blackboard):
        raise NotImplementedError


class PlannerAgent(Agent):
    """Decomposes a task string into ordered steps (heuristic, offline)."""

    name = "planner"

    def _heuristic_plan(self, task):
        task = str(task).strip()
        if not task:
            raise ValueError("task must not be empty")
        low = task.lower()
        steps = [f"Gather evidence from the local corpus relevant to: {task}"]
        for keyword, description in _TOPIC_HINTS:
            if keyword in low:
                step = description
                if step not in steps:
                    steps.append(step)
        # Clause-level decomposition on 'and then', ';', ', then'.
        clauses = re.split(r"\s+and\s+then\s+|,\s*then\s+|\s*;\s*", task)
        for clause in clauses:
            clause = clause.strip().strip(".")
            if clause and len(clause) > 3:
                step = f"Handle this part of the task: {clause}"
                if step not in steps:
                    steps.append(step)
        has_calc = bool(re.search(r"\d\s*[-+*/]\s*\d", task)) or any(
            w in low for w in ("calculate", "compute", "arithmetic")
        )
        if has_calc:
            steps.append("Extract arithmetic expressions and evaluate them with SafeCalculator")
        if ".txt" in low:
            steps.append("Read any named .txt files through the sandbox (project folder only)")
        if "word count" in low or "summar" in low:
            steps.append("Apply TextTools for word counting / summarisation")
        steps.append("Draft a concise answer citing evidence by document name")
        steps.append("Send the draft to ReviewerAgent for numeric and citation checks")
        # De-duplicate, preserve order, guarantee at least two steps.
        unique = []
        for step in steps:
            if step not in unique:
                unique.append(step)
        if len(unique) < 2:
            unique.append("Draft a concise answer and submit it for review")
        return unique

    def run(self, blackboard: Blackboard):
        plan = self._heuristic_plan(blackboard.task)
        blackboard.set_plan(plan)
        return plan


class ResearcherAgent(Agent):
    """Keyword-scoring search over the bundled corpus in docs/*.txt."""

    name = "researcher"

    def __init__(self, docs_dir=None, backend=None, top_k=4):
        super().__init__(backend=backend)
        self.docs_dir = Path(docs_dir) if docs_dir else DOCS_DIR
        self.top_k = top_k
        self._docs_cache = None

    def _load_docs(self):
        if self._docs_cache is not None:
            return self._docs_cache
        docs = []
        if self.docs_dir.is_dir():
            for path in sorted(self.docs_dir.glob("*.txt")):
                try:
                    text = path.read_text(encoding="utf-8")
                except OSError:
                    continue
                docs.append((path.name, text))
        self._docs_cache = docs
        return docs

    @staticmethod
    def _query_terms(task, plan=None):
        text = task if plan is None else task + " " + " ".join(plan)
        terms = []
        for tok in tokenize(text):
            if tok in STOPWORDS or tok.isdigit():
                continue
            if tok not in terms:
                terms.append(tok)
        return terms

    def search(self, query):
        """Return evidence dicts for a raw query string (no blackboard)."""
        terms = self._query_terms(query)
        if not terms:
            return []
        term_set = set(terms)
        candidates = []  # (sort_key, doc, snippet, score)
        for doc_name, text in self._load_docs():
            tokens = tokenize(text)
            counts = Counter(tokens)
            name_tokens = set(tokenize(doc_name))
            doc_score = sum(counts.get(t, 0) for t in term_set)
            doc_score += 5 * len(term_set & name_tokens)
            # Filename phrases like water_cycle carry both tokens.
            if doc_score <= 0:
                continue
            for sent in TextTools.sentences(text):
                sent_tokens = tokenize(sent)
                sent_score = sum(1 for t in sent_tokens if t in term_set)
                if sent_score > 0:
                    candidates.append(
                        ((doc_score, sent_score, doc_name), doc_name, sent, float(doc_score))
                    )
        candidates.sort(key=lambda c: c[0], reverse=True)
        # Drop weakly-matching docs (e.g. a passing mention of 'water' in an
        # unrelated article) so evidence stays topical.
        if candidates:
            top_score = max(c[3] for c in candidates)
            threshold = max(1.0, 0.3 * top_score)
            candidates = [c for c in candidates if c[3] >= threshold]
        # Round-robin across documents so a multi-topic task (e.g. gravity
        # AND the water cycle) gets evidence from every relevant doc,
        # not just the single highest-scoring one.
        by_doc = {}
        doc_rank = []
        for _, doc_name, snippet, score in candidates:
            if doc_name not in by_doc:
                by_doc[doc_name] = []
                doc_rank.append(doc_name)
            by_doc[doc_name].append((snippet, score))
        evidence = []
        seen_snippets = set()
        depth = 0
        while len(evidence) < self.top_k:
            progressed = False
            for doc_name in doc_rank:
                items = by_doc[doc_name]
                if depth < len(items):
                    snippet, score = items[depth]
                    key = (doc_name, snippet)
                    if key not in seen_snippets:
                        seen_snippets.add(key)
                        evidence.append({"doc": doc_name, "snippet": snippet, "score": score})
                        progressed = True
                        if len(evidence) >= self.top_k:
                            break
            if not progressed:
                break
            depth += 1
        return evidence

    def run(self, blackboard: Blackboard):
        query = blackboard.task
        # Search on the task itself; plan words can add noise (generic verbs).
        evidence = self.search(query)
        blackboard.set_evidence(evidence)
        return evidence


# One arithmetic expression: number (operator number)+
CALC_EXPR_RE = re.compile(
    r"-?\d+(?:\.\d+)?(?:\s*(?:\+|-|\*|/|//|%|\*\*)\s*-?\d+(?:\.\d+)?)+"
)


class ExecutorAgent(Agent):
    """Builds a draft using SafeCalculator, TextTools and sandboxed reads."""

    name = "executor"

    def __init__(self, backend=None, calculator=None, text_tools=None,
                 sandbox_root=None, reader=None):
        super().__init__(backend=backend)
        self.calculator = calculator or SafeCalculator()
        self.text_tools = text_tools or TextTools()
        self.sandbox_root = Path(sandbox_root) if sandbox_root else PROJECT_ROOT
        self.reader = reader or SandboxedReader(root=self.sandbox_root)

    @staticmethod
    def extract_expressions(task):
        found = []
        for match in CALC_EXPR_RE.findall(str(task)):
            expr = re.sub(r"\s+", " ", match).strip()
            if expr and expr not in found:
                found.append(expr)
        return found

    def run(self, blackboard: Blackboard):
        task = blackboard.task
        low = task.lower()
        is_retry = blackboard.attempts > 0 or (
            blackboard.review and blackboard.review.get("verdict") == "FAIL"
        )
        # Clear this executor's previous tool results so a retry does not
        # duplicate entries.
        blackboard.tool_results = [
            r for r in blackboard.tool_results
            if r.get("tool") not in ("SafeCalculator", "TextTools", "SandboxedReader")
        ]

        calc_lines = []
        for expr in self.extract_expressions(task):
            try:
                result = self.calculator.evaluate(expr)
                blackboard.add_tool_result("SafeCalculator", expr, output=result)
                calc_lines.append(f"- {expr} = {format_number(result)}")
            except Exception as exc:  # recorded; reviewer will fail the draft
                blackboard.add_tool_result(
                    "SafeCalculator", expr, output=None, error=str(exc)
                )
                calc_lines.append(f"- {expr} = ERROR ({exc})")

        text_lines = []
        evidence_text = " ".join(ev["snippet"] for ev in blackboard.evidence)
        # Sandboxed reads for any .txt names mentioned in the task.
        for fname in re.findall(r"[\w\-./\\]+\.txt", task):
            try:
                content = self.reader.read_text(fname)
                blackboard.add_tool_result(
                    "SandboxedReader", fname, output=f"{len(content)} chars"
                )
                text_lines.append(
                    f"- Read {fname} ({self.text_tools.word_count(content)} words): "
                    f"{self.text_tools.summarize(content, 1)}"
                )
            except (SandboxError, PermissionError) as exc:
                blackboard.add_tool_result(
                    "SandboxedReader", fname, output=None, error=str(exc)
                )
                text_lines.append(f"- Access denied for {fname}: outside the project sandbox.")
            except OSError as exc:
                blackboard.add_tool_result(
                    "SandboxedReader", fname, output=None, error=str(exc)
                )

        if "word count" in low:
            source = evidence_text or task
            count = self.text_tools.word_count(source)
            blackboard.add_tool_result("TextTools.word_count", source[:80], output=count)
            text_lines.append(f"- Word count of the evidence text: {count}")
        if "summar" in low:
            source = evidence_text or task
            summary = self.text_tools.summarize(source, 2)
            blackboard.add_tool_result("TextTools.summarize", source[:80], output=summary)
            if summary:
                text_lines.append(f"- Summary: {summary}")

        lines = [f"Answer: {task}", ""]
        if blackboard.evidence:
            lines.append("Evidence-based explanation:")
            for ev in blackboard.evidence:
                lines.append(f"- {ev['snippet']} [{ev['doc']}]")
        else:
            lines.append("No relevant local evidence was found for this task.")
        if calc_lines:
            lines.append("")
            lines.append("Calculations:")
            lines.extend(calc_lines)
        if text_lines:
            lines.append("")
            lines.append("Text analysis:")
            lines.extend(text_lines)
        if is_retry:
            lines.append("")
            lines.append(
                "Revision note: calculations were recomputed with SafeCalculator "
                "and citations were limited to evidence on the blackboard."
            )
        # Concluding sentence via the configured LLM backend (offline by default).
        try:
            closing = self.backend.complete(
                "Write one concise concluding sentence for an answer to: "
                f"{task}\nEvidence: {evidence_text}"
            )
        except Exception:
            closing = "In short, the evidence and calculations above address this task."
        if closing:
            lines.append("")
            lines.append(closing.strip())
        draft = "\n".join(lines)
        blackboard.set_draft(draft)
        return draft


EQUATION_RE = re.compile(
    r"(-?\d+(?:\.\d+)?(?:\s*(?:\+|-|\*|/|//|%|\*\*)\s*-?\d+(?:\.\d+)?)+)"
    r"\s*=\s*(-?\d+(?:\.\d+)?)"
)
CITATION_RE = re.compile(r"\[([^\]]+)\]")


class ReviewerAgent(Agent):
    """Verifies numeric claims and citations; emits PASS/FAIL with reasons."""

    name = "reviewer"

    def __init__(self, backend=None, calculator=None):
        super().__init__(backend=backend)
        self.calculator = calculator or SafeCalculator()

    def run(self, blackboard: Blackboard):
        draft = blackboard.draft or ""
        failures = []
        if not draft.strip():
            failures.append("Draft is empty")
        if "TODO" in draft:
            failures.append("Draft contains a TODO placeholder")

        # 1. Every numeric claim of the form 'expr = value' must reproduce.
        equations_checked = 0
        for lhs, claimed_text in EQUATION_RE.findall(draft):
            equations_checked += 1
            claimed = float(claimed_text)
            try:
                computed = float(self.calculator.evaluate(lhs.strip()))
            except ZeroDivisionError:
                failures.append(f"Numeric claim '{lhs.strip()} = {claimed_text}' divides by zero")
                continue
            except Exception as exc:
                failures.append(f"Numeric claim '{lhs.strip()} = {claimed_text}' cannot be evaluated: {exc}")
                continue
            if abs(computed - claimed) > 1e-6:
                failures.append(
                    f"Numeric claim '{lhs.strip()} = {claimed_text}' does not match "
                    f"calculator result {format_number(computed)}"
                )

        # Calculator tool errors recorded by the executor are failures too.
        for entry in blackboard.tool_results:
            if entry.get("tool") == "SafeCalculator" and entry.get("error"):
                failures.append(
                    f"Calculator error for '{entry.get('input')}': {entry.get('error')}"
                )

        # 2. Cited evidence must exist on the blackboard.
        known_docs = {ev.get("doc") for ev in blackboard.evidence}
        citations = []
        for raw in CITATION_RE.findall(draft):
            cit = raw.strip()
            if ".txt" in cit:
                citations.append(cit)
        for cit in sorted(set(citations)):
            if cit not in known_docs:
                failures.append(
                    f"Cited source '{cit}' is not in the blackboard evidence {sorted(known_docs)}"
                )
        if blackboard.evidence and not citations:
            failures.append("Draft cites no blackboard evidence although evidence is available")

        if failures:
            verdict = "FAIL"
            reasons = failures
        else:
            verdict = "PASS"
            reasons = [
                f"{equations_checked} numeric claim(s) reproduced by SafeCalculator",
                f"{len(set(citations))} cited source(s) verified against blackboard evidence",
            ]
        review = {
            "verdict": verdict,
            "reasons": reasons,
            "equations_checked": equations_checked,
            "citations": sorted(set(citations)),
            "known_evidence": sorted(d for d in known_docs if d),
        }
        blackboard.set_review(review)
        return review
