"""Tools: SafeCalculator (AST based), TextTools, and sandbox file access.

The calculator walks an abstract syntax tree and only allows arithmetic
nodes. It never uses the builtin dynamic code execution helpers.
"""

import ast
import re
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "explain", "for",
    "from", "how", "in", "is", "it", "of", "on", "or", "that", "the",
    "then", "to", "what", "when", "with", "calculate", "task", "please",
}


def tokenize(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())


def format_number(value):
    """Format a number without a trailing '.0' when it is integral."""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value.is_integer() and abs(value) < 1e15:
            return str(int(value))
        return repr(value)
    return str(value)


class SafeCalculator:
    """AST-based arithmetic evaluator.

    Allowed: numeric constants, +, -, *, /, //, %, **, unary +/-, and
    parentheses. Everything else (names, calls, attributes, subscripts,
    imports, comprehensions, strings, ...) raises ValueError.
    Division/modulo by zero raises ZeroDivisionError.
    """

    _MAX_EXPONENT = 100
    _MAX_LENGTH = 500

    def evaluate(self, expression):
        if not isinstance(expression, str) or not expression.strip():
            raise ValueError("expression must be a non-empty string")
        if len(expression) > self._MAX_LENGTH:
            raise ValueError("expression is too long")
        try:
            tree = ast.parse(expression.strip(), mode="eval")
        except SyntaxError as exc:
            raise ValueError(f"invalid arithmetic expression: {exc}") from exc
        result = self._eval_node(tree)
        return result

    # Alias for convenience / discoverability.
    def calculate(self, expression):
        return self.evaluate(expression)

    def __call__(self, expression):
        return self.evaluate(expression)

    def _eval_node(self, node):
        if isinstance(node, ast.Expression):
            return self._eval_node(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError(f"disallowed constant: {node.value!r}")
            return node.value
        if isinstance(node, ast.UnaryOp):
            operand = self._eval_node(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +operand
            if isinstance(node.op, ast.USub):
                return -operand
            raise ValueError(f"disallowed unary operator: {type(node.op).__name__}")
        if isinstance(node, ast.BinOp):
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if right == 0:
                    raise ZeroDivisionError("division by zero")
                return left / right
            if isinstance(node.op, ast.FloorDiv):
                if right == 0:
                    raise ZeroDivisionError("division by zero")
                return left // right
            if isinstance(node.op, ast.Mod):
                if right == 0:
                    raise ZeroDivisionError("division by zero")
                return left % right
            if isinstance(node.op, ast.Pow):
                if abs(right) > self._MAX_EXPONENT:
                    raise ValueError("exponent is too large")
                if left == 0 and right < 0:
                    raise ZeroDivisionError("zero cannot be raised to a negative power")
                return left ** right
            raise ValueError(f"disallowed operator: {type(node.op).__name__}")
        raise ValueError(f"disallowed expression node: {type(node).__name__}")


class TextTools:
    """Small text helpers shared by the executor."""

    @staticmethod
    def word_count(text):
        if not text:
            return 0
        return len(str(text).split())

    @staticmethod
    def sentences(text):
        if not text:
            return []
        parts = re.split(r"(?<=[.!?])\s+", str(text).strip())
        return [p.strip() for p in parts if p.strip()]

    # Alias matching common naming.
    @staticmethod
    def split_sentences(text):
        return TextTools.sentences(text)

    @staticmethod
    def summarize(text, max_sentences=3):
        """Extractive summary: highest keyword-density sentences, in order."""
        sents = TextTools.sentences(text)
        if not sents or max_sentences <= 0:
            return ""
        if len(sents) <= max_sentences:
            return " ".join(sents)
        freq = Counter(
            t for t in tokenize(text) if t not in STOPWORDS and len(t) > 2
        )
        scored = []
        for idx, sent in enumerate(sents):
            tokens = [t for t in tokenize(sent) if t not in STOPWORDS]
            score = sum(freq.get(t, 0) for t in tokens) / (len(tokens) + 1)
            scored.append((score, idx, sent))
        top = sorted(scored, reverse=True)[:max_sentences]
        top.sort(key=lambda item: item[1])
        return " ".join(sent for _, _, sent in top)


class SandboxError(PermissionError):
    """Raised when a path would escape the project sandbox."""


def resolve_sandboxed_path(path, root=None):
    """Resolve ``path`` and ensure it stays inside ``root``.

    Relative paths are interpreted relative to the sandbox root.
    Raises SandboxError if the resolved path escapes the root.
    """
    root_path = Path(root).resolve() if root else PROJECT_ROOT
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = root_path / candidate
    resolved = candidate.resolve()
    if resolved != root_path and root_path not in resolved.parents:
        raise SandboxError(f"path escapes sandbox: {path!r}")
    return resolved


def read_sandboxed(path, root=None):
    """Read a text file that must live inside the sandbox root."""
    resolved = resolve_sandboxed_path(path, root=root)
    if not resolved.is_file():
        raise FileNotFoundError(f"no such file in sandbox: {resolved}")
    return resolved.read_text(encoding="utf-8")


# Backwards-friendly alias.
sandboxed_read = read_sandboxed


class SandboxedReader:
    """File reader constrained to a root directory (the project folder)."""

    def __init__(self, root=None):
        self.root = Path(root).resolve() if root else PROJECT_ROOT

    def resolve(self, path):
        return resolve_sandboxed_path(path, root=self.root)

    def read_text(self, path):
        return read_sandboxed(path, root=self.root)
