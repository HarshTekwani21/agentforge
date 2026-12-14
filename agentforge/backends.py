"""LLM backend abstraction.

* ``LLMBackend`` -- protocol with a single ``complete(prompt)`` method.
* ``RuleBasedBackend`` -- deterministic, offline, used by demo/tests.
* ``OpenAICompatibleBackend`` -- talks to any OpenAI-compatible HTTP API
  using only the standard library (urllib). It reads LLM_API_KEY,
  LLM_BASE_URL and LLM_MODEL from the environment only. When no API key
  is configured it transparently falls back to the rule-based backend.
"""

import json
import os
import urllib.error
import urllib.request
from typing import Protocol, runtime_checkable

from agentforge.tools import tokenize


@runtime_checkable
class LLMBackend(Protocol):
    def complete(self, prompt: str) -> str:
        ...


_TOPICS = [
    "photosynthesis", "gravity", "water cycle", "french revolution",
    "electricity", "volcano", "volcanoes",
]


def _detect_topics(text):
    low = str(text).lower()
    found = []
    for topic in _TOPICS:
        if topic in low and topic not in found:
            found.append(topic)
    return found


class RuleBasedBackend:
    """Deterministic offline backend. No randomness, no network."""

    name = "rule-based"

    def complete(self, prompt: str) -> str:
        text = str(prompt)
        low = text.lower()
        topics = _detect_topics(text)
        if "conclud" in low or "closing" in low or "one concise" in low:
            if topics:
                return (
                    "In short, the cited evidence above explains "
                    + " and ".join(topics)
                    + " in the context of this task."
                )
            return "In short, the calculations and evidence above address this task."
        if "step" in low or "plan" in low:
            task_hint = text.split(":", 1)[-1].strip().splitlines()[0] if ":" in text else text
            steps = self.plan(task_hint)
            return "\n".join(f"{i + 1}. {s}" for i, s in enumerate(steps))
        if topics:
            return (
                "Based on the local evidence, this answer covers "
                + " and ".join(topics)
                + ", using the retrieved sources cited below."
            )
        return "Based on the available evidence and tool results, here is a concise answer."

    def plan(self, task: str):
        task = str(task).strip()
        steps = [f"Gather evidence relevant to: {task}"]
        for topic in _detect_topics(task):
            steps.append(f"Explain the key ideas of {topic} using retrieved evidence")
        low = task.lower()
        if any(w in low for w in ("calculate", "compute", "+", "*", "/")):
            steps.append("Evaluate the requested arithmetic with SafeCalculator")
        if "word count" in low or "summar" in low:
            steps.append("Analyse the text with TextTools")
        steps.append("Draft a concise answer citing evidence by document name")
        steps.append("Send the draft to the reviewer for verification")
        # De-duplicate while preserving order; guarantee at least 2 steps.
        seen = []
        for step in steps:
            if step not in seen:
                seen.append(step)
        if len(seen) < 2:
            seen.append("Draft a concise answer and review it")
        return seen


class OpenAICompatibleBackend:
    """OpenAI-compatible chat completions backend (stdlib urllib only).

    Configuration comes from the environment only:
      LLM_API_KEY   bearer token (required to enable network calls)
      LLM_BASE_URL  e.g. https://api.openai.com/v1
      LLM_MODEL     e.g. the model name your provider expects

    If LLM_API_KEY is unset/empty, ``complete`` delegates to the
    rule-based fallback and performs no network I/O.
    """

    name = "openai-compatible"

    def __init__(self, api_key=None, base_url=None, model=None,
                 fallback=None, timeout=10):
        env_key = os.environ.get("LLM_API_KEY", "").strip()
        env_base = os.environ.get("LLM_BASE_URL", "").strip()
        env_model = os.environ.get("LLM_MODEL", "").strip()
        self.api_key = api_key if api_key is not None else (env_key or None)
        self.base_url = (base_url or env_base or "https://api.openai.com/v1").rstrip("/")
        self.model = model or env_model or "gpt-4o-mini"
        self.timeout = timeout
        self.fallback = fallback or RuleBasedBackend()

    @property
    def available(self):
        return bool(self.api_key)

    # Alias name some callers may expect.
    @property
    def configured(self):
        return self.available

    @property
    def effective_name(self):
        if self.available:
            return f"openai-compatible ({self.model})"
        return "rule-based (fallback)"

    def complete(self, prompt: str) -> str:
        if not self.available:
            return self.fallback.complete(prompt)
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": str(prompt)}],
            "temperature": 0,
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"]
        except Exception:
            # Any network/API failure degrades gracefully to offline mode.
            return self.fallback.complete(prompt)

    def plan(self, task: str):
        if not self.available:
            fb_plan = getattr(self.fallback, "plan", None)
            if callable(fb_plan):
                return fb_plan(task)
            return self.fallback.complete(f"Plan steps for: {task}").splitlines()
        text = self.complete(f"Give a numbered step plan for this task:\n{task}")
        steps = [ln.strip(" -.0123456789") for ln in text.splitlines() if ln.strip()]
        return [s for s in steps if s] or self.fallback.plan(task)
