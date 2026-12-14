# AgentForge — Multi-Agent Task System

[![CI](https://github.com/HarshTekwani21/agentforge/actions/workflows/ci.yml/badge.svg)](https://github.com/HarshTekwani21/agentforge/actions/workflows/ci.yml) [![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Planner → Researcher → Executor → Reviewer**, with a shared blackboard,
an AST-based safe calculator, a bundled offline corpus, and a pluggable
LLM backend. 100% original code, standard library only, runs fully offline.

## Architecture

```
                        ┌────────────────────────────────────────────┐
                        │              Blackboard                  │
                        │  task · plan · evidence · tool results   │
                        │  draft · review verdict · attempts       │
                        └────────────────────────────────────────────┘
                             ▲          ▲          ▲          ▲
                             │          │          │          │
  task ──► ┌─────────┐ ──► ┌───────────┐ ──► ┌──────────┐ ──► ┌──────────┐
           │ Planner │     │Researcher │     │ Executor │     │ Reviewer │
           └─────────┘     └───────────┘     └──────────┘     └──────────┘
            heuristic       keyword       calculator +        numeric +
            decomposition   scoring over    text tools,       citation
                            docs/*.txt      sandboxed reads   checks
                                                              │        │
                                                    PASS ◄────┘        └── FAIL
                                                      │                     │
                                                      ▼                     ▼
                                              draft + trace.json     retry Executor
                                                                     exactly once,
                                                                     then Reviewer again
```

Every run writes a full JSON trace (plan, evidence, tool calls, each agent
step, review verdict) to `outputs/trace.json`.

## Components

| File | Contents |
|---|---|
| `agentforge/blackboard.py` | `Blackboard` dataclass: task, plan, evidence, tool results, draft, review, attempts |
| `agentforge/agents.py` | `Agent` base class + `PlannerAgent`, `ResearcherAgent`, `ExecutorAgent`, `ReviewerAgent` |
| `agentforge/tools.py` | `SafeCalculator` (AST-walking arithmetic, no dynamic code execution), `TextTools` (word count, extractive summary), `SandboxedReader` / `read_sandboxed` (project-folder sandbox) |
| `agentforge/backends.py` | `LLMBackend` protocol, `RuleBasedBackend` (default, deterministic, offline), `OpenAICompatibleBackend` (urllib, env-only config) |
| `agentforge/orchestrator.py` | `Orchestrator` pipeline with one-retry-on-FAIL and JSON trace writing |
| `main.py` | CLI: `demo` and `run "<task>"` |
| `docs/*.txt` | Bundled original corpus: photosynthesis, gravity, water cycle, French Revolution, electricity, volcanoes |
| `tests/test_smoke.py` | unittest suite (also collectable by pytest) |

### Agents in brief

- **PlannerAgent** — rule-based decomposition: topic clauses, arithmetic
  requests, text-analysis requests, and file-read requests become ordered steps.
- **ResearcherAgent** — keyword scoring over `docs/*.txt` (term frequency plus
  filename bonus), returning evidence snippets with doc names and scores,
  round-robin across documents for multi-topic tasks.
- **ExecutorAgent** — extracts arithmetic from the task and evaluates it with
  `SafeCalculator`; applies `TextTools` for word-count / summary requests;
  reads any `.txt` file named in the task only through the sandbox; drafts an
  answer citing evidence as `[docname.txt]`.
- **ReviewerAgent** — every `expr = value` numeric claim in the draft must be
  reproduced by `SafeCalculator`, calculator errors fail the draft, and every
  cited `[*.txt]` source must exist in the blackboard evidence. Emits
  `PASS`/`FAIL` with reasons. On `FAIL` the orchestrator retries the executor
  once (which recomputes and re-cites cleanly) and reviews again.

### Safety

- `SafeCalculator` parses with `ast` and only allows numeric constants and
  `+ - * / // % **` (with division-by-zero raising `ZeroDivisionError`, and
  exponent/length guards). Names, calls, attributes, subscripts and imports
  are rejected with `ValueError`.
- File access is sandboxed to the project folder: resolved paths escaping
  the root raise `SandboxError`.

## How to run

```sh
python main.py demo
python main.py run "Explain photosynthesis and calculate 42 * 17 + 8"
python main.py run "Explain gravity and the water cycle, then calculate 144 / 12 and summarize the evidence"
python tests/test_smoke.py        # or: python -m pytest tests/
```

`demo` runs two canned tasks end-to-end and prints plan, evidence, tool
calls, draft, and verdict for each. Exit code is 0 only if every verdict
is `PASS`. The last run's trace is at `outputs/trace.json`.

## Plugging in a real LLM (optional)

The default backend is deterministic and offline — no key needed. To use any
OpenAI-compatible chat-completions API instead, set these environment
variables (never put a key in code):

```sh
# PowerShell
$env:LLM_API_KEY = "<your-api-key>"
$env:LLM_BASE_URL = "https://api.openai.com/v1"
$env:LLM_MODEL = "gpt-4o-mini"
python main.py run "Explain gravity"
```

```bash
# bash
export LLM_API_KEY="<your-api-key>"
export LLM_BASE_URL="https://api.openai.com/v1"
export LLM_MODEL="gpt-4o-mini"
python main.py run "Explain gravity"
```

`LLM_BASE_URL` may point at any provider exposing the `/chat/completions`
shape. If `LLM_API_KEY` is unset (or a request fails), the backend silently
falls back to `RuleBasedBackend`, so the demo and tests stay offline-safe.

## Extension points

- **New backend**: implement the `LLMBackend` protocol (`complete(prompt)`),
  then pass it to `Orchestrator(backend=...)`.
- **New agent**: subclass `Agent`, implement `run(blackboard)`, and insert it
  into `Orchestrator.run`.
- **New tool**: add a class in `tools.py`, call it from `ExecutorAgent`, and
  record results with `blackboard.add_tool_result(...)` so they appear in the
  trace and are checked by the reviewer.
- **Bigger corpus**: drop more `*.txt` files into `docs/` — the researcher
  picks them up automatically.
- **New topics**: extend `_TOPIC_HINTS` in `agents.py` / `_TOPICS` in
  `backends.py` so the planner and rule-based backend recognise them.


## Project layout (professional)

```
02_agentic_systems/
├── pyproject.toml          # packaging + `agentforge` console entry point
├── main.py                 # thin shim -> agentforge.cli (back-compat)
├── agentforge/            # importable package (cli.py, __main__.py, modules)
├── scripts/run_demo.py     # run the demo
├── examples/             # small runnable examples
├── config/               # example configuration
├── docs/ARCHITECTURE.md
└── tests/
```

Install: `pip install -e .` then `agentforge demo` (or `python -m agentforge demo`).
