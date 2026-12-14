# AgentForge — Results

Real outputs from running the demo, a single `run` task, and the test
suite in this folder (offline, no API key set, rule-based fallback backend).

## Demo — `python main.py demo`

```
Demo summary: 2 tasks, verdicts: PASS, PASS
```

### Task 1

- **Task:** `Explain photosynthesis and calculate 42 * 17 + 8`
- **Plan steps:** 6 (gather evidence → explain photosynthesis → handle task
  clause → evaluate arithmetic with SafeCalculator → draft with citations →
  reviewer check)
- **Evidence:** 4 snippets, all from `photosynthesis.txt` (score 10.0), e.g.
  "Photosynthesis is the process by which green plants, algae, and some
  bacteria convert light energy into chemical energy stored in sugars."
- **Tool calls:** `SafeCalculator input='42 * 17 + 8' output=722 error=None`
- **Draft calculation line:** `42 * 17 + 8 = 722`
- **Verdict:** `PASS`
  - "1 numeric claim(s) reproduced by SafeCalculator"
  - "1 cited source(s) verified against blackboard evidence"
- **Attempts:** 1

### Task 2

- **Task:** `Explain gravity and the water cycle, then calculate 144 / 12 and summarize the evidence`
- **Plan steps:** 9
- **Evidence:** 4 snippets — 2 from `water_cycle.txt` (score 23.0) and 2 from
  `gravity.txt` (score 15.0), e.g. "Gravity is the attraction between objects
  that have mass."
- **Tool calls:**
  - `SafeCalculator input='144 / 12' output=12.0 error=None`
  - `TextTools.summarize` → 2-sentence extractive summary of the evidence
- **Draft calculation line:** `144 / 12 = 12`
- **Verdict:** `PASS`
  - "1 numeric claim(s) reproduced by SafeCalculator"
  - "2 cited source(s) verified against blackboard evidence"
- **Attempts:** 1

The demo finished in well under a second (measured ≈0.24 s), far below the
15 s offline budget.

## Single run — `python main.py run "..."`

Command:

```
python main.py run "Explain the French Revolution and calculate 15 * 8 + 2"
```

Key output lines (actual):

```
Evidence:
  [french_revolution.txt] (score 14.0) The French Revolution was a period of radical political and social change in France that began in 1789.
  [french_revolution.txt] (score 14.0) The French Revolution spread ideas of citizenship, legal equality, and popular sovereignty across Europe, while also showing how revolutionary change can turn violent.
Tool calls:
  SafeCalculator input='15 * 8 + 2' output=122 error=None
Calculations:
- 15 * 8 + 2 = 122
Verdict: PASS
```

## Tests

`python tests/test_smoke.py` (unittest, direct):

```
Ran 17 tests in 0.018s
OK
```

`python -m pytest tests/test_smoke.py -q`:

```
17 passed in 0.09s
```

Coverage: calculator precedence, division-by-zero (`ZeroDivisionError`),
disallowed AST nodes (function calls, `__import__`, names, subscripts —
all `ValueError`), planner ≥ 2 steps, researcher finding
`french_revolution.txt` / `photosynthesis.txt`, TextTools word count and
summary, backend determinism and no-key fallback, sandbox allowing
`docs/photosynthesis.txt` while blocking paths outside the project,
reviewer FAIL on a wrong numeric claim and on an unknown citation, and
the full pipeline passing review on both demo tasks.

## Trace summary

`outputs/trace.json` is rewritten on every run. After the final
`python main.py demo` verification above it describes demo Task 2:

- `task`: "Explain gravity and the water cycle, then calculate 144 / 12 and summarize the evidence"
- `backend`: rule-based (fallback — no `LLM_API_KEY` in the environment)
- `plan`: 9 steps; `evidence`: 4 snippets from `gravity.txt` + `water_cycle.txt`
- `tool_calls`: SafeCalculator (`144 / 12` → 12.0) and TextTools.summarize
- `steps`: orchestrator start → planner → researcher → executor → reviewer → write trace
- `verdict`: `PASS`, `attempts`: 1, `retries`: 0
