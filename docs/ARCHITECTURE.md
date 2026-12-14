# Architecture — agentforge

agentforge/agents.py (Planner/Researcher/Executor/Reviewer + base Agent), agentforge/blackboard.py (shared state), agentforge/tools.py (AST SafeCalculator, TextTools, sandboxed reader), agentforge/backends.py (LLMBackend protocol: RuleBased default, OpenAI-compatible via env), agentforge/orchestrator.py (pipeline + retry + JSON trace), agentforge/cli.py (demo/run CLI).

Entry points: `agentforge demo` (installed), `python -m agentforge demo`, `python main.py demo` (shim).
