"""Run one task through the 4-agent pipeline."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agentforge.backends import RuleBasedBackend
from agentforge.orchestrator import Orchestrator

root = Path(__file__).resolve().parents[1]
task = sys.argv[1] if len(sys.argv) > 1 else "Explain photosynthesis and calculate 42 * 17 + 8"
result = Orchestrator(backend=RuleBasedBackend(), project_root=root).run(task)
print(result["final_answer"]); print("Verdict:", result["review"]["verdict"])
