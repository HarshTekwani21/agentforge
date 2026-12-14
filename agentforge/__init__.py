"""AgentForge - a small offline multi-agent task system."""

from agentforge.agents import Agent, ExecutorAgent, PlannerAgent, ResearcherAgent, ReviewerAgent
from agentforge.backends import LLMBackend, OpenAICompatibleBackend, RuleBasedBackend
from agentforge.blackboard import Blackboard
from agentforge.orchestrator import Orchestrator
from agentforge.tools import SafeCalculator, SandboxedReader, SandboxError, TextTools

__version__ = "0.1.0"

__all__ = [
    "Agent",
    "PlannerAgent",
    "ResearcherAgent",
    "ExecutorAgent",
    "ReviewerAgent",
    "Blackboard",
    "Orchestrator",
    "LLMBackend",
    "RuleBasedBackend",
    "OpenAICompatibleBackend",
    "SafeCalculator",
    "TextTools",
    "SandboxedReader",
    "SandboxError",
    "__version__",
]
