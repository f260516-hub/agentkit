"""agentkit: a readable, well-tested framework for tool-using LLM agents.

Core loop (Agent), typed tools (Registry), backends (AnthropicBackend, ScriptedBackend),
plan-execute-reflect (PlanExecuteReflect), multi-agent teams (Team, Member), long-term
memory (MemoryStore), a Python sandbox (run_python), permission policies (Policy, Rule),
structured tracing (Tracer) and a benchmark (agentkit.bench).
"""
from .agent import Agent, Event, Result, DEFAULT_SYSTEM
from .backends import AnthropicBackend, ScriptedBackend, Turn, DEFAULT_MODEL
from .builtin import Workspace, default_registry, safe_eval
from .memory import MemoryStore, memory_tools
from .multiagent import Member, Team
from .planning import PlanExecuteReflect, PlanResult
from .policy import Policy, Rule, guard
from .sandbox import python_tool, run_python
from .tools import Registry, Tool, ToolError, make_tool
from .tracing import Tracer, load_trace

__all__ = ["Agent", "Event", "Result", "DEFAULT_SYSTEM", "AnthropicBackend", "ScriptedBackend", "Turn", "DEFAULT_MODEL",
           "Workspace", "default_registry", "safe_eval", "MemoryStore", "memory_tools", "Member", "Team",
           "PlanExecuteReflect", "PlanResult", "Policy", "Rule", "guard", "python_tool", "run_python",
           "Registry", "Tool", "ToolError", "make_tool", "Tracer", "load_trace"]
__version__ = "0.2.0"
