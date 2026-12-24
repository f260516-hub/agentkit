"""agentkit: a small, readable, well-tested framework for tool-using LLM agents."""
from .agent import Agent, Event, Result, DEFAULT_SYSTEM
from .backends import AnthropicBackend, ScriptedBackend, Turn, DEFAULT_MODEL
from .builtin import Workspace, default_registry, safe_eval
from .tools import Registry, Tool, ToolError, make_tool

__all__ = ["Agent", "Event", "Result", "DEFAULT_SYSTEM", "AnthropicBackend", "ScriptedBackend", "Turn",
           "DEFAULT_MODEL", "Workspace", "default_registry", "safe_eval", "Registry", "Tool", "ToolError", "make_tool"]
__version__ = "0.1.0"
