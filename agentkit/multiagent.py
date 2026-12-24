"""Multi-agent orchestration: a lead agent that delegates to specialists.

Each member is an ordinary Agent with its own tools, instructions and budget. The lead
gets one extra tool, `delegate(member, task)`, whose result is the member's final
answer. Because tool calls in one turn run concurrently, a lead that delegates to two
members in the same turn gets parallel work for free.

Why this shape: members start with a clean context, so a lead can hand out reading-heavy
sub-tasks without filling its own context, and each member can be given only the tools
it needs (least privilege). Delegation depth is limited so agents cannot recurse forever.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .agent import Agent, DEFAULT_SYSTEM
from .tools import Registry, Tool, ToolError
from .tracing import Tracer


@dataclass
class Member:
    name: str
    description: str                  # shown to the lead so it knows whom to ask
    backend: object
    registry: Registry
    system: str = DEFAULT_SYSTEM
    max_steps: int = 12
    token_budget: int | None = None


@dataclass
class Team:
    lead_backend: object
    members: list
    lead_registry: Registry = field(default_factory=Registry)
    lead_system: str = ("You lead a small team. Break the task into parts, delegate each part to the member best suited "
                        "to it with the delegate tool (several delegations in one turn run in parallel), check their "
                        "answers, and then give the final answer yourself.")
    max_steps: int = 15
    approve: object = None
    on_event: object = None
    tracer: Tracer = field(default_factory=Tracer)

    def __post_init__(self):
        names = [m.name for m in self.members]
        if len(set(names)) != len(names):
            raise ValueError("member names must be unique")
        self.by_name = {m.name: m for m in self.members}
        self.delegations = []
        roster = "\n".join(f"- {m.name}: {m.description}" for m in self.members)
        team = self

        def delegate(member: str, task: str, _ctx=None) -> str:
            m = team.by_name.get(member)
            if m is None:
                raise ToolError(f"no member named '{member}'. Members: {', '.join(team.by_name)}")
            agent = Agent(m.backend, m.registry, system=m.system, max_steps=m.max_steps, approve=team.approve,
                          on_event=team.on_event, token_budget=m.token_budget, name=m.name, tracer=team.tracer)
            result = agent.run(task, parent_span=(_ctx or {}).get("span"))
            team.delegations.append({"member": member, "task": task, "status": result.status, "answer": result.answer,
                                     "steps": result.steps, "usage": result.usage})
            if result.status != "done":
                raise ToolError(f"{member} stopped without finishing ({result.status}). Partial answer: {result.answer or '(none)'}")
            return result.answer

        schema = {"type": "object", "additionalProperties": False, "required": ["member", "task"], "properties": {
            "member": {"type": "string", "enum": names, "description": "Who should do it."},
            "task": {"type": "string", "description": "A complete, self-contained instruction. The member sees nothing else."}}}
        tool = Tool("delegate", f"Give a sub-task to a team member and get their answer back. Members:\n{roster}", delegate, schema)
        tool.wants_context = True
        self.lead_registry.add(tool)

    def run(self, task):
        lead = Agent(self.lead_backend, self.lead_registry, system=self.lead_system, max_steps=self.max_steps,
                     approve=self.approve, on_event=self.on_event, name="lead", tracer=self.tracer)
        result = lead.run(task)
        result.delegations = list(self.delegations)
        return result


