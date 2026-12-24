"""Permission policies: decide which tool calls run, which are refused, and which ask a human.

A policy is an ordered list of rules. The first rule whose tool pattern and argument
conditions match decides; if none match, the default applies. Plug it in as the
agent's approve callback:

    policy = Policy([
        Rule("read_*", "allow"),
        Rule("write_file", "allow", when={"path": r"^reports/"}),   # only inside reports/
        Rule("write_file", "deny"),
        Rule("*", "ask"),
    ], ask=terminal_prompt)
    agent = Agent(backend, registry, approve=policy)

Every decision is logged with the rule that made it, so a run can be audited later.
"""
from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass, field

ACTIONS = ("allow", "deny", "ask")


@dataclass
class Rule:
    tool: str                       # glob pattern on the tool name, e.g. "read_*" or "*"
    action: str                     # "allow", "deny" or "ask"
    when: dict = field(default_factory=dict)   # argument name -> regex that its string value must match
    reason: str = ""

    def __post_init__(self):
        if self.action not in ACTIONS:
            raise ValueError(f"action must be one of {ACTIONS}")
        self._res = {k: re.compile(v) for k, v in self.when.items()}

    def matches(self, name, args) -> bool:
        if not fnmatch.fnmatchcase(name, self.tool):
            return False
        for key, rx in self._res.items():
            value = args.get(key)
            if value is None or not rx.search(str(value)):
                return False
        return True


class Policy:
    def __init__(self, rules, default="ask", ask=None, max_calls=None):
        """ask: callable(name, args) -> bool for 'ask' decisions; without it they are refused.
        max_calls: {tool_pattern: n} caps how many times matching tools may run in total."""
        if default not in ACTIONS:
            raise ValueError(f"default must be one of {ACTIONS}")
        self.rules, self.default, self.ask = list(rules), default, ask
        self.max_calls = dict(max_calls or {})
        self.counts = {k: 0 for k in self.max_calls}
        self.log = []

    def decide(self, name, args) -> tuple[str, str]:
        for pattern, cap in self.max_calls.items():
            if fnmatch.fnmatchcase(name, pattern) and self.counts[pattern] >= cap:
                return "deny", f"call limit for {pattern} reached ({cap})"
        for i, rule in enumerate(self.rules):
            if rule.matches(name, args):
                return rule.action, rule.reason or f"rule {i + 1}: {rule.tool} -> {rule.action}"
        return self.default, "default"

    def __call__(self, name, args) -> bool:
        action, why = self.decide(name, args)
        allowed = action == "allow" or (action == "ask" and bool(self.ask and self.ask(name, args)))
        if allowed:
            for pattern in self.max_calls:
                if fnmatch.fnmatchcase(name, pattern):
                    self.counts[pattern] += 1
        self.log.append({"tool": name, "args": args, "action": action, "allowed": allowed, "why": why})
        return allowed


def guard(registry, policy):
    """Make every tool in a registry go through the approval gate, so a policy sees all calls."""
    for tool in registry.tools.values():
        tool.needs_approval = True
    return registry
