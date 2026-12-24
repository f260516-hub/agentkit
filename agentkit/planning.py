"""Plan, execute, reflect: a controller that wraps the basic agent loop.

1. **Plan.** The model writes a short numbered plan through a `submit_plan` tool.
2. **Execute.** Each step runs as its own agent run, seeing the task, the plan and the
   results of earlier steps (not their full transcripts, which keeps context small).
3. **Synthesise.** A final run turns the step results into one answer.
4. **Reflect.** A critic, with its own instructions, checks the answer against the task
   through a `submit_verdict` tool. If it fails, its critique goes into a new plan,
   up to `max_rounds` times.

This follows the plan-and-execute and Reflexion family of designs. Whether it beats the
plain loop depends on the task and the model; `agentkit.bench` measures that instead of
assuming it.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .agent import Agent, DEFAULT_SYSTEM
from .tracing import Tracer

PLANNER_SYSTEM = ("You plan before acting. Read the task and call submit_plan with 1 to 6 short, concrete steps that "
                  "together finish it. Each step should be checkable. Do not do the work yet.")
CRITIC_SYSTEM = ("You are a strict reviewer. Compare the answer with the task. Check every requirement, any numbers "
                 "you can verify, and whether files the task asked for were mentioned as written. Call submit_verdict once. "
                 "Pass only if a careful person would accept the answer as is.")

PLAN_TOOL = {"name": "submit_plan", "description": "Submit the plan as an ordered list of steps.",
             "input_schema": {"type": "object", "additionalProperties": False, "required": ["steps"],
                              "properties": {"steps": {"type": "array", "items": {"type": "string"}, "description": "1 to 6 steps."}}}}
VERDICT_TOOL = {"name": "submit_verdict", "description": "Submit your review of the answer.",
                "input_schema": {"type": "object", "additionalProperties": False, "required": ["passed", "critique"],
                                 "properties": {"passed": {"type": "boolean"},
                                                "critique": {"type": "string", "description": "What is wrong or missing, specifically. Empty if it passed."}}}}


def _single_call(backend, system, prompt, tool, tracer, parent, name):
    """One model call that should answer through `tool`. Returns (input dict or None, text, usage)."""
    span = tracer.start(name, "model", parent)
    turn = backend.complete(system, [{"role": "user", "content": prompt}], [tool])
    tracer.end(span, stop_reason=turn.stop_reason, text=turn.text[:2000], **turn.usage)
    for call in turn.tool_calls:
        if call["name"] == tool["name"]:
            return call["input"], turn.text, turn.usage
    return None, turn.text, turn.usage


def parse_plan_text(text: str) -> list[str]:
    """Fallback when the model answers in prose: take numbered or bulleted lines."""
    steps = [m.group(1).strip() for m in re.finditer(r"^\s*(?:\d+[.)]|[-*])\s+(.+)$", text, re.M)]
    return steps[:6] or ([text.strip()] if text.strip() else [])


@dataclass
class Round:
    plan: list
    step_results: list
    answer: str
    passed: bool | None
    critique: str


@dataclass
class PlanResult:
    status: str                 # "done" (critic passed), "unverified" (rounds used up), or an agent stop status
    answer: str
    rounds: list = field(default_factory=list)
    usage: dict = field(default_factory=lambda: {"input_tokens": 0, "output_tokens": 0})
    tracer: Tracer | None = None


class PlanExecuteReflect:
    def __init__(self, backend, registry, critic_backend=None, system=DEFAULT_SYSTEM, max_rounds=2,
                 step_max_steps=8, approve=None, on_event=None, tracer=None):
        self.backend, self.registry = backend, registry
        self.critic_backend = critic_backend or backend
        self.system, self.max_rounds, self.step_max_steps = system, max_rounds, step_max_steps
        self.approve, self.on_event = approve, on_event
        self.tracer = tracer or Tracer()

    def _add(self, usage, more):
        for k in usage:
            usage[k] += more.get(k, 0)

    def run(self, task: str) -> PlanResult:
        result = PlanResult("unverified", "", tracer=self.tracer)
        root = self.tracer.start("plan-execute-reflect", "run", None, task=task)
        critique = ""
        for round_no in range(1, self.max_rounds + 1):
            # 1. plan
            prompt = f"Task:\n{task}"
            if critique:
                prev = result.rounds[-1]
                prompt += (f"\n\nA previous attempt produced this answer:\n{prev.answer}\n\nA reviewer rejected it:\n{critique}\n\n"
                           "Plan again so the new attempt fixes these problems.")
            plan_in, text, usage = _single_call(self.backend, PLANNER_SYSTEM, prompt, PLAN_TOOL, self.tracer, root, f"plan#{round_no}")
            self._add(result.usage, usage)
            steps = [s for s in (plan_in or {}).get("steps", []) if isinstance(s, str) and s.strip()][:6] or parse_plan_text(text) or [task]

            # 2. execute
            step_results = []
            for i, step in enumerate(steps, 1):
                done = "\n".join(f"{j}. {s}\n   result: {r}" for j, (s, r) in enumerate(step_results, 1)) or "(none yet)"
                brief = (f"Overall task:\n{task}\n\nPlan:\n" + "\n".join(f"{j}. {s}" for j, s in enumerate(steps, 1)) +
                         f"\n\nCompleted steps:\n{done}\n\nNow do step {i} only: {step}\nFinish with a short statement of what you found or did.")
                agent = Agent(self.backend, self.registry, system=self.system, max_steps=self.step_max_steps, approve=self.approve,
                              on_event=self.on_event, name=f"step{i}", tracer=self.tracer)
                r = agent.run(brief, parent_span=root)
                self._add(result.usage, r.usage)
                step_results.append((step, r.answer if r.status == "done" else f"(step stopped: {r.status}) {r.answer}"))

            # 3. synthesise
            summary = "\n".join(f"{j}. {s}\n   result: {r}" for j, (s, r) in enumerate(step_results, 1))
            final = Agent(self.backend, self.registry, system=self.system, max_steps=self.step_max_steps, approve=self.approve,
                          on_event=self.on_event, name="synthesis", tracer=self.tracer)
            r = final.run(f"Task:\n{task}\n\nWork done so far:\n{summary}\n\nGive the final answer to the task. Use tools only if something is missing.", parent_span=root)
            self._add(result.usage, r.usage)
            answer = r.answer
            if r.status != "done":
                result.rounds.append(Round(steps, step_results, answer, None, ""))
                result.status, result.answer = r.status, answer
                break

            # 4. reflect
            verdict, vtext, usage = _single_call(self.critic_backend, CRITIC_SYSTEM,
                                                 f"Task:\n{task}\n\nSteps and results:\n{summary}\n\nAnswer to review:\n{answer}",
                                                 VERDICT_TOOL, self.tracer, root, f"reflect#{round_no}")
            self._add(result.usage, usage)
            passed = bool(verdict.get("passed")) if isinstance(verdict, dict) else False
            critique = (verdict or {}).get("critique", "") if isinstance(verdict, dict) else (vtext or "the reviewer gave no verdict")
            result.rounds.append(Round(steps, step_results, answer, passed, critique))
            result.answer = answer
            if passed:
                result.status = "done"
                break
        self.tracer.end(root, "ok" if result.status == "done" else "error", result=result.status, rounds=len(result.rounds), **result.usage)
        return result
