"""The agent loop: ask the model, run the tools it calls, feed results back, repeat.

It follows the Messages API conventions exactly: the assistant's content is appended
unchanged, every tool call gets a tool_result with the matching id, all results of
one turn go back together in a single user message, and failures come back as
is_error results so the model can correct itself.
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from .tools import Registry, ToolError
from .tracing import Tracer

DEFAULT_SYSTEM = (
    "You are a careful assistant that completes tasks with the tools provided. "
    "Use tools to check facts and do arithmetic instead of guessing. When a tool returns an error, "
    "read it and try a corrected call. When the task is done, reply with a short final answer."
)


@dataclass
class Event:
    kind: str          # "model", "tool_call", "tool_result", "denied", "final", "stopped"
    step: int
    data: dict
    at: float = field(default_factory=time.time)


@dataclass
class Result:
    status: str        # "done", "max_steps", "refused", "max_tokens", "budget"
    answer: str
    steps: int
    messages: list
    events: list
    usage: dict

    def tool_calls(self):
        return [e.data for e in self.events if e.kind == "tool_call"]

    def save_transcript(self, path):
        with open(path, "w") as f:
            for e in self.events:
                f.write(json.dumps({"kind": e.kind, "step": e.step, "at": round(e.at, 3), **e.data}, default=_jsonable) + "\n")


def _jsonable(o):
    if hasattr(o, "model_dump"):
        return o.model_dump(exclude_none=True)
    return str(o)


def truncate(text: str, limit: int) -> str:
    """Keep the start and end of a long tool result, which usually hold what matters."""
    if len(text) <= limit:
        return text
    head, tail = text[: limit * 2 // 3], text[-limit // 3:]
    return f"{head}\n… [{len(text) - len(head) - len(tail)} characters omitted] …\n{tail}"


class Agent:
    def __init__(self, backend, registry: Registry, system=DEFAULT_SYSTEM, max_steps=20,
                 approve=None, on_event=None, max_result_chars=20_000, token_budget=None,
                 name="agent", tracer: Tracer | None = None, parallel_tools=4):
        """
        approve: called as approve(tool_name, arguments) -> bool for tools marked
            needs_approval. Without it such calls are declined, never run silently.
        on_event: called with each Event as it happens (for live printing or logging).
        token_budget: stop before a request once input+output tokens so far exceed it.
        """
        self.backend, self.registry, self.system = backend, registry, system
        self.max_steps, self.approve, self.on_event = max_steps, approve, on_event
        self.max_result_chars, self.token_budget = max_result_chars, token_budget
        self.name, self.tracer, self.parallel_tools = name, tracer or Tracer(), parallel_tools

    def _emit(self, events, kind, step, **data):
        e = Event(kind, step, {"agent": self.name, **data})
        events.append(e)
        if self.on_event:
            self.on_event(e)

    def run_tool(self, call) -> tuple[str, bool]:
        name, args = call["name"], call["input"]
        if name not in self.registry:
            return f"unknown tool '{name}'. Available tools: {', '.join(self.registry.tools)}", True
        try:
            out = self.registry[name](args)
            return truncate(str(out), self.max_result_chars), False
        except ToolError as e:
            return str(e), True
        except Exception as e:  # a bug in a tool must not kill the whole run
            return f"{type(e).__name__}: {e}", True

    def _execute(self, calls, step, run_span, events):
        """Run one turn's tool calls. Approvals are asked one at a time, in order; the
        approved calls then run concurrently; results keep the order of the calls."""
        decisions = []
        for call in calls:
            self._emit(events, "tool_call", step, id=call["id"], name=call["name"], input=call["input"])
            tool = self.registry.tools.get(call["name"])
            allowed = not (tool and tool.needs_approval) or bool(self.approve and self.approve(call["name"], call["input"]))
            decisions.append(allowed)

        def one(i):
            call = calls[i]
            span = self.tracer.start(call["name"], "tool", run_span, input=call["input"], step=step)
            if not decisions[i]:
                content, is_error = "The user declined this action. Do not retry it; continue without it or explain what you would have done.", True
            else:
                content, is_error = self.run_tool(call, span)
            self.tracer.end(span, "error" if is_error else "ok", output=content[:4000])
            return content, is_error

        if self.parallel_tools > 1 and len(calls) > 1:
            with ThreadPoolExecutor(max_workers=self.parallel_tools) as pool:
                outputs = list(pool.map(one, range(len(calls))))
        else:
            outputs = [one(i) for i in range(len(calls))]
        return decisions, outputs

    def run_tool(self, call, span=None) -> tuple[str, bool]:
        name, args = call["name"], call["input"]
        if name not in self.registry:
            return f"unknown tool '{name}'. Available tools: {', '.join(self.registry.tools)}", True
        tool = self.registry[name]
        try:
            if getattr(tool, "wants_context", False):     # e.g. delegate: needs the tracer and the parent span
                out = tool.func(**tool.validate(args), _ctx={"tracer": self.tracer, "span": span, "agent": self})
            else:
                out = tool(args)
            return truncate(str(out), self.max_result_chars), False
        except ToolError as e:
            return str(e), True
        except Exception as e:  # a bug in a tool must not kill the whole run
            return f"{type(e).__name__}: {e}", True

    def run(self, task, messages=None, parent_span=None) -> Result:
        messages = list(messages or []) + [{"role": "user", "content": task}]
        events, usage = [], {"input_tokens": 0, "output_tokens": 0}
        tools = self.registry.definitions()
        seen = {}
        run_span = self.tracer.start(f"agent:{self.name}", "run", parent_span, task=task if isinstance(task, str) else "(structured)")

        def finish(status, answer, steps):
            self.tracer.end(run_span, "ok" if status == "done" else "error", result=status, answer=answer, steps=steps, **usage)
            return Result(status, answer, steps, messages, events, usage)

        for step in range(1, self.max_steps + 1):
            if self.token_budget and usage["input_tokens"] + usage["output_tokens"] >= self.token_budget:
                self._emit(events, "stopped", step, reason="token budget reached")
                return finish("budget", "", step - 1)
            mspan = self.tracer.start("model", "model", run_span, step=step)
            try:
                turn = self.backend.complete(self.system, messages, tools)
            except Exception as e:
                self.tracer.end(mspan, "error", error=f"{type(e).__name__}: {e}")
                self.tracer.end(run_span, "error", result="error", error=str(e))
                raise
            self.tracer.end(mspan, stop_reason=turn.stop_reason, text=turn.text[:2000], model=turn.model,
                            tool_calls=[c["name"] for c in turn.tool_calls], **turn.usage)
            for k in usage:
                usage[k] += turn.usage.get(k, 0)
            self._emit(events, "model", step, stop_reason=turn.stop_reason, text=turn.text, usage=turn.usage)

            if turn.stop_reason == "pause_turn":   # a long server-side turn: send it back to continue
                messages.append({"role": "assistant", "content": turn.raw_content})
                continue
            if turn.stop_reason != "tool_use":
                messages.append({"role": "assistant", "content": turn.raw_content})
                status = {"end_turn": "done", "stop_sequence": "done", "refusal": "refused", "max_tokens": "max_tokens"}.get(turn.stop_reason, turn.stop_reason)
                self._emit(events, "final" if status == "done" else "stopped", step, status=status, text=turn.text)
                return finish(status, turn.text, step)

            messages.append({"role": "assistant", "content": turn.raw_content})
            calls = turn.tool_calls
            decisions, outputs = self._execute(calls, step, run_span, events)
            results = []
            for call, allowed, (content, is_error) in zip(calls, decisions, outputs):
                if not allowed:
                    self._emit(events, "denied", step, id=call["id"], name=call["name"])
                key = json.dumps([call["name"], call["input"]], sort_keys=True)
                seen[key] = seen.get(key, 0) + 1
                if seen[key] >= 3:
                    content += f"\n(Note: this exact call has now been made {seen[key]} times. Try a different approach.)"
                self._emit(events, "tool_result", step, id=call["id"], name=call["name"], content=content, is_error=is_error)
                block = {"type": "tool_result", "tool_use_id": call["id"], "content": content}
                if is_error:
                    block["is_error"] = True
                results.append(block)
            messages.append({"role": "user", "content": results})   # all results of a turn in one message

        self._emit(events, "stopped", self.max_steps, reason="step limit reached")
        return finish("max_steps", "", self.max_steps)
