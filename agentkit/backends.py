"""Model backends. The agent loop talks to any object with a `complete` method.

- AnthropicBackend calls Claude through the official `anthropic` SDK.
- ScriptedBackend replays a fixed script, so the loop can be tested and demonstrated
  offline, deterministically, with no API key and no cost.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

DEFAULT_MODEL = "claude-opus-5-6"


@dataclass
class Turn:
    """One model response, normalised so the loop does not depend on a vendor's types."""
    stop_reason: str
    blocks: list            # dicts: {"type": "text", "text"} or {"type": "tool_use", "id", "name", "input"}
    raw_content: object     # what to append to the conversation unchanged (keeps thinking blocks intact)
    usage: dict = field(default_factory=dict)
    model: str = ""

    @property
    def text(self) -> str:
        return "".join(b["text"] for b in self.blocks if b["type"] == "text").strip()

    @property
    def tool_calls(self) -> list:
        return [b for b in self.blocks if b["type"] == "tool_use"]


class AnthropicBackend:
    """Claude via the Messages API.

    Credentials are resolved by the SDK itself (an `ant auth login` profile or the
    ANTHROPIC_API_KEY environment variable). Adaptive thinking is on, effort is set
    explicitly, and server-side refusal fallbacks are enabled so a policy decline on
    one model is retried on another inside the same call.
    """

    def __init__(self, model=DEFAULT_MODEL, effort="medium", max_tokens=16000, client=None, fallbacks=True):
        if client is None:
            try:
                import anthropic
            except ImportError as e:  # pragma: no cover - depends on the environment
                raise RuntimeError("AnthropicBackend needs the SDK: pip install anthropic") from e
            client = anthropic.Anthropic()
        self.client, self.model, self.effort, self.max_tokens, self.fallbacks = client, model, effort, max_tokens, fallbacks

    def complete(self, system, messages, tools) -> Turn:
        kwargs = dict(
            model=self.model,
            max_tokens=self.max_tokens,
            system=system,
            messages=messages,
            tools=tools,
            thinking={"type": "adaptive"},
            output_config={"effort": self.effort},
            cache_control={"type": "ephemeral"},   # cache the growing prefix: later turns re-read it cheaply
        )
        if self.fallbacks:
            kwargs.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        response = self.client.beta.messages.create(**kwargs)
        blocks = []
        for b in response.content:
            if b.type == "text":
                blocks.append({"type": "text", "text": b.text})
            elif b.type == "tool_use":
                blocks.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
        usage = {"input_tokens": response.usage.input_tokens, "output_tokens": response.usage.output_tokens}
        return Turn(response.stop_reason, blocks, response.content, usage, response.model)


class ScriptedBackend:
    """Replays scripted turns. Each step is one of:

    - a string: the final answer (stop_reason "end_turn");
    - a list of (tool_name, arguments) pairs: tool calls (stop_reason "tool_use");
    - a callable taking the conversation so far and returning either of the above,
      which lets a script react to tool results.
    """

    def __init__(self, steps, model="scripted"):
        self.steps, self.model, self.calls, self._n = list(steps), model, [], 0

    def complete(self, system, messages, tools) -> Turn:
        self.calls.append({"system": system, "messages": json.loads(json.dumps(messages, default=str)), "tools": tools})
        if not self.steps:
            raise RuntimeError("script ran out of steps")
        step = self.steps.pop(0)
        if callable(step):
            step = step(messages)
        if isinstance(step, str):
            blocks = [{"type": "text", "text": step}]
            stop = "end_turn"
        elif isinstance(step, dict):  # a raw turn, e.g. {"stop_reason": "refusal", "text": "..."}
            blocks = [{"type": "text", "text": step.get("text", "")}]
            stop = step["stop_reason"]
        else:
            blocks = []
            for name, args in step:
                self._n += 1
                blocks.append({"type": "tool_use", "id": f"toolu_{self._n:03d}", "name": name, "input": args})
            stop = "tool_use"
        usage = {"input_tokens": sum(len(json.dumps(m, default=str)) for m in messages) // 4, "output_tokens": len(json.dumps(blocks)) // 4}
        return Turn(stop, blocks, [dict(b) for b in blocks], usage, self.model)
