"""Tool registry: turn plain Python functions into tools a language model can call.

A tool's JSON schema is built from its signature and docstring, and every call is
validated against that schema before the function runs, so a malformed call from
the model becomes a clear error message instead of a crash.
"""
from __future__ import annotations

import inspect
import re
import typing
from dataclasses import dataclass, field

_PY_TO_JSON = {str: "string", int: "integer", float: "number", bool: "boolean", list: "array", dict: "object"}


class ToolError(Exception):
    """Raised by a tool to report a problem the model should see and can recover from."""


@dataclass
class Tool:
    name: str
    description: str
    func: typing.Callable
    schema: dict
    needs_approval: bool = False

    def definition(self) -> dict:
        """The tool definition in the shape the Messages API expects."""
        return {"name": self.name, "description": self.description, "input_schema": self.schema}

    def validate(self, args) -> dict:
        if not isinstance(args, dict):
            raise ToolError("arguments must be a JSON object")
        props, required = self.schema["properties"], self.schema.get("required", [])
        missing = [r for r in required if r not in args]
        if missing:
            raise ToolError(f"missing required argument(s): {', '.join(missing)}")
        extra = [k for k in args if k not in props]
        if extra:
            raise ToolError(f"unknown argument(s): {', '.join(extra)}")
        out = {}
        for k, v in args.items():
            out[k] = _check(k, v, props[k])
        return out

    def __call__(self, args):
        return self.func(**self.validate(args))


def _check(name, value, spec):
    t = spec.get("type")
    ok = {
        "string": isinstance(value, str),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "number": isinstance(value, (int, float)) and not isinstance(value, bool),
        "boolean": isinstance(value, bool),
        "array": isinstance(value, list),
        "object": isinstance(value, dict),
        None: True,
    }[t]
    if not ok:
        raise ToolError(f"argument '{name}' must be of type {t}, got {type(value).__name__}")
    if "enum" in spec and value not in spec["enum"]:
        raise ToolError(f"argument '{name}' must be one of {spec['enum']}")
    if t == "array" and "items" in spec:
        for i, item in enumerate(value):
            _check(f"{name}[{i}]", item, spec["items"])
    return value


def _json_type(annotation) -> dict:
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)
    if origin is typing.Literal:
        return {"type": _PY_TO_JSON[type(args[0])], "enum": list(args)}
    if origin in (list, typing.List):
        spec = {"type": "array"}
        if args:
            spec["items"] = _json_type(args[0])
        return spec
    if origin is typing.Union and type(None) in args:  # Optional[X]
        return _json_type(next(a for a in args if a is not type(None)))
    if annotation in _PY_TO_JSON:
        return {"type": _PY_TO_JSON[annotation]}
    return {}


def _param_docs(doc: str) -> dict:
    """Read 'name: description' lines from an Args: section of a docstring."""
    out, in_args = {}, False
    for line in doc.splitlines():
        s = line.strip()
        if s.lower() in ("args:", "arguments:", "parameters:"):
            in_args = True
            continue
        if in_args:
            m = re.match(r"(\w+)\s*(?:\([^)]*\))?:\s*(.+)", s)
            if m:
                out[m.group(1)] = m.group(2)
            elif not s:
                in_args = False
    return out


def make_tool(func, name=None, needs_approval=False) -> Tool:
    doc = inspect.getdoc(func) or ""
    summary = doc.split("\n\n")[0].replace("\n", " ").strip() or func.__name__
    pdocs = _param_docs(doc)
    hints = typing.get_type_hints(func)
    props, required = {}, []
    for p in inspect.signature(func).parameters.values():
        spec = _json_type(hints.get(p.name, str))
        if p.name in pdocs:
            spec["description"] = pdocs[p.name]
        props[p.name] = spec
        if p.default is inspect.Parameter.empty:
            required.append(p.name)
    schema = {"type": "object", "properties": props, "required": required, "additionalProperties": False}
    return Tool(name or func.__name__, summary, func, schema, needs_approval)


@dataclass
class Registry:
    tools: dict = field(default_factory=dict)

    def register(self, func=None, *, name=None, needs_approval=False):
        """Use as @registry.register or @registry.register(needs_approval=True)."""
        def wrap(f):
            t = make_tool(f, name, needs_approval)
            self.tools[t.name] = t
            return f
        return wrap(func) if func else wrap

    def add(self, tool: Tool):
        self.tools[tool.name] = tool

    def definitions(self):
        return [t.definition() for t in self.tools.values()]

    def __contains__(self, name):
        return name in self.tools

    def __getitem__(self, name):
        return self.tools[name]
