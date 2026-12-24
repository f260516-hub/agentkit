"""Built-in tools: a safe calculator, a sandboxed workspace and a scratchpad.

None of them can reach outside what they are given: the calculator evaluates a
whitelisted arithmetic subset of Python's AST, and file tools resolve every path
inside one workspace directory and refuse anything that escapes it.
"""
from __future__ import annotations

import ast
import math
import operator
import os
from pathlib import Path

from .tools import Registry, ToolError

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {n: getattr(math, n) for n in ["sqrt", "log", "log10", "log2", "exp", "sin", "cos", "tan", "asin", "acos",
                                         "atan", "floor", "ceil", "factorial", "gcd", "comb", "perm", "hypot", "radians", "degrees"]}
_FUNCS.update(abs=abs, round=round, min=min, max=max)
_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}


def safe_eval(expr: str):
    """Evaluate arithmetic without eval(): only numbers, operators and math functions."""
    if len(expr) > 500:
        raise ToolError("expression too long")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ToolError("exponent too large")
            return _BIN[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Name) and node.id in _CONSTS:
            return _CONSTS[node.id]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ToolError(f"unsupported expression element: {ast.dump(node)[:60]}")

    try:
        tree = ast.parse(expr.replace("^", "**"), mode="eval")
    except SyntaxError as e:
        raise ToolError(f"could not parse expression: {e.msg}")
    try:
        return ev(tree)
    except ZeroDivisionError:
        raise ToolError("division by zero")
    except (ValueError, OverflowError) as e:
        raise ToolError(f"math error: {e}")


class Workspace:
    """A directory the agent may read and write, and nothing outside it."""

    def __init__(self, root, max_bytes=200_000):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes

    def resolve(self, path: str) -> Path:
        p = (self.root / path).resolve()
        if p != self.root and self.root not in p.parents:
            raise ToolError(f"path '{path}' is outside the workspace")
        return p


def default_registry(workspace=None, notes=None) -> Registry:
    reg = Registry()
    ws = Workspace(workspace) if workspace is not None else None
    notes = notes if notes is not None else []

    @reg.register
    def calculator(expression: str) -> str:
        """Evaluate an arithmetic expression exactly as written, e.g. '(17*23) + sqrt(2)'.

        Args:
            expression: Arithmetic using + - * / // % ** and functions like sqrt, log, sin, factorial.
        """
        value = safe_eval(expression)
        if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
            value = int(value)
        return str(value)

    @reg.register
    def take_note(text: str) -> str:
        """Save a short note to the scratchpad for later steps of this task.

        Args:
            text: The note to remember.
        """
        notes.append(text)
        return f"saved note {len(notes)}"

    @reg.register
    def read_notes() -> str:
        """Read every note saved on the scratchpad so far."""
        return "\n".join(f"{i + 1}. {n}" for i, n in enumerate(notes)) or "(no notes yet)"

    if ws is not None:
        @reg.register
        def list_files(directory: str = ".") -> str:
            """List files in the workspace, with sizes in bytes.

            Args:
                directory: Folder inside the workspace to list.
            """
            base = ws.resolve(directory)
            if not base.is_dir():
                raise ToolError(f"'{directory}' is not a folder")
            rows = []
            for dirpath, dirnames, filenames in os.walk(base):
                dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
                for f in sorted(filenames):
                    full = Path(dirpath) / f
                    rows.append(f"{full.relative_to(ws.root).as_posix()}  {full.stat().st_size}")
            return "\n".join(rows) or "(empty)"

        @reg.register
        def read_file(path: str, start_line: int = 1, max_lines: int = 400) -> str:
            """Read a text file from the workspace, with line numbers.

            Args:
                path: File path relative to the workspace.
                start_line: First line to show (1-based).
                max_lines: How many lines to show at most.
            """
            p = ws.resolve(path)
            if not p.is_file():
                raise ToolError(f"no such file: {path}")
            if p.stat().st_size > ws.max_bytes * 10:
                raise ToolError("file too large to read")
            lines = p.read_text(errors="replace").splitlines()
            chunk = lines[max(start_line - 1, 0): max(start_line - 1, 0) + max_lines]
            body = "\n".join(f"{start_line + i:5d}  {line}" for i, line in enumerate(chunk))
            more = len(lines) - (start_line - 1 + len(chunk))
            return body + (f"\n… {more} more lines" if more > 0 else "")

        @reg.register(needs_approval=True)
        def write_file(path: str, content: str) -> str:
            """Create or overwrite a text file in the workspace.

            Args:
                path: File path relative to the workspace.
                content: The full new contents of the file.
            """
            if len(content.encode()) > ws.max_bytes:
                raise ToolError(f"content is larger than {ws.max_bytes} bytes")
            p = ws.resolve(path)
            p.parent.mkdir(parents=True, exist_ok=True)
            existed = p.exists()
            p.write_text(content)
            return f"{'overwrote' if existed else 'created'} {path} ({len(content)} characters)"

        @reg.register
        def search_files(pattern: str, directory: str = ".") -> str:
            """Find lines containing a text pattern (case-insensitive) in workspace files.

            Args:
                pattern: Text to look for.
                directory: Folder inside the workspace to search.
            """
            base, needle, hits = ws.resolve(directory), pattern.lower(), []
            for p in sorted(base.rglob("*")):
                if p.is_file() and p.stat().st_size < ws.max_bytes:
                    for n, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
                        if needle in line.lower():
                            hits.append(f"{p.relative_to(ws.root).as_posix()}:{n}: {line.strip()[:200]}")
                            if len(hits) >= 100:
                                return "\n".join(hits) + "\n… stopped at 100 matches"
            return "\n".join(hits) or "no matches"

    return reg
