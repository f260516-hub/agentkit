"""Command line: run an agent on a task, or watch an offline demo.

    python -m agentkit "What is 2**64 / 7?"
    python -m agentkit --workspace ./notes "Summarise every file into summary.md"
    python -m agentkit --demo          # offline, no API key: a scripted run of the same loop
"""
from __future__ import annotations

import argparse
import csv
import io
import shutil
import sys
import tempfile
from pathlib import Path

from .agent import Agent
from .backends import DEFAULT_MODEL, AnthropicBackend, ScriptedBackend
from .builtin import Workspace, default_registry

DIM, BOLD, CYAN, GREEN, RED, YELLOW, END = ("\033[2m", "\033[1m", "\033[36m", "\033[32m", "\033[31m", "\033[33m", "\033[0m") if sys.stdout.isatty() else ("",) * 7


def printer(event):
    d = event.data
    if event.kind == "model" and d["text"] and d["stop_reason"] == "tool_use":
        print(f"{DIM}[{event.step}] {d['text']}{END}")
    elif event.kind == "tool_call":
        args = ", ".join(f"{k}={v!r}" if len(repr(v)) < 60 else f"{k}=<{len(str(v))} chars>" for k, v in d["input"].items())
        print(f"{CYAN}[{event.step}] → {d['name']}({args}){END}")
    elif event.kind == "tool_result":
        first = d["content"].splitlines()[0] if d["content"] else ""
        more = d["content"].count("\n")
        colour = RED if d["is_error"] else DIM
        print(f"{colour}      ← {first[:100]}{f'  (+{more} lines)' if more else ''}{END}")
    elif event.kind == "denied":
        print(f"{YELLOW}      ✗ declined{END}")
    elif event.kind == "final":
        print(f"\n{GREEN}{BOLD}{d['text']}{END}")
    elif event.kind == "stopped":
        print(f"\n{RED}stopped: {d.get('reason') or d.get('status')}{END}")


def ask(name, args):
    preview = "\n".join(f"    {k}: {str(v)[:300]}" for k, v in args.items())
    reply = input(f"{YELLOW}Allow {name}?\n{preview}\n[y/N] {END}")
    return reply.strip().lower() in ("y", "yes")


def demo_script():
    """A scripted 'model' that still works from real tool output: it reads the CSV the
    tool returns, builds one calculator expression per region and writes the report."""
    state = {}

    def after_read(messages):
        text = messages[-1]["content"][0]["content"]
        rows = [line.split("  ", 1)[1] for line in text.splitlines() if "  " in line and line.strip()[0].isdigit()]
        by_region = {}
        for r in csv.DictReader(io.StringIO("\n".join(rows))):
            by_region.setdefault(r["region"], []).append(f"{r['units']}*{r['unit_price']}")
        state["regions"] = list(by_region)
        return [("calculator", {"expression": " + ".join(terms)}) for terms in by_region.values()]

    def after_calc(messages):
        values = [b["content"] for b in messages[-1]["content"]]
        state["totals"] = dict(zip(state["regions"], (float(v) for v in values)))
        body = "\n".join(f"{k}: {v:.2f}" for k, v in sorted(state["totals"].items(), key=lambda kv: -kv[1]))
        return [("write_file", {"path": "totals.md", "content": "# Revenue by region, November 2026\n\n" + body + "\n"})]

    def final(messages):
        best = max(state["totals"], key=state["totals"].get)
        return f"Done. I wrote totals.md. {best} sold the most ({state['totals'][best]:.2f}); total revenue was {sum(state['totals'].values()):.2f}."

    return [
        [("read_file", {"path": "sales.xlsx"})],          # a deliberate wrong guess, to show error recovery
        [("list_files", {})],
        [("read_file", {"path": "sales.csv"})],
        after_read,
        after_calc,
        final,
    ]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="agentkit", description="Run a tool-using Claude agent from the terminal.")
    ap.add_argument("task", nargs="?", help="what the agent should do")
    ap.add_argument("--workspace", help="folder the agent may read and write (file tools are off without it)")
    ap.add_argument("--memory", help="SQLite file for long-term memory (remember / recall tools)")
    ap.add_argument("--python", action="store_true", help="add the sandboxed run_python_code tool")
    ap.add_argument("--plan", action="store_true", help="plan, execute step by step, then self-review")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--yes", action="store_true", help="approve file writes without asking")
    ap.add_argument("--transcript", help="save every event to this JSONL file")
    ap.add_argument("--trace", help="save the span tree to this JSON file (open it in viewer.html)")
    ap.add_argument("--demo", nargs="?", const="loop", choices=["loop", "team"], help="offline scripted demo, no API key needed")
    args = ap.parse_args(argv)

    if args.demo == "team":
        from .demos import team_demo
        print(f"{BOLD}Task:{END} Analyse November's sales and write report.md the way I like it.\n"
              f"{DIM}(offline demo: scripted models drive a real lead agent, an analyst with a Python sandbox, a writer, and memory){END}\n")
        result, tracer, tmp = team_demo(on_event=team_printer)
        print(f"\n{DIM}{(tmp / 'report.md').read_text()}{END}")
        t = tracer.totals()
        print(f"{DIM}{result.status} · {t['model_calls']} model calls · {t['tool_calls']} tool calls · {t['input_tokens']} in / {t['output_tokens']} out tokens{END}")
        if args.trace:
            tracer.to_json(args.trace, meta={"title": "team demo"})
            print(f"{DIM}trace saved to {args.trace}; open it in viewer.html{END}")
        return 0 if result.status == "done" else 1

    if args.demo:
        tmp = Path(tempfile.mkdtemp(prefix="agentkit-demo-"))
        shutil.copytree(Path(__file__).resolve().parent.parent / "examples" / "workspace", tmp, dirs_exist_ok=True)
        task = "Compute revenue per region from sales.csv and write a short report to totals.md."
        print(f"{BOLD}Task:{END} {task}\n{DIM}(offline demo: a scripted model drives the real loop and real tools in {tmp}){END}\n")
        agent = Agent(ScriptedBackend(demo_script()), default_registry(tmp), on_event=printer, approve=lambda n, a: True)
        result = agent.run(task)
        print(f"\n{DIM}{(tmp / 'totals.md').read_text()}{END}")
        tracer = agent.tracer
    else:
        if not args.task:
            ap.error("give a task, or use --demo")
        registry = default_registry(args.workspace)
        if args.python:
            from .sandbox import python_tool
            python_tool(registry, Workspace(args.workspace) if args.workspace else None)
        if args.memory:
            from .memory import MemoryStore, memory_tools
            memory_tools(registry, MemoryStore(args.memory))
        backend = AnthropicBackend(args.model, args.effort)
        approve = (lambda n, a: True) if args.yes else ask
        if args.plan:
            from .planning import PlanExecuteReflect
            controller = PlanExecuteReflect(backend, registry, approve=approve, on_event=printer)
            presult = controller.run(args.task)
            for i, rnd in enumerate(presult.rounds, 1):
                print(f"{DIM}round {i}: plan {rnd.plan} · review {'passed' if rnd.passed else 'failed: ' + rnd.critique}{END}")
            print(f"\n{GREEN}{BOLD}{presult.answer}{END}")
            u, tracer = presult.usage, controller.tracer
            print(f"{DIM}{presult.status} · {u['input_tokens']} in / {u['output_tokens']} out tokens{END}")
            if args.trace:
                tracer.to_json(args.trace, meta={"title": args.task[:80]})
            return 0 if presult.status == "done" else 1
        agent = Agent(backend, registry, max_steps=args.max_steps, on_event=printer, approve=approve)
        result = agent.run(args.task)
        tracer = agent.tracer
    u = result.usage
    print(f"{DIM}{result.status} · {result.steps} steps · {u['input_tokens']} in / {u['output_tokens']} out tokens{END}")
    if args.transcript:
        result.save_transcript(args.transcript)
    if args.trace:
        tracer.to_json(args.trace, meta={"title": (args.task or "demo")[:80]})
    return 0 if result.status == "done" else 1


def team_printer(event):
    if event.kind in ("tool_call", "tool_result", "denied"):
        prefix = f"{DIM}{event.data.get('agent', ''):>8}{END} "
        print(prefix, end="")
    if event.kind in ("final",) and event.data.get("agent") != "lead":
        return
    printer(event)


if __name__ == "__main__":
    sys.exit(main())
