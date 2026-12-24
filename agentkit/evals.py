"""A small evaluation suite: tasks with automatic checks, run in throwaway workspaces.

    python -m agentkit.evals                  # run against Claude (needs credentials)
    python -m agentkit.evals --model claude-sonnet-5-6 --effort low

Each task sets up files, gives the agent a prompt, and checks the outcome from the
final answer and the files left behind, never from how the agent got there.
"""
from __future__ import annotations

import argparse
import csv
import io
import re
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .agent import Agent
from .builtin import default_registry

SALES = (Path(__file__).resolve().parent.parent / "examples" / "workspace" / "sales.csv")


def region_totals(text: str) -> dict:
    totals = defaultdict(float)
    for row in csv.DictReader(io.StringIO(text)):
        totals[row["region"]] += int(row["units"]) * float(row["unit_price"])
    return {k: round(v, 2) for k, v in totals.items()}


def _numbers(s):
    return [float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*\.?\d*", s)]


@dataclass
class Task:
    name: str
    prompt: str
    files: dict
    check: object   # check(result, workspace_path) -> (passed: bool, detail: str)


def _check_arith(result, ws):
    want = (123456789 * 987654321) % 97
    ok = re.search(rf"\b{want}\b", result.answer) is not None
    return ok, f"expected {want}"


def _check_totals(result, ws):
    path = ws / "totals.md"
    if not path.exists():
        return False, "totals.md was not written"
    text = path.read_text()
    want = region_totals(SALES.read_text())
    for region, amount in want.items():
        line = next((l for l in text.splitlines() if region.lower() in l.lower()), "")
        if not any(abs(n - amount) < 0.01 for n in _numbers(line)):
            return False, f"{region} should be {amount:.2f}"
    return True, "all four regions correct"


def _check_config(result, ws):
    return "services/payments.ini" in result.answer or "payments.ini" in result.answer, "expected payments.ini"


def _check_todo(result, ws):
    path = ws / "done.txt"
    if not path.exists():
        return False, "done.txt was not written"
    got = [l.strip(" -*") for l in path.read_text().splitlines() if l.strip()]
    want = ["renew passport", "call the bank", "back up laptop"]
    ok = sorted(g.lower() for g in got) == sorted(want)
    return ok, f"expected {want}, got {got}"


TASKS = [
    Task("arithmetic", "What is (123456789 * 987654321) mod 97? Reply with just the number.", {}, _check_arith),
    Task("csv-totals", "sales.csv lists sales. Compute total revenue (units x unit_price) for each region and write "
                       "totals.md with one line per region in the form 'Region: amount' using two decimals.",
         {"sales.csv": SALES.read_text()}, _check_totals),
    Task("find-config", "One of the config files sets the request timeout to 0, which disables it. Which file is it?",
         {"services/web.ini": "[http]\ntimeout = 30\nretries = 3\n", "services/payments.ini": "[http]\nretries = 5\ntimeout = 0\n",
          "services/search.ini": "[http]\ntimeout = 10\n# timeout = 0 was the old default\n"}, _check_config),
    Task("todo-done", "todo.txt is a checklist. Write done.txt containing only the items marked [x], one per line, without the marker.",
         {"todo.txt": "[x] renew passport\n[ ] book dentist\n[x] call the bank\n[ ] fix bike\n[x] back up laptop\n"}, _check_todo),
]


def run_evals(make_backend, tasks=TASKS, max_steps=15, on_result=None):
    """make_backend(task) returns a fresh backend; writes are auto-approved inside the temp workspace."""
    rows = []
    for task in tasks:
        with tempfile.TemporaryDirectory() as d:
            ws = Path(d)
            for rel, content in task.files.items():
                (ws / rel).parent.mkdir(parents=True, exist_ok=True)
                (ws / rel).write_text(content)
            agent = Agent(make_backend(task), default_registry(ws), max_steps=max_steps, approve=lambda n, a: True)
            result = agent.run(task.prompt)
            passed, detail = task.check(result, ws) if result.status == "done" else (False, f"stopped: {result.status}")
            row = {"task": task.name, "passed": passed, "detail": detail, "steps": result.steps,
                   "tokens": result.usage["input_tokens"] + result.usage["output_tokens"]}
            rows.append(row)
            if on_result:
                on_result(row)
    return rows


def main(argv=None):  # pragma: no cover - needs an API key
    from .backends import AnthropicBackend, DEFAULT_MODEL
    ap = argparse.ArgumentParser(description="Run the agentkit eval suite against Claude.")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    args = ap.parse_args(argv)
    rows = run_evals(lambda t: AnthropicBackend(args.model, args.effort),
                     on_result=lambda r: print(f"{'PASS' if r['passed'] else 'FAIL'}  {r['task']:<12} steps={r['steps']:<3} tokens={r['tokens']:<7} {r['detail']}"))
    print(f"\n{sum(r['passed'] for r in rows)}/{len(rows)} passed")


if __name__ == "__main__":  # pragma: no cover
    main()
