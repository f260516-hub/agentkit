"""Offline demonstrations. Scripted models drive the real loop, tools, sandbox, memory and
tracer, so every mechanism can be watched without an API key. The scripts read real tool
output and build their next calls from it; nothing about the tools is faked."""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from .backends import ScriptedBackend
from .builtin import Workspace, default_registry
from .memory import MemoryStore, memory_tools
from .multiagent import Member, Team
from .sandbox import python_tool
from .tracing import Tracer

EXAMPLES = Path(__file__).resolve().parent.parent / "examples" / "workspace"
ANALYSIS = """import csv, json
from collections import defaultdict
rev, units = defaultdict(float), defaultdict(int)
for r in csv.DictReader(open('sales.csv')):
    rev[r['region']] += int(r['units']) * float(r['unit_price'])
    units[r['product']] += int(r['units'])
print(json.dumps({'revenue': {k: round(v, 2) for k, v in rev.items()}, 'units': dict(units)}))"""


def _last_result(messages, i=0):
    return messages[-1]["content"][i]["content"]


def team_demo(on_event=None):
    """A lead with an analyst (Python sandbox) and a writer (workspace files), plus memory."""
    tmp = Path(tempfile.mkdtemp(prefix="agentkit-team-"))
    shutil.copytree(EXAMPLES, tmp, dirs_exist_ok=True)
    ws = Workspace(tmp)
    store = MemoryStore()
    store.add("Aoun wants reports sorted by revenue, highest first, with a one-line takeaway at the top.", ["preferences"])
    store.add("The finance team's fiscal year starts in July.", ["finance"])
    tracer = Tracer()
    state = {}

    def lead_after_recall(m):
        state["pref"] = _last_result(m).split(") ", 1)[-1]
        return [("delegate", {"member": "analyst", "task": "In sales.csv, compute revenue (units x unit_price) per region and units per product. Return JSON."})]

    def lead_after_analysis(m):
        data = json.loads(_last_result(m))
        state["data"] = data
        return [("delegate", {"member": "writer", "task": "Write report.md for this sales data. House style: " + state["pref"] + "\nData: " + json.dumps(data)})]

    def lead_final(m):
        rev = state["data"]["revenue"]
        best = max(rev, key=rev.get)
        return f"report.md is written. {best} led with {rev[best]:.2f} in revenue out of {sum(rev.values()):.2f}."

    def writer_write(m):
        task = m[0]["content"]
        data = json.loads(task.split("Data: ", 1)[1])
        rev = sorted(data["revenue"].items(), key=lambda kv: -kv[1])
        top_product = max(data["units"], key=data["units"].get)
        body = (f"# November sales\n\n**Takeaway:** {rev[0][0]} brought in the most revenue; {top_product} sold the most units.\n\n"
                "| Region | Revenue |\n|---|---|\n" + "\n".join(f"| {k} | {v:.2f} |" for k, v in rev) + "\n")
        return [("write_file", {"path": "report.md", "content": body})]

    lead = ScriptedBackend([[("recall", {"query": "report preferences"})], lead_after_recall, lead_after_analysis, lead_final])
    analyst = ScriptedBackend([[("run_python_code", {"code": "print(open('sales.csv').read()[:120])", "input_files": ["sales.csv"]})],
                               [("run_python_code", {"code": ANALYSIS, "input_files": ["sales.csv"]})],
                               lambda m: _last_result(m).strip().splitlines()[0]])
    writer = ScriptedBackend([writer_write, "Wrote report.md, sorted by revenue with a takeaway line."])

    lead_tools = memory_tools(default_registry(), store)
    team = Team(lead, [
        Member("analyst", "Analyses data files with Python. Give it the file name and what to compute.", analyst, python_tool(default_registry(), ws)),
        Member("writer", "Writes and edits files in the workspace. Give it the content requirements and the data.", writer, default_registry(tmp)),
    ], lead_registry=lead_tools, approve=lambda n, a: True, on_event=on_event, tracer=tracer)
    result = team.run("Analyse November's sales in sales.csv and write a short report to report.md the way I like it.")
    return result, tracer, tmp
