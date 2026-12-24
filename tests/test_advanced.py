import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from agentkit import Agent, Registry, ScriptedBackend, default_registry  # noqa: E402
from agentkit import bench  # noqa: E402
from agentkit.builtin import Workspace  # noqa: E402
from agentkit.demos import team_demo  # noqa: E402
from agentkit.memory import MemoryStore, memory_tools, stem  # noqa: E402
from agentkit.multiagent import Member, Team  # noqa: E402
from agentkit.planning import PlanExecuteReflect, parse_plan_text  # noqa: E402
from agentkit.sandbox import python_tool, run_python  # noqa: E402
from agentkit.tracing import Tracer, load_trace  # noqa: E402

FACTS = ["The production database runs PostgreSQL 16 on db1.internal",
         "Deployment happens every Friday at 5pm via GitHub Actions",
         "The staging server is staging.example.com",
         "Our API rate limit is 100 requests per minute per key",
         "Aoun prefers concise answers"]


class MemoryTests(unittest.TestCase):
    def store(self, **kw):
        s = MemoryStore(**kw)
        for f in FACTS:
            s.add(f)
        return s

    def test_retrieval_finds_the_right_fact(self):
        s = self.store()
        cases = {"when do we deploy?": "Deployment", "postgres version": "PostgreSQL", "staging host": "staging",
                 "rate limits": "rate limit"}
        for query, expect in cases.items():
            hits = s.search(query, k=3)
            self.assertTrue(hits and expect in hits[0].text, (query, [h.text for h in hits]))
        self.assertEqual(s.search("weather tomorrow"), [])            # unrelated: nothing, not noise
        self.assertEqual(stem("deployment"), "deploy")

    def test_recency_breaks_ties_and_tags_filter(self):
        clock = [1_000_000.0]
        s = MemoryStore(now=lambda: clock[0])
        s.add("The office wifi password changed to plum", ["office"])
        clock[0] += 90 * 86400
        s.add("The office wifi password changed to peach", ["office"])
        hits = s.search("office wifi password")
        self.assertIn("peach", hits[0].text)                          # newer fact first
        self.assertEqual(s.search("wifi", tag="home"), [])

    def test_persistence_and_tools(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "mem.db")
            reg = memory_tools(Registry(), MemoryStore(path))
            self.assertIn("#1", reg["remember"]({"text": "Staging API port is 8443", "tags": ["infra"]}))
            reg2 = memory_tools(Registry(), MemoryStore(path))          # a new process would see the same data
            self.assertIn("8443", reg2["recall"]({"query": "staging port"}))
            self.assertTrue(reg2["forget"].needs_approval)
            self.assertEqual(reg2["forget"]({"memory_id": 1}), "forgotten")
            self.assertEqual(reg2["recall"]({"query": "staging port"}), "nothing relevant in memory")


class SandboxTests(unittest.TestCase):
    def test_runs_code_and_returns_output_and_files(self):
        r = run_python("import json, statistics\nprint(statistics.median([3, 1, 2]))\nopen('out.json','w').write(json.dumps([1]))",
                       {"in.txt": "x"})
        self.assertEqual((r.stdout.strip(), r.exit_code, r.files), ("2", 0, {"out.json": 3}))

    def test_blocks_escapes(self):
        cases = {"import socket; socket.create_connection(('1.1.1.1', 80), timeout=1)": "socket.connect",
                 "import subprocess; subprocess.run(['ls'])": "subprocess",
                 "import os; os.system('id')": "os.system",
                 "open('/etc/hostname').read()": "reading",
                 "open('../escape.txt', 'w').write('x')": "writing outside"}
        for code, msg in cases.items():
            r = run_python(code)
            self.assertNotEqual(r.exit_code, 0, code)
            self.assertIn(msg, r.stderr, code)

    def test_timeout_kills_runaway_code(self):
        t = time.perf_counter()
        r = run_python("while True: pass", timeout=1.5, cpu_seconds=10)
        self.assertTrue(r.timed_out)
        self.assertLess(time.perf_counter() - t, 5)

    def test_tool_copies_workspace_files_in(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, "nums.txt").write_text("4\n5\n6\n")
            reg = python_tool(Registry(), Workspace(d))
            out = reg["run_python_code"]({"code": "print(sum(int(x) for x in open('nums.txt')))", "input_files": ["nums.txt"]})
            self.assertTrue(out.startswith("15"))
            with self.assertRaises(Exception):
                reg["run_python_code"]({"code": "print(1)", "input_files": ["../x"]})


class TracingTests(unittest.TestCase):
    def test_agent_run_produces_a_span_tree(self):
        tracer = Tracer()
        reg = default_registry()
        r = Agent(ScriptedBackend([[("calculator", {"expression": "2+2"}), ("calculator", {"expression": "1/0"})], "4"]), reg, tracer=tracer).run("x")
        self.assertEqual(r.status, "done")
        kinds = [(s.kind, s.name) for s in tracer.spans]
        self.assertEqual(kinds[0], ("run", "agent:agent"))
        self.assertEqual([k for k, _ in kinds].count("model"), 2)
        tools = [s for s in tracer.spans if s.kind == "tool"]
        self.assertEqual([t.status for t in tools], ["ok", "error"])
        self.assertTrue(all(s.parent == tracer.spans[0].id for s in tracer.spans[1:]))
        self.assertEqual(tracer.totals()["tool_errors"], 1)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.json")
            tracer.to_json(p, meta={"title": "t"})
            data = load_trace(p)
        self.assertEqual(len(data["spans"]), len(tracer.spans))
        self.assertTrue(all(s["end_ms"] >= s["start_ms"] for s in data["spans"]))

    def test_parallel_tools_run_concurrently_and_keep_order(self):
        reg = Registry()

        @reg.register
        def slow(n: int) -> str:
            """Sleep a little and echo."""
            time.sleep(0.3)
            return str(n)

        t = time.perf_counter()
        r = Agent(ScriptedBackend([[("slow", {"n": i}) for i in range(4)], "done"]), reg, parallel_tools=4).run("x")
        self.assertLess(time.perf_counter() - t, 0.9)                 # 4 x 0.3s ran side by side
        self.assertEqual([b["content"] for b in r.messages[2]["content"]], ["0", "1", "2", "3"])


class TeamTests(unittest.TestCase):
    def test_delegation_nests_traces_and_reports_failures(self):
        lead = ScriptedBackend([[("delegate", {"member": "calc", "task": "6*7"}), ("delegate", {"member": "nobody", "task": "x"})],
                                lambda m: "results: " + " | ".join(b["content"] for b in m[-1]["content"])])
        calc = ScriptedBackend([[("calculator", {"expression": "6*7"})], lambda m: m[-1]["content"][0]["content"]])
        team = Team(lead, [Member("calc", "does arithmetic", calc, default_registry())])
        r = team.run("compute")
        self.assertEqual(r.status, "done")
        self.assertIn("42", r.answer)
        self.assertIn("must be one of ['calc']", r.answer)      # schema validation rejects unknown members
        runs = [s for s in team.tracer.spans if s.kind == "run"]
        self.assertEqual([s.name for s in runs], ["agent:lead", "agent:calc"])
        delegate_span = next(s for s in team.tracer.spans if s.name == "delegate" and s.status == "ok")
        self.assertEqual(runs[1].parent, delegate_span.id)            # the member's run sits under the tool call
        self.assertEqual(team.delegations[0]["answer"], "42")
        schema = team.lead_registry["delegate"].schema
        self.assertEqual(schema["properties"]["member"]["enum"], ["calc"])

    def test_member_that_stops_is_an_error_for_the_lead(self):
        lead = ScriptedBackend([[("delegate", {"member": "slow", "task": "loop"})], lambda m: m[-1]["content"][0]["content"]])
        looping = ScriptedBackend([[("calculator", {"expression": "1+1"})]] * 5)
        team = Team(lead, [Member("slow", "never finishes", looping, default_registry(), max_steps=2)])
        r = team.run("x")
        self.assertIn("stopped without finishing (max_steps)", r.answer)

    def test_team_demo(self):
        r, tracer, tmp = team_demo()
        self.assertEqual(r.status, "done")
        self.assertIn("East: 1189.44".replace(": ", " | "), (tmp / "report.md").read_text())
        self.assertEqual([d["member"] for d in r.delegations], ["analyst", "writer"])
        self.assertIn("sorted by revenue", r.delegations[1]["task"])   # the remembered preference reached the writer


class PlanningTests(unittest.TestCase):
    def test_reflection_retries_with_the_critique(self):
        b = ScriptedBackend([
            [("submit_plan", {"steps": ["compute 6*7"]})], [("calculator", {"expression": "6*7"})], "It is 42.",
            "The answer is 41.",
            [("submit_verdict", {"passed": False, "critique": "6*7 is 42, not 41"})],
            [("submit_plan", {"steps": ["compute 6*7 again", "state the result"]})],
            [("calculator", {"expression": "6*7"})], "42.", "Result stated.",
            "The answer is 42.",
            [("submit_verdict", {"passed": True, "critique": ""})],
        ])
        r = PlanExecuteReflect(b, default_registry()).run("What is 6*7?")
        self.assertEqual((r.status, r.answer), ("done", "The answer is 42."))
        self.assertEqual([x.passed for x in r.rounds], [False, True])
        self.assertEqual(len(r.rounds[1].plan), 2)
        replan_prompt = next(c for c in b.calls if c["tools"] and c["tools"][0]["name"] == "submit_plan" and "rejected" in c["messages"][0]["content"])
        self.assertIn("6*7 is 42, not 41", replan_prompt["messages"][0]["content"])
        self.assertGreater(r.usage["input_tokens"], 0)

    def test_gives_up_after_max_rounds_and_parses_prose_plans(self):
        b = ScriptedBackend(["1. look\n2. answer", "seen", "done", "final",
                             [("submit_verdict", {"passed": False, "critique": "wrong"})]])
        r = PlanExecuteReflect(b, default_registry(), max_rounds=1).run("x")
        self.assertEqual(r.status, "unverified")
        self.assertEqual(r.rounds[0].plan, ["look", "answer"])
        self.assertEqual(parse_plan_text("- a\n- b\n* c"), ["a", "b", "c"])


class BenchTests(unittest.TestCase):
    def test_reference_solutions_pass_and_null_agent_fails(self):
        ref = bench.summarise(bench.run_bench(bench.reference_backend))
        self.assertEqual(ref["pass@1"], 1.0, [k for k, v in ref["tasks"].items() if v["passed"] < v["runs"]])
        self.assertEqual(ref["runs"], 16)
        self.assertEqual(len(ref["categories"]), 7)
        null = bench.summarise(bench.run_bench(bench.null_backend))
        self.assertEqual(null["pass@1"], 0.0)

    def test_statistics(self):
        self.assertEqual(bench.wilson(0, 0), (0.0, 0.0))
        lo, hi = bench.wilson(8, 10)
        self.assertTrue(0.49 < lo < 0.5 and 0.94 < hi < 0.95)
        self.assertAlmostEqual(bench.pass_at_k(5, 1, 1), 0.2)
        self.assertAlmostEqual(bench.pass_at_k(5, 1, 5), 1.0)
        self.assertAlmostEqual(bench.pass_at_k(4, 2, 2), 1 - (2 / 4) * (1 / 3))

    def test_markdown_report(self):
        md = bench.markdown(bench.summarise(bench.run_bench(bench.reference_backend, only={"modpow", "fix-bug"})), "ref")
        self.assertIn("pass@1 **100%**", md)
        self.assertIn("| fix-bug | code | 1/1 |", md)


class PolicyTests(unittest.TestCase):
    def test_first_matching_rule_decides_and_everything_is_logged(self):
        from agentkit.policy import Policy, Rule, guard
        asked = []
        policy = Policy([Rule("read_*", "allow"), Rule("write_file", "allow", when={"path": r"^reports/"}),
                         Rule("write_file", "deny", reason="writes only in reports/"), Rule("calculator", "ask")],
                        default="deny", ask=lambda n, a: asked.append(n) or True, max_calls={"read_*": 2})
        self.assertTrue(policy("read_file", {"path": "a"}))
        self.assertTrue(policy("write_file", {"path": "reports/q1.md", "content": ""}))
        self.assertFalse(policy("write_file", {"path": "src/x.py", "content": ""}))
        self.assertTrue(policy("calculator", {"expression": "1"}))
        self.assertFalse(policy("send_email", {}))                     # default
        self.assertTrue(policy("read_file", {"path": "b"}))
        self.assertFalse(policy("read_file", {"path": "c"}))            # cap of 2 reached
        self.assertEqual(asked, ["calculator"])
        self.assertEqual([e["why"] for e in policy.log][2], "writes only in reports/")
        with tempfile.TemporaryDirectory() as d:
            reg = guard(default_registry(d), policy)
            r = Agent(ScriptedBackend([[("write_file", {"path": "src/x.py", "content": "x"}), ("write_file", {"path": "reports/a.md", "content": "y"})], "ok"]),
                      reg, approve=policy).run("x")
            self.assertFalse(Path(d, "src/x.py").exists())
            self.assertTrue(Path(d, "reports/a.md").exists())
            self.assertIn("declined", r.messages[2]["content"][0]["content"])


class ViewerTests(unittest.TestCase):
    def test_example_trace_is_valid_and_viewer_reads_it(self):
        root = Path(__file__).resolve().parent.parent
        data = load_trace(root / "docs" / "example-trace.json")
        ids = {s["id"] for s in data["spans"]}
        self.assertTrue(all(s["parent"] is None or s["parent"] in ids for s in data["spans"]))
        html = (root / "viewer.html").read_text()
        self.assertIn("docs/example-trace.json", html)
        self.assertIn("esc(", html)                                    # span text is escaped before display


if __name__ == "__main__":
    unittest.main()
