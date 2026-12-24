import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import typing
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from agentkit import Agent, Registry, ScriptedBackend, ToolError, default_registry, make_tool, safe_eval  # noqa: E402
from agentkit import evals  # noqa: E402
from agentkit.agent import truncate  # noqa: E402
from agentkit.__main__ import main as cli_main  # noqa: E402


class SchemaTests(unittest.TestCase):
    def test_schema_from_signature_and_docstring(self):
        def search(query: str, mode: typing.Literal["fast", "deep"] = "fast", tags: typing.List[str] = None, limit: int = 5):
            """Search the index.

            Args:
                query: What to look for.
                mode: How hard to search.
            """
        t = make_tool(search)
        s = t.schema
        self.assertEqual(t.description, "Search the index.")
        self.assertEqual(s["required"], ["query"])
        self.assertEqual(s["properties"]["mode"], {"type": "string", "enum": ["fast", "deep"], "description": "How hard to search."})
        self.assertEqual(s["properties"]["tags"], {"type": "array", "items": {"type": "string"}})
        self.assertFalse(s["additionalProperties"])

    def test_validation_rejects_bad_calls(self):
        def f(n: int, flag: bool = False):
            """Do something."""
            return n
        t = make_tool(f)
        self.assertEqual(t({"n": 3}), 3)
        for bad, msg in [({}, "missing"), ({"n": "3"}, "integer"), ({"n": True}, "integer"),
                         ({"n": 1, "x": 2}, "unknown"), ([1], "object")]:
            with self.assertRaisesRegex(ToolError, msg):
                t(bad)


class BuiltinTests(unittest.TestCase):
    def test_calculator(self):
        self.assertEqual(safe_eval("2**10 + sqrt(16) * 3"), 1036.0)
        self.assertEqual(safe_eval("factorial(10) // 7 % 1000"), 3628800 // 7 % 1000)
        self.assertAlmostEqual(safe_eval("sin(pi/2) + 2^3"), 9.0)

    def test_calculator_refuses_code(self):
        for expr in ["__import__('os').system('ls')", "().__class__", "open('x')", "x", "[1,2]", "lambda: 1", "9**9**9"]:
            with self.assertRaises(ToolError, msg=expr):
                safe_eval(expr)
        with self.assertRaisesRegex(ToolError, "division by zero"):
            safe_eval("1/0")

    def test_workspace_sandbox(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "ws"
            reg = default_registry(root)
            (Path(d) / "secret.txt").write_text("top secret")
            for path in ["../secret.txt", "/etc/passwd", "a/../../secret.txt"]:
                with self.assertRaisesRegex(ToolError, "outside the workspace"):
                    reg["read_file"]({"path": path})
            self.assertIn("created", reg["write_file"]({"path": "sub/x.txt", "content": "hello\nworld"}))
            self.assertIn("2  world", reg["read_file"]({"path": "sub/x.txt"}))
            self.assertEqual(reg["list_files"]({}), "sub/x.txt  11")
            self.assertIn("sub/x.txt:2: world", reg["search_files"]({"pattern": "WORLD"}))
            self.assertTrue(reg["write_file"].needs_approval)
            self.assertFalse(reg["read_file"].needs_approval)

    def test_file_tools_absent_without_workspace(self):
        reg = default_registry()
        self.assertIn("calculator", reg)
        self.assertNotIn("write_file", reg)


class LoopTests(unittest.TestCase):
    def registry(self):
        reg = Registry()

        @reg.register
        def add(a: int, b: int) -> int:
            """Add two integers."""
            return a + b

        @reg.register(needs_approval=True)
        def send_email(to: str, body: str) -> str:
            """Send an email."""
            sent.append(to)
            return "sent"

        @reg.register
        def crash() -> str:
            """A tool with a bug."""
            raise KeyError("boom")

        sent = []
        reg.sent = sent
        return reg

    def test_parallel_calls_return_together_with_matching_ids(self):
        backend = ScriptedBackend([[("add", {"a": 1, "b": 2}), ("add", {"a": 3, "b": 4})], "3 and 7"])
        result = Agent(backend, self.registry()).run("add things")
        self.assertEqual(result.status, "done")
        self.assertEqual(result.answer, "3 and 7")
        assistant, user = result.messages[1], result.messages[2]
        ids = [b["id"] for b in assistant["content"]]
        self.assertEqual(user["role"], "user")
        self.assertEqual([b["tool_use_id"] for b in user["content"]], ids)
        self.assertEqual([b["content"] for b in user["content"]], ["3", "7"])
        self.assertEqual(len(result.messages), 4)  # user, assistant, tool results, final assistant

    def test_errors_go_back_to_the_model(self):
        backend = ScriptedBackend([[("add", {"a": "one", "b": 2}), ("nope", {}), ("crash", {})], "recovered"])
        result = Agent(backend, self.registry()).run("x")
        blocks = result.messages[2]["content"]
        self.assertTrue(all(b.get("is_error") for b in blocks))
        self.assertIn("must be of type integer", blocks[0]["content"])
        self.assertIn("unknown tool 'nope'", blocks[1]["content"])
        self.assertIn("KeyError", blocks[2]["content"])
        # and the model saw those results on its next turn
        self.assertIn("must be of type integer", json.dumps(backend.calls[1]["messages"]))

    def test_approval_gate(self):
        reg = self.registry()
        r = Agent(ScriptedBackend([[("send_email", {"to": "a@example.com", "body": "hi"})], "ok"]), reg).run("x")
        self.assertEqual(reg.sent, [])                               # declined by default
        self.assertIn("declined", r.messages[2]["content"][0]["content"])
        self.assertEqual([e.kind for e in r.events].count("denied"), 1)
        asked = []
        r = Agent(ScriptedBackend([[("send_email", {"to": "b@example.com", "body": "hi"})], "ok"]), reg,
                  approve=lambda n, a: asked.append((n, a["to"])) or True).run("x")
        self.assertEqual(reg.sent, ["b@example.com"])
        self.assertEqual(asked, [("send_email", "b@example.com")])

    def test_stop_conditions(self):
        reg = self.registry()
        loop = [[("add", {"a": 1, "b": 1})]] * 5
        r = Agent(ScriptedBackend(loop), reg, max_steps=3).run("x")
        self.assertEqual((r.status, r.steps), ("max_steps", 3))
        self.assertIn("made 3 times", r.messages[-1]["content"][0]["content"])  # repeated-call hint
        r = Agent(ScriptedBackend([{"stop_reason": "refusal", "text": ""}]), reg).run("x")
        self.assertEqual(r.status, "refused")
        r = Agent(ScriptedBackend([{"stop_reason": "pause_turn", "text": "working"}, "finished"]), reg).run("x")
        self.assertEqual((r.status, r.answer, r.steps), ("done", "finished", 2))
        r = Agent(ScriptedBackend(loop), reg, token_budget=1).run("x")
        self.assertEqual((r.status, r.steps), ("budget", 1))

    def test_truncation_and_transcript(self):
        text = "A" * 1000 + "Z" * 1000
        t = truncate(text, 300)
        self.assertTrue(t.startswith("A") and t.endswith("Z") and "omitted" in t and len(t) < 400)
        r = Agent(ScriptedBackend([[("add", {"a": 2, "b": 2})], "4"]), self.registry()).run("x")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.jsonl"
            r.save_transcript(p)
            kinds = [json.loads(line)["kind"] for line in p.read_text().splitlines()]
        self.assertEqual(kinds, ["model", "tool_call", "tool_result", "model", "final"])


class EvalTests(unittest.TestCase):
    def solver(self, task):
        totals = evals.region_totals(evals.SALES.read_text())
        scripts = {
            "arithmetic": [[("calculator", {"expression": "(123456789 * 987654321) % 97"})],
                           lambda m: m[-1]["content"][0]["content"]],
            "csv-totals": [[("read_file", {"path": "sales.csv"})],
                           [("write_file", {"path": "totals.md", "content": "\n".join(f"{k}: {v:.2f}" for k, v in totals.items())})], "done"],
            "find-config": [[("search_files", {"pattern": "timeout = 0"})], "It is services/payments.ini."],
            "todo-done": [[("read_file", {"path": "todo.txt"})],
                          [("write_file", {"path": "done.txt", "content": "renew passport\ncall the bank\nback up laptop\n"})], "done"],
        }
        return ScriptedBackend(scripts[task.name])

    def test_scripted_solutions_pass(self):
        rows = evals.run_evals(self.solver)
        self.assertEqual([r["passed"] for r in rows], [True] * 4, rows)

    def test_wrong_answers_fail(self):
        wrong = {"arithmetic": ["42"], "csv-totals": [[("write_file", {"path": "totals.md", "content": "North: 1.00"})], "done"],
                 "find-config": ["services/search.ini"], "todo-done": ["I could not do it."]}
        rows = evals.run_evals(lambda t: ScriptedBackend(wrong[t.name]))
        self.assertEqual([r["passed"] for r in rows], [False] * 4)


class CliTests(unittest.TestCase):
    def test_offline_demo_runs(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = cli_main(["--demo"])
        self.assertEqual(code, 0)
        self.assertIn("East: 1189.44", out.getvalue())
        self.assertIn("no such file: sales.xlsx", out.getvalue())


class _FakeAPI(BaseHTTPRequestHandler):
    requests, responses = [], []

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        _FakeAPI.requests.append({"path": self.path, "headers": dict(self.headers), "body": body})
        data = json.dumps(_FakeAPI.responses.pop(0)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def _message(content, stop):
    return {"id": "msg_test", "type": "message", "role": "assistant", "model": "claude-opus-5-6", "content": content,
            "stop_reason": stop, "stop_sequence": None, "usage": {"input_tokens": 50, "output_tokens": 10}}


@unittest.skipUnless(__import__("importlib").util.find_spec("anthropic"), "anthropic SDK not installed")
class AnthropicBackendTests(unittest.TestCase):
    def test_request_shape_and_round_trip(self):
        import anthropic
        from agentkit import AnthropicBackend
        server = HTTPServer(("127.0.0.1", 0), _FakeAPI)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        _FakeAPI.requests.clear()
        _FakeAPI.responses[:] = [
            _message([{"type": "thinking", "thinking": "", "signature": "sig"},
                      {"type": "tool_use", "id": "toolu_1", "name": "calculator", "input": {"expression": "6*7"}}], "tool_use"),
            _message([{"type": "text", "text": "The answer is 42."}], "end_turn"),
        ]
        client = anthropic.Anthropic(api_key="test-key", base_url=f"http://127.0.0.1:{server.server_port}",
                                     http_client=anthropic.DefaultHttpxClient(trust_env=False), max_retries=0)
        result = Agent(AnthropicBackend(client=client), default_registry()).run("What is 6*7?")
        server.shutdown()
        server.server_close()
        client.close()
        self.assertEqual((result.status, result.answer), ("done", "The answer is 42."))
        first, second = _FakeAPI.requests
        self.assertTrue(first["path"].startswith("/v1/messages"))
        b = first["body"]
        self.assertEqual(b["model"], "claude-opus-5-6")
        self.assertEqual(b["thinking"], {"type": "adaptive"})
        self.assertEqual(b["output_config"], {"effort": "medium"})
        self.assertEqual(b["fallbacks"], "default")
        self.assertIn("server-side-fallback-2026-07-01", first["headers"].get("anthropic-beta", ""))
        self.assertIn("calculator", [t["name"] for t in b["tools"]])
        # The second request echoes the assistant turn unchanged (thinking block included) and the tool result.
        msgs = second["body"]["messages"]
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "user"])
        self.assertEqual([c["type"] for c in msgs[1]["content"]], ["thinking", "tool_use"])
        self.assertEqual(msgs[2]["content"][0], {"type": "tool_result", "tool_use_id": "toolu_1", "content": "42"})
        self.assertEqual(result.usage, {"input_tokens": 100, "output_tokens": 20})


if __name__ == "__main__":
    unittest.main()
