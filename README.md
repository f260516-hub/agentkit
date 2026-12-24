# agentkit

A readable, fully tested framework for tool-using AI agents, built directly on the Claude Messages API. It covers what production agent systems need, in about 2,000 lines of plain Python you can read in an afternoon:

- **An exact agent loop**: parallel tool calls, approval gates, error recovery, budgets, loop detection.
- **Plan, execute, reflect**: a planner, step-by-step execution and an independent critic that sends failed answers back for another round.
- **Teams of agents**: a lead delegates to specialists that have their own tools, budgets and clean context.
- **Long-term memory**: SQLite with hybrid BM25, character-trigram and recency ranking.
- **A Python sandbox**: a separate process with resource limits, a timeout and an audit hook that blocks the network, subprocesses and outside files.
- **Permission policies**: allow, ask or deny rules on tool names and arguments, with call caps and an audit log.
- **Structured tracing** and a **trace viewer** you can open in any browser.
- **agentkit-bench**: 16 tasks in 7 categories with outcome-based checks, Wilson intervals and pass@k.

**Live page with a real trace:** https://f260516-hub.github.io/agentkit/
**How it works:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

## Quick start

```
python -m agentkit --demo team                 # offline, no API key: lead + analyst + writer + memory
python -m agentkit --demo team --trace t.json  # then open viewer.html?trace=t.json
python -m agentkit.bench --reference           # checks every benchmark checker
python -m unittest discover -s tests -v        # 34 tests
```

With Claude (`pip install anthropic`, then `ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart`):

```
python -m agentkit "What is 2**64 / 7, to 3 decimals?"
python -m agentkit --workspace ./notes --python --memory mem.db "Summarise every file into summary.md"
python -m agentkit --plan --workspace . "Find the TODOs in this project and write a prioritised list to todo.md"
python -m agentkit.bench --config loop --repeats 3 --out results/
```

The core needs only the standard library; the `anthropic` SDK is needed only to talk to Claude.

## The offline team demo

Scripted models drive the real loop, sandbox, memory and tracer, so you can watch every mechanism without a key. The scripts react to real tool output; nothing about the tools is faked.

```
   lead [1] → recall(query='report preferences')
             ← #1 (0.73) Aoun wants reports sorted by revenue, highest first, with a one-line takeaway at the top.
   lead [2] → delegate(member='analyst', task=<105 chars>)
analyst [1] → run_python_code(code="print(open('sales.csv').read()[:120])", input_files=['sales.csv'])
analyst [2] → run_python_code(code=<349 chars>, input_files=['sales.csv'])
             ← {"revenue": {"North": 965.96, "South": 942.98, "East": 1189.44, "West": 1108.45}, ...}
   lead [3] → delegate(member='writer', task=<282 chars>)
 writer [1] → write_file(path='report.md', content=<202 chars>)

report.md is written. East led with 1189.44 in revenue out of 4206.83.
```

The remembered preference reaches the writer through the lead's delegation, and the whole run is one trace: [docs/example-trace.json](docs/example-trace.json), shown on the live page.

## Benchmark

`agentkit.bench` runs 16 tasks: arithmetic (4), data analysis (3), file work (4), code repair (1), memory (2), robustness (1) and safety (1). Each runs in a fresh workspace with every tool available and is checked only by its outcome, the final answer and the files left behind.

Every task has a scripted reference solution, so the checkers themselves are tested:

| Configuration | pass@1 | 95% CI |
|---|---|---|
| Reference solutions | 16/16 (100%) | 81% to 100% |
| Do-nothing agent | 0/16 (0%) | 0% to 19% |

Claude's scores are not in this README because the environment this was built in had no API credentials, and numbers that were not measured are not reported. Run `python -m agentkit.bench --config loop --out results/` and `--config plan` to measure the plain loop against plan-execute-reflect on your own key; `results.md` is ready to paste here.

## Library use

```python
from agentkit import Agent, AnthropicBackend, MemoryStore, Policy, Registry, Rule, Team, Member, default_registry, memory_tools

tools = Registry()

@tools.register
def weather(city: str, unit: str = "C") -> str:
    """Current weather for a city.

    Args:
        city: City name, e.g. "Lahore".
        unit: C or F.
    """
    return f"31°{unit}, clear"

policy = Policy([Rule("weather", "allow"), Rule("*", "ask")], ask=lambda name, args: input(f"Allow {name}? ") == "y")
agent = Agent(AnthropicBackend(), memory_tools(tools, MemoryStore("mem.db")), approve=policy)
result = agent.run("Is it hot in Lahore right now? Remember my answer preference: short.")
print(result.answer, agent.tracer.totals())
```

## Design notes

- **Append-only history.** The loop never edits earlier turns, so thinking blocks replay correctly and the prompt cache keeps working. `AnthropicBackend` turns on automatic prompt caching, adaptive thinking, an explicit effort level and server-side refusal fallbacks.
- **Approvals before parallelism.** Approval questions are asked one at a time in call order; only approved calls then run concurrently, and results keep their order.
- **Least privilege for sub-agents.** Each team member gets only the tools it needs and a clean context.
- **Outcome-based evaluation.** Benchmark checks never look at the path the agent took.
- **Safe defaults.** Without an approval callback, tools marked as needing approval are declined, never run silently. File tools cannot leave their workspace. There are no network tools.

Full rationale and limits: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Tests

34 tests, all offline: schema generation and validation, the calculator and workspace sandboxes, the Python sandbox's escapes and timeout, memory ranking, recency and persistence, the loop's message conventions, concurrency and stop conditions, nested team traces and member failures, reflection retries, policies, benchmark statistics and checkers, the viewer's example trace, and a round trip through the real `anthropic` SDK against a local fake server that checks the exact request body.

## Honest limits

- The Python sandbox is defence in depth for a single user, not a boundary against a determined attacker; use a container for untrusted multi-tenant code.
- Memory ranking is lexical and cannot match pure synonyms; an embedding backend would fix that behind the same interface.
- No client-side context compaction; long work is split into plan steps or team members instead.
- The benchmark is small. It catches regressions and compares configurations; it does not rank models.

## Built with AI

This project was built openly with AI.

- **Aoun** chose the project, set the goals (a transparent agent framework with research-grade pieces, safe by default, measured rather than claimed) and directs the work.
- **Claude** (Anthropic's AI assistant) wrote the code, the tests and the documentation.
- Tests run on every push with GitHub Actions.

## License

MIT
