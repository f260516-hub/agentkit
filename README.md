# agentkit

A small, readable framework for tool-using AI agents, built directly on the Claude Messages API. It is the part most agent libraries hide: the loop that asks the model what to do, runs the tools it picks, and feeds the results back until the job is done. About 800 lines, no framework magic, and every behaviour is covered by a test.

```
python -m agentkit --demo                                   # offline, no API key
python -m agentkit "What is 2**64 / 7, to 3 decimals?"
python -m agentkit --workspace ./notes "Read every file and write summary.md"
python -m agentkit.evals                                    # score the agent on the built-in tasks
```

To run against Claude: `pip install anthropic`, then `ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart`.

## What the demo shows

`--demo` drives the real loop and the real tools with a scripted model, so you can watch the mechanics without a key. The script still works from real tool output: it reads the CSV the tool returns and builds its calculator calls from those rows.

```
[1] → read_file(path='sales.xlsx')
      ← no such file: sales.xlsx
[2] → list_files()
      ← sales.csv  427
[3] → read_file(path='sales.csv')
      ←     1  date,region,product,units,unit_price  (+12 lines)
[4] → calculator(expression='12*24.50 + 4*89.99 + 8*39.00')
      ← 965.96
[4] → calculator(expression='7*39.00 + 20*24.50 + 2*89.99')
      ← 942.98
      …
[5] → write_file(path='totals.md', content=<92 chars>)
      ← created totals.md (92 characters)

Done. I wrote totals.md. East sold the most (1189.44); total revenue was 4206.83.
```

The wrong file name in step 1 is deliberate: the error goes back to the model as a tool result, and it recovers.

## Design

| Piece | File | What it does |
|---|---|---|
| Tool registry | `agentkit/tools.py` | Turns a typed Python function into a tool: JSON schema from the signature (including `Literal` enums, lists, defaults) and descriptions from the docstring. Every call is validated before the function runs. |
| Built-in tools | `agentkit/builtin.py` | A calculator that walks a whitelisted subset of Python's AST (no `eval`), a scratchpad, and file tools locked to one workspace folder. |
| Agent loop | `agentkit/agent.py` | Step limit, token budget, approval gate, error results, result truncation, repeated-call detection, live events and JSONL transcripts. |
| Backends | `agentkit/backends.py` | `AnthropicBackend` (official SDK) and `ScriptedBackend` (deterministic replay for tests and demos). |
| Evaluation | `agentkit/evals.py` | Four tasks in throwaway workspaces, checked from the final answer and the files left behind. |

### The loop follows the API's rules exactly

- The assistant's content is appended **unchanged**, so thinking blocks survive between turns.
- Every `tool_use` gets a `tool_result` with the matching id, and all results from one turn go back in **one** user message, which keeps parallel tool calls working.
- A failed call (bad arguments, unknown tool, a bug inside a tool) comes back with `is_error: true` instead of crashing the run.
- `pause_turn` is sent back to continue; `refusal`, `max_tokens` and other stops end the run with a clear status, and tool calls from those turns are never run.

### Safety by default

- Tools marked `needs_approval` (like `write_file`) run only if an `approve` callback says yes. With no callback they are **declined**, never run silently. The CLI asks you in the terminal.
- File tools resolve every path inside the workspace and refuse `../`, absolute paths and anything else that escapes it.
- The calculator cannot touch names, attributes, imports or huge exponents.

### Calling Claude

`AnthropicBackend` uses `claude-opus-5-6` with adaptive thinking, an explicit effort level (`--effort`, default `medium`), and server-side refusal fallbacks turned on, so a policy decline on one model is retried on another inside the same call. Credentials come from the SDK's normal lookup. Pass `fallbacks=False` to turn fallbacks off.

## Using it as a library

```python
from agentkit import Agent, AnthropicBackend, Registry

tools = Registry()

@tools.register
def weather(city: str, unit: str = "C") -> str:
    """Current weather for a city.

    Args:
        city: City name, e.g. "Lahore".
        unit: C or F.
    """
    return f"31°{unit}, clear"

agent = Agent(AnthropicBackend(), tools, on_event=print)
result = agent.run("Is it hot in Lahore right now?")
print(result.status, result.answer, result.usage)
```

## Tests

```
python -m unittest discover -s tests -v
```

15 tests: schema generation and validation, calculator escapes, the workspace sandbox, parallel results and id matching, error results, the approval gate, every stop condition, truncation, transcripts, the eval checkers (correct scripts pass, wrong ones fail), the offline demo, and a round trip through the real `anthropic` SDK against a local fake server that checks the exact request body, including that the thinking block is sent back unchanged.

## Honest limits

Tools run one after another, not concurrently. There is no context compaction, so a very long run will eventually hit the context window; the step limit and token budget are the guard rails. The eval suite is small and meant to catch regressions, not to rank models.

## Built with AI

This project was built openly with AI.

- **Aoun** chose the project, set the goals (a transparent agent loop, safe tools by default, real tests and evals) and directs the work.
- **Claude** (Anthropic's AI assistant) wrote the code, the tests and this README.
- Tests run on every push with GitHub Actions.

## License

MIT
