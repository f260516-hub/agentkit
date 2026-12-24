# agentkit architecture

This document explains how the pieces fit, why each design choice was made, and where the limits are.

## The layers

```mermaid
flowchart TB
    subgraph Controllers
        A[Agent: the tool loop]
        P[PlanExecuteReflect]
        T[Team: lead + members]
    end
    subgraph Capabilities
        R[Registry: typed tools]
        S[Python sandbox]
        M[MemoryStore]
        W[Workspace file tools]
    end
    subgraph Cross-cutting
        G[Policy: allow / ask / deny]
        X[Tracer: span tree]
    end
    B[Backend: AnthropicBackend or ScriptedBackend]
    P --> A
    T --> A
    A --> B
    A --> R
    R --> S & M & W
    A -. approve .-> G
    A -. spans .-> X
```

Everything above the backend is model-independent. `Agent` only needs an object with `complete(system, messages, tools) -> Turn`, which is why every behaviour in the repository can be tested offline with `ScriptedBackend`, and why the same code runs against Claude through `AnthropicBackend`.

## The agent loop (`agent.py`)

One step is: ask the model, run the tools it called, append the results, repeat. The loop follows the Messages API conventions exactly, because breaking them silently degrades a model:

| Rule | Why it matters |
|---|---|
| Append the assistant content **unchanged** | Thinking blocks must be sent back as they came; editing history invalidates them and the prompt cache. The loop is append-only. |
| One `tool_result` per `tool_use`, same id | The API rejects a turn with a missing or mismatched result. |
| All results of a turn in **one** user message | Splitting them teaches the model to stop making parallel calls. |
| Errors as `is_error: true` results | The model can read the error and correct itself; a crashed run teaches nothing. |
| Only run tools when `stop_reason == "tool_use"` | Calls in a `max_tokens` or `refusal` turn may be cut off or should not run. |

Parallel calls run concurrently on a thread pool (`parallel_tools`, default 4). Approval questions are asked **first and one at a time**, in call order, so a person is never shown two prompts at once; only the approved calls then run in parallel, and results keep the original order.

Guard rails: a step limit, an optional token budget checked before each request, truncation of huge tool results (head and tail kept), and a note appended when the exact same call repeats three times, which breaks most loops without forcing a stop.

## Tools (`tools.py`, `builtin.py`)

A tool is a typed Python function. The schema comes from the signature (`Literal` becomes an enum, `list[str]` becomes an array of strings, defaults make a field optional) and descriptions from the docstring's `Args:` section. Every call is validated before the function runs: missing, unknown or wrongly typed arguments become a clear error message for the model.

The calculator walks a whitelist of AST nodes instead of calling `eval`, so names, attributes, imports, lambdas and huge exponents are refused. File tools resolve every path and refuse anything outside one workspace folder.

## The sandbox (`sandbox.py`)

Model-written Python runs in a separate process with four layers: isolated interpreter flags, an empty environment and a throwaway folder; POSIX resource limits (CPU, memory, file size, open files, no new processes); a wall-clock timeout that kills the whole process group; and a PEP 578 audit hook that refuses sockets, subprocesses, `os.system`, ctypes and file access outside the folder.

Honest limit: audit hooks are a strong guard against accidents and a reasonable one against casual misuse, but they are not a security boundary against a determined attacker. For untrusted multi-tenant workloads, run the sandbox inside a container or VM too.

## Memory (`memory.py`)

A SQLite table of short facts with tags and timestamps. Retrieval blends:

- **BM25** over lightly stemmed words (exact terms; rare words weigh more),
- **cosine similarity of hashed character trigrams** (spelling variants and word forms that BM25 misses),
- **recency** with a 30-day half-life.

Results below a relative cut-off are dropped, so an unrelated question returns nothing instead of noise. There is no embedding model on purpose: it runs anywhere, is deterministic, and the tests can pin its behaviour. The trade-off is that it cannot match pure synonyms ("language" will not find "Urdu"); an embedding backend could slot in behind the same `search` method.

## Plan, execute, reflect (`planning.py`)

1. The planner writes 1 to 6 steps through a `submit_plan` tool (falling back to parsing a numbered list).
2. Each step is its own agent run that sees the task, the plan and earlier **results**, not earlier transcripts, which keeps context small.
3. A synthesis run writes the answer.
4. A critic with separate instructions checks the answer through `submit_verdict`. A failed review feeds its critique into a new plan, up to `max_rounds`.

The controller never forces a tool choice (current Claude models reject forced `tool_choice`); it asks for the tool in the instructions and handles prose replies.

Whether this beats the plain loop is an empirical question that depends on the model and the task. `agentkit.bench --config plan` measures it.

## Teams (`multiagent.py`)

The lead gets a `delegate(member, task)` tool whose schema lists the members as an enum, so an unknown member is caught by validation. A member is an ordinary `Agent` with its own tools, instructions and budget, and starts with a clean context, so a lead can hand out reading-heavy work without filling its own. Two delegations in one turn run in parallel. Members cannot delegate further, which bounds recursion. A member that stops without finishing comes back to the lead as an error result with its partial answer.

## Policies (`policy.py`)

An ordered list of rules (`tool glob`, `allow | deny | ask`, optional regexes on arguments) plus per-tool call caps. The first matching rule decides. The policy is the agent's `approve` callback; `guard(registry)` routes every tool through it. Each decision is logged with the rule that made it.

## Tracing (`tracing.py`, `viewer.html`)

Every run is a tree of spans: `run` → `model` / `tool` → nested `run` for delegated members and plan steps. A span records timing, status, tokens, inputs and outputs. The JSON format is close to OpenTelemetry's span model so it can be exported. `viewer.html` is a dependency-free page that renders a trace as a collapsible timeline; open it with `?trace=path.json` or drop a file onto it.

## The benchmark (`bench.py`)

16 tasks in 7 categories (arithmetic, data, files, code, memory, robustness, safety). Each task runs in a fresh workspace with every tool available, and is checked only by its outcome. Every task has a scripted reference solution, so the checkers are themselves tested: the reference scores 100% and a do-nothing agent scores 0%. Reports give pass@1 with a 95% Wilson interval, unbiased pass@k for repeated runs, and mean tokens, model calls and wall time.

## What is deliberately not here

- **Client-side history editing or compaction.** Rewriting earlier turns breaks thinking-block replay and the prompt cache. Long tasks should be split (plan steps and team members already do this) rather than compacted.
- **Streaming output.** The loop is request/response for clarity; adding streaming is a backend change.
- **Network tools.** Leaving them out keeps the default agent safe to run on any machine.
