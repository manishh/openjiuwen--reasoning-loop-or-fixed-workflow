# Reasoning Loop or Fixed Workflow? How Agent Core Lets You Pick

Companion code for the tutorial *"Reasoning Loop or Fixed Workflow? How Agent Core Lets You Pick"*. It runs the **same support-triage tickets** through three designs built with [openJiuwen Agent Core](https://github.com/openJiuwen-ai/agent-core), so you can see the difference instead of just reading about it.

## The idea in one paragraph

An AI agent can be built two broader ways. In a **reasoning loop (ReAct)**, the model decides what to do next: it thinks, calls a tool, looks at the result, and repeats until it is satisfied. That is flexible, but the path changes from run to run. In a **fixed workflow**, *your code* decides the steps and their order, and the model only fills in the required steps. That is predictable and auditable, but it can't adapt. Agent Core supports both, plus a **hybrid** that keeps the overall flow fixed and lets a reasoning loop handle only the one fuzzy step. Neither approach is inherently better, it's essentially for you to decide how much of the control flow you want the model to own.

```mermaid
flowchart LR
    T["🎫 Support ticket"]

    subgraph R["🧠 1. ReAct loop: the MODEL steers"]
        direction LR
        R1["💭 Think"] --> R2["🔧 Call tool"] --> R3["👀 Observe"]
        R3 -. "repeat until done" .-> R1
    end

    subgraph W["📐 2. Fixed workflow: the CODE steers"]
        direction LR
        W1["🏷️ Classify"] --> W2["📝 Summarize"]
    end

    subgraph H["🧩 3. Hybrid"]
        direction LR
        H1["🧠 ReAct classify"] --> H2["📝 Summarize"]
    end

    T --> R
    T --> W
    T --> H
    R --> A["✅ Triage answer"]
    W --> A
    H --> A
```

| | 🧠 ReAct loop | 📐 Fixed workflow | 🧩 Hybrid |
|---|---|---|---|
| Who picks the steps? | The model | Your code | Code overall, model for required step |
| Same steps every run? | No | Yes | Outer flow yes, inner step no |
| Good for | Open-ended, unknown number of steps | SOPs, compliance, auditable paths | Mostly fixed flow with one fuzzy decision |

## What you'll see

The demo runs each pattern on two tickets: a **clear** one (HTTP 503 on the payments API) and a **vague** one (*"some users say logging in is slow, not sure which service"*). 

Here is the trimmed output:

```text
1. ReAct loop: the MODEL picks the steps
[Clear ticket] Payments API returning HTTP 503 ...
    tool  lookup_known_incident('503') -> P1: Payments API overload ...
    tool  get_active_alerts('payments') -> ['ALT-7812 critical']
    tool  page_on_call_engineer('P1', ...) -> On-call engineer paged ...
[Vague ticket] Some users say logging in has been slow ...
    tool  get_active_alerts('auth') -> ['ALT-7801 warning']      <- different path, no page

2. Fixed workflow: the CODE picks the steps
[Clear ticket] ...
    node  classify -> {"service": "payments", "priority": "P1"}
    node  summarize -> ...
[Vague ticket] ...
    node  classify -> {"service": "auth", "priority": "P2"}      <- same two nodes, every time
    node  summarize -> ...
```

The ReAct run took three tool calls for one ticket and one for the other. The workflow ran the identical two nodes both times.

> **Offline mode:** without an `API_KEY`, the demo uses a small *scripted* stand-in model so it runs with no network. That proves the wiring (graph, tools, runner) works, but the tool choices are scripted, not real reasoning. For the real contrast, run it with a live AI model.

## Repo layout

| File | What it is |
|---|---|
| `src/main.py` | **Start here.** Builds and runs all three patterns on both tickets |
| `src/triage_common.py` | Shared pieces: env/model setup, the three triage tools, the offline model, log setup |
| `examples/react_triage.py` | Pattern 1 on its own (DeepAgent ReAct loop) |
| `examples/workflow_triage.py` | Pattern 2 on its own (fixed workflow) |
| `examples/hybrid_triage.py` | Pattern 3 on its own (workflow with a ReAct step) |
| `tests/smoke_test.py` | Offline tests, no API key needed |
| `requirements.txt` | Pinned dependencies |
| `.github/workflows/verify.yml` | CI: runs the tests and the demo |

## Quick start

- Python 3.11, 3.12, or 3.13 (3.14 not supported)

```bash
git clone https://github.com/draftdev/huawei-openjiuwen--reasoning-loop-or-fixed-workflow-how-agent-core-lets-yo
cd huawei-openjiuwen--reasoning-loop-or-fixed-workflow-how-agent-core-lets-yo
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/main.py          # works immediately, offline model
```

### Use a real model

Put these in a `.env` file (see `.env.example`) or export them:

```bash
API_KEY=your_provider_api_key
API_BASE=https://api.openai.com/v1     # any OpenAI-compatible endpoint
MODEL_PROVIDER=OpenAI                  # client provider name
MODEL_NAME=gpt-4.1-mini
```

With `API_KEY` set, `python src/main.py` calls your provider; leave it unset to use the offline, dummy model.

### Run the pieces

```bash
python examples/react_triage.py      # pattern 1 only
python examples/workflow_triage.py   # pattern 2 only
python examples/hybrid_triage.py     # pattern 3 only
pytest -q                            # smoke tests (offline)
```

## How each pattern is built

All three live in `src/main.py`.

### 1. ReAct loop: `run_react_triage`

A Harness **DeepAgent** is given a `Model`, a system prompt and three tools. It decides which tools to call and when to stop:

```python
agent = create_deep_agent(
    model=create_model(),
    card=AgentCard(id="react_triage_agent", name="react_triage_agent"),
    tools=TRIAGE_TOOLS,            # lookup_known_incident, get_active_alerts, page_on_call_engineer
    system_prompt=REACT_PROMPT,
    enable_task_loop=False,        # True = multi-iteration task-loop mode
)
result = await Runner.run_agent(agent, {"query": query, "conversation_id": "..."})
```

The tools are plain Python functions turned into agent tools with the `@tool` decorator (see `triage_common.py`).

### 2. Fixed workflow: `build_triage_workflow`

A `Workflow` is a graph of nodes. Each node is an LLM call with its own prompt, and the connections are fixed:

```python
wf.set_start_comp("start", Start(), ...)
wf.add_workflow_comp("classify",  llm_node(CLASSIFY_PROMPT),  ...)
wf.add_workflow_comp("summarize", llm_node(SUMMARIZE_PROMPT), ...)
wf.set_end_comp("end", End(...), ...)

wf.add_connection("start", "classify")
wf.add_connection("classify", "summarize")
wf.add_connection("summarize", "end")
```

The model cannot skip or reorder these steps. `run_traced` executes the graph with `Runner.run_workflow_streaming` and prints each node as it finishes. Because the steps are explicit, you can also insert extra ones (for example a human approval gate before escalating P1 tickets).

### 3. Hybrid: `build_hybrid_workflow`

The same workflow, except `classify` is a `ReActAgentComp`: a ReAct agent embedded as a node. It gets the triage tools and a **bounded** loop (`max_iterations=6`), so the open-ended reasoning is confined to one step while the rest stays deterministic. This is the pattern you can drop into an existing workflow today.

## Things worth knowing

- **Console vs. logs:** openJiuwen is rather verbose, so its framework logs go to `logs/` and the console shows only the demo output. Set `TRIAGE_LOG_CONSOLE=1` to print them live.
- **Both paths share one setup:** The DeepAgent (`openjiuwen.harness`) and the workflow components (`openjiuwen.core`) use the same model-provider configuration and tool definitions.
- **Tests prove wiring, not intelligence:** The smoke tests check that the graphs build, the tools are called, and ReAct's path varies by ticket while the workflow's does not. They say nothing about real model quality.
- **Pin your version:** The code targets `openjiuwen==0.1.20.post3`; the API is still evolving, so pin whatever version you deploy.
- **Reference:** See [openJiuwen Agent Core on GitHub](https://github.com/openJiuwen-ai/agent-core) for the full API.

---