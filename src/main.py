"""Reasoning Loop or Fixed Workflow? How Agent Core Lets You Pick

Runs the same support-triage tickets three ways with openJiuwen agent-core:

  1. ReAct loop   - a Harness DeepAgent that decides which tools to call and
                    when to stop (Think -> Act -> Observe, repeated).
  2. Fixed flow   - a Workflow of LLM nodes executed in a fixed order via
                    Runner.run_workflow().
  3. Hybrid       - the same fixed flow, but the "classify" step is a bounded
                    ReAct agent (ReActAgentComp) that may call tools.

Environment variables (shell or .env):
    API_KEY         provider API key
    API_BASE        provider base URL        (default: https://api.openai.com/v1)
    MODEL_PROVIDER  client provider name     (default: OpenAI)
    MODEL_NAME      model name               (default: gpt-4.1-mini)

Without API_KEY the demo runs against a scripted offline model.  That proves
the wiring (graph, tools, runner) but says nothing about real model behaviour.

Run:  python src/main.py
"""

from __future__ import annotations

import asyncio
import contextlib
import tempfile
import uuid
from typing import Iterator
from unittest.mock import patch

from triage_common import (  # also configures warning filters + .env loading
    AMBIGUOUS_QUERY,
    LOG_DIR,
    SAMPLE_QUERY,
    TRIAGE_TOOLS,
    OfflineModel,
    create_model,
    has_live_model,
    model_configs,
    trace,
)

from openjiuwen.core.runner import Runner
from openjiuwen.core.session.stream import BaseStreamMode
from openjiuwen.core.single_agent import AgentCard
from openjiuwen.core.workflow import (
    End,
    LLMCompConfig,
    LLMComponent,
    Start,
    Workflow,
    WorkflowCard,
)
from openjiuwen.core.workflow.components.llm.react import (
    ReActAgentComp,
    ReActAgentCompConfig,
)
from openjiuwen.harness.factory import create_deep_agent

CLASSIFY_PROMPT = (
    "You are a support-triage classifier. Read the ticket, identify the failing "
    'service, and return JSON: {"service": str, "priority": "P1|P2|P3"}. '
    "P1 = all users impacted; P2 = some users; P3 = minor."
)
SUMMARIZE_PROMPT = (
    "You are a support engineer writing an incident summary. Given the triage "
    "classification, write one paragraph covering impact, affected users and "
    "recommended next steps."
)
REACT_PROMPT = (
    "You are a senior support-triage engineer. For each ticket:\n"
    "1. Identify the error code and affected service.\n"
    "2. Call lookup_known_incident(error_code) to check past incidents.\n"
    "3. Call get_active_alerts(service_name) to check live monitoring.\n"
    "4. Decide priority: P1 (all users), P2 (some users), P3 (minor).\n"
    "5. If P1, call page_on_call_engineer(priority, summary).\n"
    "6. Reply with a short triage report."
)


@contextlib.contextmanager
def model_override() -> Iterator[None]:
    """Route every framework-built Model to the offline model when no API_KEY is set.

    LLMComponent and ReActAgent construct their own Model from config, so the
    offline stand-in is swapped in at those two construction sites.
    """
    if has_live_model():
        yield
        return
    factory = lambda *_a, **_k: OfflineModel()  # noqa: E731
    with patch("openjiuwen.core.workflow.components.llm.llm_comp.Model", factory), patch(
        "openjiuwen.core.single_agent.agents.react_agent.Model", factory
    ):
        yield


def _llm_node(system_prompt: str) -> LLMComponent:
    client, request = model_configs()
    return LLMComponent(
        LLMCompConfig(
            model_client_config=client,
            model_config=request,
            template_content=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": "{{query}}"},
            ],
            response_format={"type": "text"},
            output_config={"output": {"type": "string", "required": True}},
        )
    )


def _card(wf_id: str, description: str) -> WorkflowCard:
    return WorkflowCard(
        id=wf_id,
        name=wf_id,
        version="1.0",
        description=description,
        input_params={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    )


# ---------------------------------------------------------------------------
# Pattern 1: ReAct loop (Harness DeepAgent)
# ---------------------------------------------------------------------------
# The agent chooses tools dynamically; the harness runs Think -> Act ->
# Observe until the model answers.  Set enable_task_loop=True for the
# multi-iteration task-loop mode (before/after_task_iteration hooks).
# ---------------------------------------------------------------------------

async def run_react_triage(query: str) -> str:
    agent = create_deep_agent(
        model=create_model(),
        card=AgentCard(id="react_triage_agent", name="react_triage_agent"),
        workspace=tempfile.mkdtemp(prefix="triage_"),
        tools=TRIAGE_TOOLS,
        system_prompt=REACT_PROMPT,
        enable_task_loop=False,
    )
    result = await Runner.run_agent(agent, {"query": query, "conversation_id": f"react-triage-{uuid.uuid4().hex[:8]}"})
    return str(result.get("output", result))


# ---------------------------------------------------------------------------
# Pattern 2: fixed workflow  Start -> classify -> summarize -> End
# ---------------------------------------------------------------------------

def build_triage_workflow() -> Workflow:
    wf = Workflow(card=_card("support_triage_wf", "Fixed-phase triage: classify -> summarize"))
    wf.set_start_comp("start", Start(), inputs_schema={"query": "${query}"})
    wf.add_workflow_comp("classify", _llm_node(CLASSIFY_PROMPT), inputs_schema={"query": "${start.query}"})
    wf.add_workflow_comp("summarize", _llm_node(SUMMARIZE_PROMPT), inputs_schema={"query": "${classify.output}"})
    wf.set_end_comp("end", End({"responseTemplate": "{{output}}"}), inputs_schema={"output": "${summarize.output}"})
    # Fixed transitions: the model cannot skip or reorder these steps.
    wf.add_connection("start", "classify")
    wf.add_connection("classify", "summarize")
    wf.add_connection("summarize", "end")
    return wf


async def run_traced(wf: Workflow, query: str) -> str:
    """Run a workflow, printing each node as it finishes; return the final response."""
    final = ""
    async for chunk in Runner.run_workflow_streaming(
        wf, {"query": query}, stream_modes=[BaseStreamMode.OUTPUT, BaseStreamMode.TRACE]
    ):
        payload = getattr(chunk, "payload", {})
        if getattr(chunk, "type", "") == "tracer_workflow":
            node = payload.get("componentId")
            if node and payload.get("status") == "finish" and node not in ("start", "end"):
                trace(f"node  {node} -> {str(payload.get('outputs'))[:90]}")
        elif getattr(chunk, "type", "") == "workflow_final":
            final = payload["response"]
    return final


async def run_workflow_triage(query: str) -> str:
    return await run_traced(build_triage_workflow(), query)


# ---------------------------------------------------------------------------
# Pattern 3: hybrid - fixed outer flow, bounded ReAct loop for the fuzzy step
# ---------------------------------------------------------------------------

def build_hybrid_workflow() -> Workflow:
    client, request = model_configs()
    react = ReActAgentComp(
        ReActAgentCompConfig(
            model_client_config=client,
            model_config_obj=request,
            prompt_template=[{"role": "system", "content": REACT_PROMPT}],
            max_iterations=6,  # the reasoning loop is bounded
        )
    )
    # Tools are registered once with the Runner, then exposed to this agent only.
    Runner.resource_mgr.add_tool(TRIAGE_TOOLS, skip_if_exists=True)
    for t in TRIAGE_TOOLS:
        react.executable.ability_manager.add(t.card)

    wf = Workflow(card=_card("hybrid_triage_wf", "Fixed flow with a ReAct classify step"))
    wf.set_start_comp("start", Start(), inputs_schema={"query": "${query}"})
    wf.add_workflow_comp("react_classify", react, inputs_schema={"query": "${start.query}"})
    wf.add_workflow_comp("summarize", _llm_node(SUMMARIZE_PROMPT), inputs_schema={"query": "${react_classify.output}"})
    wf.set_end_comp("end", End({"responseTemplate": "{{output}}"}), inputs_schema={"output": "${summarize.output}"})
    wf.add_connection("start", "react_classify")
    wf.add_connection("react_classify", "summarize")
    wf.add_connection("summarize", "end")
    return wf


async def run_hybrid_triage(query: str) -> str:
    return await run_traced(build_hybrid_workflow(), query)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

async def main() -> None:
    if not has_live_model():
        print("API_KEY not set -> using the scripted OFFLINE model (plumbing check only).\n")
    patterns = [
        ("1. ReAct loop: the MODEL picks the steps", run_react_triage),
        ("2. Fixed workflow: the CODE picks the steps", run_workflow_triage),
        ("3. Hybrid: fixed flow, ReAct only for the fuzzy step", run_hybrid_triage),
    ]
    tickets = [("Clear ticket", SAMPLE_QUERY), ("Vague ticket", AMBIGUOUS_QUERY)]
    await Runner.start()
    try:
        with model_override():
            for title, runner_fn in patterns:
                print("=" * 80 + f"\n{title}\n" + "=" * 80)
                for label, query in tickets:
                    print(f"\n[{label}] {query}")
                    answer = await runner_fn(query)
                    print(f"  => {answer}")
                print()
    finally:
        await Runner.stop()

    print("=" * 80 + "\nTakeaways\n" + "=" * 80)
    print("\t- ReAct's tool path changed with the ticket; the workflow ran the same nodes every time.\n" + 
          "\t- Use ReAct for open-ended work, a workflow where order must be guaranteed.\n" + 
          "\t- Use the hybrid to confine the open-ended part to one step.")
    print(f"\n(Framework logs: {LOG_DIR} - set TRIAGE_LOG_CONSOLE=1 to print them live)")
    


if __name__ == "__main__":
    asyncio.run(main())
