"""Smoke tests for the agent-core tutorial.

Everything runs against the scripted offline model, so no API key or network is
needed.  A pass proves the wiring (imports, graph, tools, runner) works; it does
not prove real model behaviour.
"""

import asyncio

import pytest

import main
import triage_common as common
from openjiuwen.core.runner import Runner


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)


def run_demo_query(coro_fn, query):
    """Run one demo coroutine inside a started Runner with the offline model."""

    async def _go():
        await Runner.start()
        try:
            with main.model_override():
                return await coro_fn(query)
        finally:
            await Runner.stop()

    return asyncio.run(_go())


def run_demo(coro_fn):
    return run_demo_query(coro_fn, common.SAMPLE_QUERY)


def test_triage_tools_are_registered_openjiuwen_tools():
    assert [t.card.name for t in common.TRIAGE_TOOLS] == [
        "lookup_known_incident",
        "get_active_alerts",
        "page_on_call_engineer",
    ]


def test_tool_logic():
    assert common._INCIDENT_DB["503"]["past_priority"] == "P1"
    assert common._ALERTS["payments"][0]["id"] == "ALT-7812"


def test_workflow_graph_builds():
    async def _build():  # the framework creates asyncio futures, so needs a running loop
        return main.build_triage_workflow(), main.build_hybrid_workflow()

    assert all(wf is not None for wf in asyncio.run(_build()))


def test_fixed_workflow_runs_end_to_end():
    out = run_demo(main.run_workflow_triage)
    assert "P1" in out and "payments" in out


def test_react_deepagent_calls_tools_and_answers(monkeypatch):
    calls = []
    for t in common.TRIAGE_TOOLS:
        original = t._func

        def spy(*a, _orig=original, _name=t.card.name, **k):
            calls.append(_name)
            return _orig(*a, **k)

        monkeypatch.setattr(t, "_func", spy)
    out = run_demo(main.run_react_triage)
    assert calls == ["lookup_known_incident", "get_active_alerts", "page_on_call_engineer"]
    assert "P1" in out


def test_hybrid_workflow_runs_end_to_end():
    out = run_demo(main.run_hybrid_triage)
    assert "P1" in out


def test_react_path_depends_on_ticket_but_workflow_does_not():
    """The tutorial's premise: ReAct picks its own steps; a workflow runs the same nodes."""

    def steps(fn, query):
        common.TRACE_LOG.clear()
        run_demo_query(fn, query)
        return [l.split("(")[0].split("->")[0].strip() for l in common.TRACE_LOG]

    react_clear = steps(main.run_react_triage, common.SAMPLE_QUERY)
    react_vague = steps(main.run_react_triage, common.AMBIGUOUS_QUERY)
    flow_clear = steps(main.run_workflow_triage, common.SAMPLE_QUERY)
    flow_vague = steps(main.run_workflow_triage, common.AMBIGUOUS_QUERY)
    assert react_clear != react_vague and react_vague == ["tool  get_active_alerts"]
    assert flow_clear == flow_vague == ["node  classify", "node  summarize"]
