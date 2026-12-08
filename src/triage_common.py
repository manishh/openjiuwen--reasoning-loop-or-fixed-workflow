"""Shared building blocks for the triage demo: env/model setup, tools, offline model.

Everything here uses the current (non-legacy) openJiuwen agent-core API:
    Model / ModelClientConfig / ModelRequestConfig   - LLM access
    @tool                                            - plain functions -> tools
    Workflow + Runner.run_workflow                   - deterministic pipeline
    create_deep_agent + Runner.run_agent             - ReAct loop (Harness)

Environment variables (shell or .env):
    API_KEY         provider API key (if unset, a scripted offline model is used)
    API_BASE        provider base URL        (default: https://api.openai.com/v1)
    MODEL_PROVIDER  client provider name     (default: OpenAI)
    MODEL_NAME      model name               (default: gpt-4.1-mini)
"""

from __future__ import annotations

import json
import os
import warnings
from typing import Any, AsyncIterator, List, Optional

# openjiuwen 0.1.20 still emits deprecation warnings from its own modules on
# import (pydantic class-based `Config`, SQLAlchemy `declarative_mixin`).  They
# are not ours to fix, so silence exactly those, scoped to openjiuwen modules;
# deprecations raised from this project's code still show.
from pydantic.warnings import PydanticDeprecatedSince20  # noqa: E402
from sqlalchemy.exc import SADeprecationWarning  # noqa: E402

warnings.filterwarnings("ignore", category=PydanticDeprecatedSince20, module=r"openjiuwen(\.|$)")
warnings.filterwarnings("ignore", category=SADeprecationWarning, module=r"openjiuwen(\.|$)")

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

# Keep the console for the demo's own output: send openjiuwen's (very chatty)
# framework logs to <repo>/logs/ only.  Set TRIAGE_LOG_CONSOLE=1 to see them live.
from pathlib import Path  # noqa: E402

from openjiuwen.core.common.logging.log_config import (  # noqa: E402
    configure_log_config,
    get_log_config_snapshot,
)

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
_log_cfg = get_log_config_snapshot()
_inner = _log_cfg.get("logging", _log_cfg)
_outputs = ["console", "file"] if os.environ.get("TRIAGE_LOG_CONSOLE") else ["file"]
_inner.update(
    log_path=str(LOG_DIR) + "/",
    output=_outputs,
    interface_output=_outputs,
    performance_output=_outputs,
)
configure_log_config(_log_cfg)

from openjiuwen.core.foundation.llm import (  # noqa: E402
    AssistantMessage,
    Model,
    ModelClientConfig,
    ModelRequestConfig,
)
from openjiuwen.core.foundation.llm.schema.message_chunk import (  # noqa: E402
    AssistantMessageChunk,
)
from openjiuwen.core.foundation.tool import tool  # noqa: E402

SAMPLE_QUERY = (
    "Payments API returning HTTP 503 for all checkout attempts "
    "since 14:32 UTC. Approximately 12000 users affected."
)

# A vaguer ticket: ReAct picks a different path, the fixed workflow does not.
AMBIGUOUS_QUERY = "Some users say logging in has been slow since this morning. Not sure which service."


TRACE_LOG: List[str] = []


def trace(line: str) -> None:
    """Print one indented trace line (tool calls, workflow steps) and keep it for tests."""
    TRACE_LOG.append(line)
    print(f"    {line}")


# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------

def has_live_model() -> bool:
    return bool(os.environ.get("API_KEY", "").strip())


def model_configs() -> tuple[ModelClientConfig, ModelRequestConfig]:
    """Build the client/request configs from the environment."""
    client = ModelClientConfig(
        client_provider=os.environ.get("MODEL_PROVIDER", "OpenAI").strip() or "OpenAI",
        api_key=os.environ.get("API_KEY", "").strip() or "offline-placeholder",
        api_base=os.environ.get("API_BASE", "https://api.openai.com/v1").strip(),
    )
    request = ModelRequestConfig(
        model=os.environ.get("MODEL_NAME", "gpt-4.1-mini").strip(),
        temperature=0.2,
    )
    return client, request


def create_model() -> Model:
    """Return a live Model if API_KEY is set, otherwise the scripted offline model."""
    if not has_live_model():
        return OfflineModel()
    client, request = model_configs()
    return Model(model_client_config=client, model_config=request)


# ---------------------------------------------------------------------------
# Triage tools (plain functions -> openJiuwen tools)
# ---------------------------------------------------------------------------

_INCIDENT_DB = {
    "503": {
        "match": "Payments API overload - runbook: scale gateway pods",
        "past_priority": "P1",
    },
    "404": {
        "match": "Routing misconfiguration - runbook: check service mesh",
        "past_priority": "P2",
    },
}
_ALERTS = {
    "payments": [{"id": "ALT-7812", "severity": "critical", "age_min": 8}],
    "auth": [{"id": "ALT-7801", "severity": "warning", "age_min": 42}],
}


@tool
def lookup_known_incident(error_code: str) -> dict:
    """Search the incident knowledge base for a past incident with this HTTP error code.

    Args:
        error_code: HTTP status code as a string, e.g. "503".
    """
    result = _INCIDENT_DB.get(error_code, {"match": "No known incident", "past_priority": "P3"})
    trace(f"tool  lookup_known_incident({error_code!r}) -> {result['past_priority']}: {result['match']}")
    return result


@tool
def get_active_alerts(service_name: str) -> list:
    """Fetch active monitoring alerts for a named service.

    Args:
        service_name: Service name, e.g. "payments".
    """
    result = _ALERTS.get(service_name.lower(), [])
    trace(f"tool  get_active_alerts({service_name!r}) -> {[a['id'] + ' ' + a['severity'] for a in result] or 'none'}")
    return result


@tool
def page_on_call_engineer(priority: str, summary: str) -> str:
    """Page the on-call engineer. Only P1 incidents trigger a page.

    Args:
        priority: One of P1, P2, P3.
        summary: One-line incident summary.
    """
    result = (
        f"On-call engineer paged: {summary[:120]}"
        if priority == "P1"
        else "No page sent - priority below P1 threshold"
    )
    trace(f"tool  page_on_call_engineer({priority!r}, ...) -> {result}")
    return result


TRIAGE_TOOLS = [lookup_known_incident, get_active_alerts, page_on_call_engineer]


# ---------------------------------------------------------------------------
# Scripted offline model (no network) so the demo runs end to end without a key
# ---------------------------------------------------------------------------

def _role(m: Any) -> str:
    return m.get("role", "") if isinstance(m, dict) else getattr(m, "role", "")


def _text(messages: Any) -> str:
    """Flatten whatever message shape the framework hands us into one string."""
    if isinstance(messages, str):
        return messages
    parts: List[str] = []
    for m in messages or []:
        content = m.get("content") if isinstance(m, dict) else getattr(m, "content", "")
        parts.append(content if isinstance(content, str) else str(content))
    return "\n".join(parts)


# Scripted ReAct runs, one tool call per turn, then a final answer.  The vague
# ticket takes a different (shorter) path: no known error code, no page.
_REACT_SCRIPTS = {
    "payments": [
        ("lookup_known_incident", {"error_code": "503"}),
        ("get_active_alerts", {"service_name": "payments"}),
        ("page_on_call_engineer", {"priority": "P1", "summary": "Payments API 503, ~12 000 users affected"}),
    ],
    "auth": [("get_active_alerts", {"service_name": "auth"})],
}
_REACT_ANSWERS = {
    "payments": "service=payments, priority=P1. Known incident match, critical alert ALT-7812, on-call paged.",
    "auth": "service=auth (best guess), priority=P2. Only a warning alert (ALT-7801); no page sent.",
}


def _scenario(text: str) -> str:
    return "auth" if "login" in text.lower() or "logging in" in text.lower() or '"auth"' in text or "service=auth" in text else "payments"


class OfflineModel(Model):
    """Deterministic stand-in that answers the triage prompts without a network.

    It proves the *plumbing* (graph wiring, tool calls, runner) works; it says
    nothing about real model quality.
    """

    def __init__(self) -> None:
        super().__init__(
            model_client_config=ModelClientConfig(
                client_provider="OpenAI", api_key="offline", api_base="http://offline.invalid"
            ),
            model_config=ModelRequestConfig(model="offline-triage"),
        )

    async def invoke(self, messages: Any, tools: Optional[list] = None, **kwargs: Any):
        return self._reply(messages, tools)

    async def stream(
        self, messages: Any, tools: Optional[list] = None, **kwargs: Any
    ) -> AsyncIterator[AssistantMessageChunk]:
        reply = self._reply(messages, tools)
        yield AssistantMessageChunk(
            role="assistant", content=reply.content, tool_calls=reply.tool_calls
        )

    @staticmethod
    def _reply(messages: Any, tools: Optional[list]) -> AssistantMessage:
        kind = _scenario(_text(messages))
        if tools:  # ReAct mode: the agent offered tools -> walk the script
            script = _REACT_SCRIPTS[kind]
            step = sum(1 for m in messages if _role(m) == "tool")
            if step < len(script):
                name, args = script[step]
                return AssistantMessage(
                    role="assistant",
                    content="",
                    tool_calls=[{"id": f"call_{step}", "type": "function", "name": name,
                                 "arguments": json.dumps(args)}],
                )
            return AssistantMessage(role="assistant", content=_REACT_ANSWERS[kind])
        # Workflow mode: the classify node's system prompt mentions "classifier".
        if "classifier" in _text(messages).lower():
            label = ('{"service": "auth", "priority": "P2"}' if kind == "auth"
                     else '{"service": "payments", "priority": "P1"}')
            return AssistantMessage(role="assistant", content=label)
        summary = (
            "P2 incident on auth: some users see slow logins. Check auth alerts and latency, "
            "no page needed yet." if kind == "auth" else
            "P1 incident on payments: all checkouts fail with HTTP 503 for ~12 000 users. "
            "Page on-call, scale the gateway pods, post status updates."
        )
        return AssistantMessage(role="assistant", content=summary)
