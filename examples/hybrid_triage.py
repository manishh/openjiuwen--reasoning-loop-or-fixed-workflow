"""Pattern 3 - hybrid: fixed workflow with a bounded ReAct classify step.

The outer flow stays deterministic; only the fuzzy classify step is a ReAct agent
(ReActAgentComp, max_iterations-bounded) that may call the triage tools.

Run:  python examples/hybrid_triage.py     (offline model unless API_KEY is set)
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from main import model_override, run_hybrid_triage  # noqa: E402
from triage_common import SAMPLE_QUERY  # noqa: E402

from openjiuwen.core.runner import Runner  # noqa: E402


async def _run() -> None:
    await Runner.start()
    try:
        with model_override():
            print(await run_hybrid_triage(SAMPLE_QUERY))
    finally:
        await Runner.stop()


if __name__ == "__main__":
    asyncio.run(_run())
