"""Pattern 1 - ReAct loop (Harness DeepAgent).

The agent decides which tools to call (known-incident lookup, alerts, paging)
and when it has enough to answer.  Pick this for open-ended work with an
unknown number of steps.

Run:  python examples/react_triage.py     (offline model unless API_KEY is set)
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from main import model_override, run_react_triage  # noqa: E402
from triage_common import SAMPLE_QUERY  # noqa: E402

from openjiuwen.core.runner import Runner  # noqa: E402


async def _run() -> None:
    await Runner.start()
    try:
        with model_override():
            print(await run_react_triage(SAMPLE_QUERY))
    finally:
        await Runner.stop()


if __name__ == "__main__":
    asyncio.run(_run())
