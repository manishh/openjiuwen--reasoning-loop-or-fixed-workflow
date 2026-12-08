"""Pattern 2 - fixed workflow (Start -> classify -> summarize -> End).

Steps run in a fixed order via Runner.run_workflow(); the model cannot skip or
reorder them.  Pick this for SOPs and auditable, low-entropy paths.

Run:  python examples/workflow_triage.py     (offline model unless API_KEY is set)
"""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from main import model_override, run_workflow_triage  # noqa: E402
from triage_common import SAMPLE_QUERY  # noqa: E402

from openjiuwen.core.runner import Runner  # noqa: E402


async def _run() -> None:
    await Runner.start()
    try:
        with model_override():
            print(await run_workflow_triage(SAMPLE_QUERY))
    finally:
        await Runner.stop()


if __name__ == "__main__":
    asyncio.run(_run())
