
import json
from datetime import datetime, timezone
from pathlib import Path

TRACE_PATH = Path("traces/executions.jsonl")


def record(event: dict) -> None:
    TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)

    trace_event = {
        **event,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    with TRACE_PATH.open("a", encoding="utf-8") as file:
        file.write(json.dumps(trace_event, default=str) + "\n")
