
import json
from collections import defaultdict
from pathlib import Path

from app.ace.schemas import Experience, ToolInteraction


TRACE_PATH = Path("traces/executions.jsonl")


def load_trace_events(trace_path: Path = TRACE_PATH) -> list[dict]:
    if not trace_path.exists():
        return []

    events = []

    with trace_path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                events.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid trace JSON at line {line_number}"
                ) from exc

    return events


def group_executions(events: list[dict]) -> dict[str, list[dict]]:
    grouped = defaultdict(list)

    for event in events:
        execution_id = event.get("execution_id")

        if execution_id:
            grouped[execution_id].append(event)

    return dict(grouped)


def build_experience(
    execution_id: str,
    events: list[dict],
    evaluation: dict | None = None,
) -> Experience:

    start_event = next(
        (e for e in events if e["event"] == "task_started"),
        {},
    )

    completed_event = next(
        (e for e in events if e["event"] == "task_completed"),
        {},
    )

    failed_event = next(
        (e for e in events if e["event"] == "task_failed"),
        {},
    )

    calls = {
        event["tool_call_id"]: event
        for event in events
        if event["event"] == "tool_called"
        and event.get("tool_call_id")
    }

    completions = {
        event["tool_call_id"]: event
        for event in events
        if event["event"] == "tool_completed"
        and event.get("tool_call_id")
    }

    if len(calls) != sum(
        event["event"] == "tool_called" for event in events
    ):
        raise ValueError(
            f"Missing or duplicate tool_call_id in execution {execution_id}"
        )

    if len(completions) != sum(
        event["event"] == "tool_completed" for event in events
    ):
        raise ValueError(
            f"Missing or duplicate completion tool_call_id in execution {execution_id}"
        )

    interactions = []

    for call_id, call in calls.items():
        completion = completions.get(call_id)

        result = completion.get("result") if completion else None

        interactions.append(
            ToolInteraction(
                tool_call_id=call_id,
                tool=call["tool"],
                arguments=call.get("arguments", {}),
                result=result,
                iteration=call.get("iteration", 0),
                failed=(
                    completion is None
                    or (
                        isinstance(result, dict)
                        and "error" in result
                    )
                ),
            )
        )

    evaluation = evaluation or {}
    success = evaluation.get("success")

    observations = []

    if failed_event:
        observations.append(
            f"Execution failed: {failed_event.get('reason')}"
        )

    for interaction in interactions:
        if interaction.failed:
            observations.append(
                f"Tool {interaction.tool} failed or did not complete."
            )

    if evaluation.get("tool_correct") is False:
        observations.append(
            "Tool usage did not comply with the benchmark policy."
        )

    if success is False:
        observations.append(
            "Evaluation marked this execution as unsuccessful."
        )

    if failed_event or success is False:
        outcome = "failure"
    elif completed_event and success is True:
        outcome = "success"
    else:
        outcome = "unknown"

    return Experience(
        execution_id=execution_id,
        task_id=start_event.get("task_id"),
        task_input=start_event.get("input", ""),
        final_output=completed_event.get("output"),
        model=start_event.get("model"),
        iterations=completed_event.get("iterations", 0),
        tools_used=interactions,
        evaluation_score=evaluation.get("overall_score"),
        evaluation_success=success,
        tool_correct=evaluation.get("tool_correct"),
        outcome=outcome,
        observations=observations,
    )


def build_experiences(
    evaluations: list[dict],
    trace_path: Path = TRACE_PATH,
) -> list[Experience]:

    events = load_trace_events(trace_path)
    executions = group_executions(events)

    evaluations_by_execution = {}

    for item in evaluations:
        execution_id = item.get("execution_id")

        if not execution_id:
            raise ValueError(
                "Evaluation is missing execution_id. "
                "Run a fresh benchmark with the updated runner."
            )

        if execution_id in evaluations_by_execution:
            raise ValueError(
                f"Duplicate evaluation for execution {execution_id}"
            )

        evaluations_by_execution[execution_id] = item

    experiences = []

    for execution_id, execution_events in executions.items():
        evaluation = evaluations_by_execution.get(execution_id)

        experience = build_experience(
            execution_id=execution_id,
            events=execution_events,
            evaluation=evaluation,
        )

        experiences.append(experience)

    return experiences
