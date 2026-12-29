
import hashlib
import json
import time

from pathlib import Path

from app.agent import Agent
from app.evaluation.evaluator import evaluate_task
from app.evaluation.metrics import calculate_metrics


BENCHMARK_PATH = Path("data/benchmarks.json")
TRACE_PATH = Path("traces/executions.jsonl")
RESULT_PATH = Path("artifacts/baseline_results.json")


def get_new_trace_events(
    offset: int,
    trace_path: Path = TRACE_PATH,
) -> list[dict]:
    if not trace_path.exists():
        return []

    with trace_path.open("rb") as file:
        file.seek(offset)
        lines = file.readlines()

    return [
        json.loads(line.decode("utf-8"))
        for line in lines
        if line.strip()
    ]


def run_benchmarks(
    output_path: Path = RESULT_PATH,
    experiment_name: str = "baseline",
    benchmark_path: Path = BENCHMARK_PATH,
    trace_path: Path = TRACE_PATH,
    system_prompt: str | None = None,
):
    tasks = json.loads(benchmark_path.read_text(encoding="utf-8"))

    results = []

    for index, task in enumerate(tasks, start=1):

        print(
            f"\n[{index}/{len(tasks)}] "
            f"Running {task['id']}"
        )

        offset = (
            trace_path.stat().st_size
            if trace_path.exists()
            else 0
        )

        start = time.perf_counter()

        agent = Agent(system_prompt=system_prompt)
        execution_error = None

        try:
            output = agent.run(
                task["input"],
                task_id=task["id"],
            )
        except Exception as exc:
            output = ""
            execution_error = f"{type(exc).__name__}: {exc}"
            print(f"Execution error: {exc}")

        duration = time.perf_counter() - start

        events = get_new_trace_events(offset, trace_path)

        actual_tools = [
            event["tool"]
            for event in events
            if event.get("event") == "tool_called"
        ]

        result = evaluate_task(
            task=task,
            output=output,
            actual_tools=actual_tools,
        )

        result["duration_seconds"] = round(duration, 2)

        # Attach benchmark identity to the evaluation result
        result["task_id"] = task["id"]
        result["execution_id"] = agent.last_execution_id
        result["execution_error"] = execution_error

        results.append(result)

        print(
            f"Score: {result['overall_score']:.2f} | "
            f"Success: {result['success']} | "
            f"Tools: {actual_tools}"
        )

    metrics = calculate_metrics(results)

    report = {
        "experiment": experiment_name,
        "model": agent.llm.model if results else None,
        "benchmark": str(benchmark_path),
        "system_prompt_sha256": (
            hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()
            if system_prompt is not None
            else None
        ),
        "metrics": metrics,
        "results": results,
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path.write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"\n========== {experiment_name.upper()} RESULTS ==========")
    print(json.dumps(metrics, indent=2))
    print(f"\nReport saved to: {output_path}")

    return report


if __name__ == "__main__":
    run_benchmarks()
