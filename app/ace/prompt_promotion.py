import argparse
import json
import re
from pathlib import Path

from app.ace.curator import PLAYBOOK_PATH
from app.ace.schemas import PlaybookLesson
from app.evaluation.runner import (
    BENCHMARK_PATH,
    TRACE_PATH,
    run_benchmarks,
)
from app.prompts import (
    SYSTEM_PROMPT_PATH,
    load_system_prompt,
    render_system_prompt,
)


MINIMUM_AVERAGE_SCORE_GAIN = 0.001
MANAGED_LESSON = re.compile(
    r"(?m)^<!-- ace-lesson:([^>]+) -->\n- [^\n]*(?:\n|$)"
)


def build_candidate_markdown(
    current_markdown: str,
    lessons: list[PlaybookLesson],
) -> str:
    heading = re.search(r"(?m)^## Lessons[ \t]*$", current_markdown)
    if not heading or len(re.findall(r"(?m)^## Lessons[ \t]*$", current_markdown)) != 1:
        raise ValueError("System prompt must contain exactly one ## Lessons section.")

    section_start = heading.end()
    next_heading = re.search(r"(?m)^## [^\n]+", current_markdown[section_start:])
    section_end = (
        section_start + next_heading.start()
        if next_heading
        else len(current_markdown)
    )
    existing_section = current_markdown[section_start:section_end]
    preserved_content = MANAGED_LESSON.sub("", existing_section).strip()

    lesson_lines = []
    seen_ids = set()
    for lesson in lessons:
        if lesson.id in seen_ids:
            raise ValueError(f"Duplicate ACE lesson ID: {lesson.id}")
        seen_ids.add(lesson.id)

        content = " ".join(lesson.content.split())
        when_to_apply = " ".join(lesson.when_to_apply)
        if when_to_apply:
            content = f"{content} Apply when: {when_to_apply}"
        lesson_lines.append(
            f"<!-- ace-lesson:{lesson.id} -->\n"
            f"- **{lesson.title}:** {content}"
        )

    section_parts = [part for part in (preserved_content, *lesson_lines) if part]
    replacement = (
        "\n\n" + "\n\n".join(section_parts) + "\n\n"
        if section_parts
        else "\n"
    )
    return (
        current_markdown[:section_start]
        + replacement
        + current_markdown[section_end:]
    ).rstrip() + "\n"


def _read_playbook(playbook_path: Path) -> list[PlaybookLesson]:
    if not playbook_path.exists():
        return []

    data = json.loads(playbook_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"{playbook_path} must contain a JSON list.")

    lessons = [PlaybookLesson.model_validate(item) for item in data]
    if len({lesson.id for lesson in lessons}) != len(lessons):
        raise ValueError(f"{playbook_path} contains duplicate lesson IDs.")
    return lessons


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2) + "\n",
        encoding="utf-8",
    )


def _task_score_regressions(current: dict, proposed: dict) -> list[dict]:
    current_by_id = {
        result["task_id"]: result
        for result in current["results"]
    }
    proposed_by_id = {
        result["task_id"]: result
        for result in proposed["results"]
    }
    if current_by_id.keys() != proposed_by_id.keys():
        raise ValueError("Prompt comparison runs evaluated different task sets.")

    return [
        {
            "task_id": task_id,
            "current_score": current_by_id[task_id]["overall_score"],
            "proposed_score": proposed_by_id[task_id]["overall_score"],
        }
        for task_id in current_by_id
        if proposed_by_id[task_id]["overall_score"]
        < current_by_id[task_id]["overall_score"]
    ]


def evaluate_and_promote_prompt(
    current_report: dict,
    proposed_report: dict,
    prompt_path: Path,
    candidate_markdown: str,
    candidate_path: Path,
    output_dir: Path,
) -> dict:
    current_metrics = current_report["metrics"]
    proposed_metrics = proposed_report["metrics"]
    regressions = _task_score_regressions(current_report, proposed_report)
    execution_errors = [
        {
            "condition": condition,
            "task_id": result["task_id"],
            "error": result["execution_error"],
        }
        for condition, run in (
            ("current", current_report),
            ("proposed", proposed_report),
        )
        for result in run["results"]
        if result.get("execution_error")
    ]
    average_score_gain = round(
        proposed_metrics["average_score"] - current_metrics["average_score"],
        3,
    )
    gate_passed = (
        average_score_gain >= MINIMUM_AVERAGE_SCORE_GAIN
        and proposed_metrics["success_rate"] >= current_metrics["success_rate"]
        and proposed_metrics["tool_accuracy"] >= current_metrics["tool_accuracy"]
        and not regressions
        and not execution_errors
    )

    report = {
        "status": "promoted" if gate_passed else "rejected",
        "promoted": gate_passed,
        "minimum_average_score_gain": MINIMUM_AVERAGE_SCORE_GAIN,
        "metrics": {
            "current": current_metrics,
            "proposed": proposed_metrics,
            "average_score_gain": average_score_gain,
        },
        "task_score_regressions": regressions,
        "execution_errors": execution_errors,
        "candidate_prompt": str(candidate_path),
        "current_results": str(output_dir / "prompt_current.json"),
        "proposed_results": str(output_dir / "prompt_proposed.json"),
    }

    if gate_passed:
        prompt_path.write_text(candidate_markdown, encoding="utf-8")
        report["reason"] = (
            "Candidate exceeded the average-score threshold without "
            "task-level score regressions."
        )
    else:
        report["reason"] = (
            "Candidate did not pass the prompt-promotion evaluation gate."
        )

    _write_json(output_dir / "prompt_promotion.json", report)
    print(f"Prompt promotion {report['status']}: {report['reason']}")
    print(f"Prompt comparison report: {output_dir / 'prompt_promotion.json'}")
    return report


def promote_playbook_lessons(
    playbook_path: Path = PLAYBOOK_PATH,
    prompt_path: Path = SYSTEM_PROMPT_PATH,
    benchmark_path: Path = BENCHMARK_PATH,
    trace_path: Path = TRACE_PATH,
    output_dir: Path = Path("artifacts/ace"),
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "prompt_promotion.json"
    lessons = _read_playbook(playbook_path)
    if not lessons:
        report = {
            "status": "skipped",
            "reason": "The curated playbook contains no lessons.",
            "promoted": False,
        }
        _write_json(report_path, report)
        print(report["reason"])
        return report

    current_markdown = prompt_path.read_text(encoding="utf-8")
    candidate_markdown = build_candidate_markdown(current_markdown, lessons)
    current_prompt = load_system_prompt(prompt_path)
    candidate_prompt = render_system_prompt(candidate_markdown)
    candidate_path = output_dir / "proposed_system_prompt.md"
    candidate_path.write_text(candidate_markdown, encoding="utf-8")

    if current_prompt == candidate_prompt:
        report = {
            "status": "unchanged",
            "reason": "The curated lessons are already present in the system prompt.",
            "promoted": False,
            "candidate_prompt": str(candidate_path),
        }
        _write_json(report_path, report)
        print(report["reason"])
        return report

    current_report = run_benchmarks(
        output_path=output_dir / "prompt_current.json",
        experiment_name="prompt_current",
        benchmark_path=benchmark_path,
        trace_path=trace_path,
        system_prompt=current_prompt,
    )
    proposed_report = run_benchmarks(
        output_path=output_dir / "prompt_proposed.json",
        experiment_name="prompt_proposed",
        benchmark_path=benchmark_path,
        trace_path=trace_path,
        system_prompt=candidate_prompt,
    )

    return evaluate_and_promote_prompt(
        current_report=current_report,
        proposed_report=proposed_report,
        prompt_path=prompt_path,
        candidate_markdown=candidate_markdown,
        candidate_path=candidate_path,
        output_dir=output_dir,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare the current system prompt with one containing curated "
            "ACE lessons, and promote only if benchmark results improve."
        )
    )
    parser.add_argument(
        "--playbook",
        type=Path,
        default=PLAYBOOK_PATH,
        help="Curated playbook JSON path.",
    )
    parser.add_argument(
        "--prompt",
        type=Path,
        default=SYSTEM_PROMPT_PATH,
        help="Active Markdown system prompt path.",
    )
    parser.add_argument(
        "--benchmarks",
        type=Path,
        default=BENCHMARK_PATH,
        help="Benchmark tasks JSON path.",
    )
    parser.add_argument(
        "--trace",
        type=Path,
        default=TRACE_PATH,
        help="Execution trace JSONL path.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("artifacts/ace"),
        help="Directory for candidate prompts and comparison reports.",
    )
    args = parser.parse_args()
    promote_playbook_lessons(
        playbook_path=args.playbook,
        prompt_path=args.prompt,
        benchmark_path=args.benchmarks,
        trace_path=args.trace,
        output_dir=args.output_dir,
    )


if __name__ == "__main__":
    main()
