import argparse
import json
from collections import defaultdict, deque
from pathlib import Path

from app.ace.curator import Curator, PLAYBOOK_PATH
from app.ace.experience import TRACE_PATH, build_experiences
from app.ace.generator import Generator
from app.ace.prompt_promotion import promote_playbook_lessons
from app.ace.reflector import Reflector
from app.ace.schemas import Experience, GeneratorOutput
from app.evaluation.runner import BENCHMARK_PATH


DEFAULT_RESULTS_PATH = Path("artifacts/baseline_results.json")
DEFAULT_OUTPUT_DIR = Path("artifacts/ace")


def select_experiences(
    experiences: list[Experience],
    limit: int,
) -> list[Experience]:
    """Select a balanced, stable subset across benchmark task categories."""
    if len(experiences) <= limit:
        return list(experiences)

    categories = defaultdict(deque)

    for experience in experiences:
        task_id = experience.task_id or ""
        if task_id.startswith("calc_"):
            category = "calculator"
        elif task_id.startswith("know_"):
            category = "knowledge"
        elif task_id.startswith("combined_"):
            category = "combined"
        else:
            category = "other"
        categories[category].append(experience)

    selected = []
    category_order = ("calculator", "knowledge", "combined", "other")
    while len(selected) < limit:
        added_this_round = False
        for category in category_order:
            if categories[category] and len(selected) < limit:
                selected.append(categories[category].popleft())
                added_this_round = True
        if not added_this_round:
            break
    return selected


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def run_cycle(
    results_path: Path = DEFAULT_RESULTS_PATH,
    trace_path: Path = TRACE_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    playbook_path: Path = PLAYBOOK_PATH,
    max_experiences: int = 10,
    promote_prompt: bool = True,
) -> None:
    if max_experiences < 1:
        raise ValueError("--max-experiences must be at least 1.")

    report = json.loads(results_path.read_text(encoding="utf-8"))
    evaluations = report.get("results")
    if not isinstance(evaluations, list):
        raise ValueError(f"{results_path} must contain a 'results' list.")

    experiences = build_experiences(evaluations, trace_path=trace_path)
    evaluated = [
        experience
        for experience in experiences
        if experience.evaluation_success is not None
    ]
    if not evaluated:
        raise ValueError(
            "No evaluated experiences matched the results and trace files."
        )

    result_execution_ids = {
        item["execution_id"]
        for item in evaluations
        if item.get("execution_id")
    }
    trace_execution_ids = {
        experience.execution_id
        for experience in evaluated
    }
    missing_traces = result_execution_ids - trace_execution_ids
    if missing_traces:
        raise ValueError(
            "Results reference executions missing from the trace file: "
            f"{sorted(missing_traces)}"
        )

    selected = select_experiences(evaluated, max_experiences)
    print(
        f"ACE cycle input: {len(selected)} evaluated experiences "
        f"(selected from {len(evaluated)})."
    )

    proposals = Generator().generate(selected)
    _write_json(
        output_dir / "generator_proposals.json",
        proposals.model_dump(mode="json"),
    )
    print(f"Generator proposals: {len(proposals.proposals)}")

    reviews = Reflector().reflect(proposals, selected)
    _write_json(
        output_dir / "reflector_reviews.json",
        reviews.model_dump(mode="json"),
    )
    print(f"Reflector reviews: {len(reviews.reviews)}")

    curation = Curator(playbook_path).curate(
        proposals=proposals,
        reviews=reviews,
        experiences=selected,
    )
    _write_json(
        output_dir / "curator_result.json",
        curation.model_dump(mode="json"),
    )
    print(
        "Curator: "
        f"{len(curation.added)} added, "
        f"{len(curation.updated)} updated, "
        f"{len(curation.skipped)} skipped. "
        f"Playbook contains {curation.playbook_size} lessons."
    )
    for proposal_id, reason in curation.skipped_reasons.items():
        print(f"Skipped {proposal_id}: {reason}")
    print(f"ACE playbook: {playbook_path}")

    if promote_prompt:
        promote_playbook_lessons(
            playbook_path=playbook_path,
            benchmark_path=BENCHMARK_PATH,
            trace_path=trace_path,
            output_dir=output_dir,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the ACE Generator -> Reflector -> Curator cycle."
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=DEFAULT_RESULTS_PATH,
        help="Evaluation report JSON (default: artifacts/baseline_results.json).",
    )
    parser.add_argument(
        "--trace",
        type=Path,
        default=TRACE_PATH,
        help="Execution trace JSONL (default: traces/executions.jsonl).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for Generator, Reflector, and Curator reports.",
    )
    parser.add_argument(
        "--playbook",
        type=Path,
        default=PLAYBOOK_PATH,
        help="Curated playbook JSON path.",
    )
    parser.add_argument(
        "--max-experiences",
        type=int,
        default=10,
        help="Maximum balanced experience sample passed through the cycle.",
    )
    parser.add_argument(
        "--skip-prompt-promotion",
        action="store_true",
        help="Skip benchmark comparison and system-prompt promotion.",
    )
    args = parser.parse_args()

    run_cycle(
        results_path=args.results,
        trace_path=args.trace,
        output_dir=args.output_dir,
        playbook_path=args.playbook,
        max_experiences=args.max_experiences,
        promote_prompt=not args.skip_prompt_promotion,
    )


if __name__ == "__main__":
    main()
