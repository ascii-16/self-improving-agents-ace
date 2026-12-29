import json

from app.ace import prompt_promotion
from app.ace.schemas import PlaybookLesson
from app.prompts import load_system_prompt


def make_lesson(lesson_id="lesson-1", content="Use local search when needed."):
    return PlaybookLesson(
        id=lesson_id,
        category="tool_usage",
        title="Search local knowledge when needed",
        content=content,
        when_to_apply=["The answer depends on local reference material."],
        evidence_execution_ids=["exec-1"],
        evidence_task_ids=["know_01"],
        observed_pattern="Local search supported the answer.",
        rationale="The evidence supports this bounded behavior.",
        review_rationale="The behavior is reusable.",
        generalizability="high",
    )


def test_candidate_replaces_managed_lessons_and_preserves_manual_text():
    current = (
        "Base prompt\n\n## Lessons\n\n"
        "Manual instruction.\n\n"
        "<!-- ace-lesson:lesson-1 -->\n"
        "- Old generated lesson.\n"
    )

    candidate = prompt_promotion.build_candidate_markdown(
        current,
        [make_lesson(content="Use the updated local-search guidance.")],
    )

    assert "Manual instruction." in candidate
    assert "Old generated lesson." not in candidate
    assert "Use the updated local-search guidance." in candidate
    assert candidate.count("ace-lesson:lesson-1") == 1


def test_promotion_updates_prompt_when_candidate_clears_comparison_gate(
    tmp_path,
    monkeypatch,
):
    prompt_path = tmp_path / "system.md"
    prompt_path.write_text("Base prompt\n\n## Lessons\n", encoding="utf-8")
    playbook_path = tmp_path / "playbook.json"
    playbook_path.write_text(
        json.dumps([make_lesson().model_dump(mode="json")]),
        encoding="utf-8",
    )
    run_calls = []

    def fake_run_benchmarks(**kwargs):
        run_calls.append(kwargs)
        if kwargs["experiment_name"] == "prompt_current":
            scores = [0.7, 0.8]
            metrics = {
                "average_score": 0.75,
                "success_rate": 0.5,
                "tool_accuracy": 1.0,
            }
        else:
            scores = [0.8, 0.9]
            metrics = {
                "average_score": 0.85,
                "success_rate": 1.0,
                "tool_accuracy": 1.0,
            }
        return {
            "metrics": metrics,
            "results": [
                {"task_id": f"task-{i}", "overall_score": score}
                for i, score in enumerate(scores, start=1)
            ],
        }

    monkeypatch.setattr(
        prompt_promotion,
        "run_benchmarks",
        fake_run_benchmarks,
    )
    output_dir = tmp_path / "experiment"

    result = prompt_promotion.promote_playbook_lessons(
        playbook_path=playbook_path,
        prompt_path=prompt_path,
        benchmark_path=tmp_path / "benchmarks.json",
        trace_path=tmp_path / "traces.jsonl",
        output_dir=output_dir,
    )

    assert result["status"] == "promoted"
    assert result["promoted"] is True
    assert len(run_calls) == 2
    assert run_calls[0]["system_prompt"] != run_calls[1]["system_prompt"]
    assert "Search local knowledge when needed" in load_system_prompt(prompt_path)
    assert (output_dir / "prompt_promotion.json").exists()


def test_promotion_keeps_current_prompt_when_any_task_regresses(
    tmp_path,
    monkeypatch,
):
    prompt_path = tmp_path / "system.md"
    original_prompt = "Base prompt\n\n## Lessons\n"
    prompt_path.write_text(original_prompt, encoding="utf-8")
    playbook_path = tmp_path / "playbook.json"
    playbook_path.write_text(
        json.dumps([make_lesson().model_dump(mode="json")]),
        encoding="utf-8",
    )

    def fake_run_benchmarks(**kwargs):
        if kwargs["experiment_name"] == "prompt_current":
            return {
                "metrics": {
                    "average_score": 0.75,
                    "success_rate": 0.5,
                    "tool_accuracy": 1.0,
                },
                "results": [
                    {"task_id": "task-1", "overall_score": 0.7},
                    {"task_id": "task-2", "overall_score": 0.8},
                ],
            }
        return {
            "metrics": {
                "average_score": 0.85,
                "success_rate": 0.5,
                "tool_accuracy": 1.0,
            },
            "results": [
                {"task_id": "task-1", "overall_score": 0.9},
                {"task_id": "task-2", "overall_score": 0.7},
            ],
        }

    monkeypatch.setattr(
        prompt_promotion,
        "run_benchmarks",
        fake_run_benchmarks,
    )

    result = prompt_promotion.promote_playbook_lessons(
        playbook_path=playbook_path,
        prompt_path=prompt_path,
        output_dir=tmp_path / "experiment",
    )

    assert result["status"] == "rejected"
    assert result["task_score_regressions"][0]["task_id"] == "task-2"
    assert prompt_path.read_text(encoding="utf-8") == original_prompt
