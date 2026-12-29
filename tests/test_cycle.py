import json

from app.ace import cycle
from app.ace.schemas import (
    CuratorResult,
    Experience,
    GeneratorOutput,
    ReflectorOutput,
)


def make_experiences():
    return [
        Experience(
            execution_id=f"exec-{task_id}",
            task_id=task_id,
            task_input=task_id,
        )
        for task_id in (
            "calc_01",
            "calc_02",
            "know_01",
            "know_02",
            "combined_01",
            "combined_02",
            "other_01",
        )
    ]


def test_select_experiences_balances_categories_and_respects_limit():
    selected = cycle.select_experiences(make_experiences(), limit=5)

    assert [item.task_id for item in selected] == [
        "calc_01",
        "know_01",
        "combined_01",
        "other_01",
        "calc_02",
    ]


def test_select_experiences_returns_all_when_limit_is_above_count():
    experiences = make_experiences()

    assert cycle.select_experiences(experiences, limit=20) == experiences


def test_run_cycle_runs_all_stages_and_writes_reports(tmp_path, monkeypatch):
    results_path = tmp_path / "results.json"
    results_path.write_text(json.dumps({
        "results": [
            {"execution_id": "exec-calc_01"},
            {"execution_id": "exec-know_01"},
        ]
    }))
    experiences = [
        Experience(
            execution_id=f"exec-{task_id}",
            task_id=task_id,
            task_input=task_id,
            evaluation_success=True,
        )
        for task_id in ("calc_01", "know_01")
    ]
    stages = []

    class FakeGenerator:
        def generate(self, selected):
            stages.append(("generator", selected))
            return GeneratorOutput(proposals=[])

    class FakeReflector:
        def reflect(self, proposals, selected):
            stages.append(("reflector", selected))
            return ReflectorOutput(reviews=[])

    class FakeCurator:
        def __init__(self, path):
            assert path == tmp_path / "playbook.json"

        def curate(self, proposals, reviews, experiences):
            stages.append(("curator", experiences))
            return CuratorResult(playbook_size=0)

    monkeypatch.setattr(cycle, "build_experiences", lambda *_args, **_kwargs: experiences)
    monkeypatch.setattr(cycle, "Generator", FakeGenerator)
    monkeypatch.setattr(cycle, "Reflector", FakeReflector)
    monkeypatch.setattr(cycle, "Curator", FakeCurator)
    monkeypatch.setattr(
        cycle,
        "promote_playbook_lessons",
        lambda **_kwargs: stages.append(("prompt_promotion", None)),
    )

    output_dir = tmp_path / "outputs"
    cycle.run_cycle(
        results_path=results_path,
        trace_path=tmp_path / "traces.jsonl",
        output_dir=output_dir,
        playbook_path=tmp_path / "playbook.json",
    )

    assert [stage[0] for stage in stages] == [
        "generator",
        "reflector",
        "curator",
        "prompt_promotion",
    ]
    assert all(stage[1] == experiences for stage in stages[:3])
    assert json.loads((output_dir / "generator_proposals.json").read_text()) == {
        "proposals": []
    }
    assert json.loads((output_dir / "reflector_reviews.json").read_text()) == {
        "reviews": []
    }
