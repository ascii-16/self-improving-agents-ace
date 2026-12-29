import json

from app.ace.curator import Curator
from app.ace.schemas import (
    Experience,
    GeneratorOutput,
    LessonProposal,
    ProposalReview,
    ReflectorOutput,
)
from app import tools


def make_proposal(proposal_id="p1"):
    return LessonProposal(
        proposal_id=proposal_id,
        category="tool_usage",
        title="Use relevant tools",
        lesson="Use the knowledge search for fact-based questions.",
        when_to_apply=["The task asks about local reference material."],
        evidence_execution_ids=["exec-1"],
        observed_pattern="Knowledge tasks used the search tool.",
        rationale="The cited execution supports using local knowledge.",
    )


def make_review(proposal_id="p1", verdict="accept", **overrides):
    values = {
        "proposal_id": proposal_id,
        "verdict": verdict,
        "evidence_valid": True,
        "generalizability": "medium",
        "rationale": "Evidence supports this bounded lesson.",
    }
    values.update(overrides)
    return ProposalReview(**values)


def test_curator_persists_approved_lesson_with_verified_task_ids(tmp_path):
    playbook_path = tmp_path / "ace_playbook.json"
    curator = Curator(playbook_path)

    result = curator.curate(
        GeneratorOutput(proposals=[make_proposal()]),
        ReflectorOutput(reviews=[make_review()]),
        [Experience(
            execution_id="exec-1",
            task_id="know_01",
            task_input="Question",
        )],
    )

    saved = json.loads(playbook_path.read_text())
    assert result.added == ["p1"]
    assert result.playbook_size == 1
    assert saved[0]["content"] == "Use the knowledge search for fact-based questions."
    assert saved[0]["evidence_task_ids"] == ["know_01"]


def test_curator_skips_rejected_or_invalid_evidence_proposals(tmp_path):
    curator = Curator(tmp_path / "ace_playbook.json")
    proposals = GeneratorOutput(proposals=[
        make_proposal("rejected"),
        make_proposal("invalid"),
    ])
    reviews = ReflectorOutput(reviews=[
        make_review("rejected", "reject"),
        make_review("invalid", evidence_valid=False),
    ])

    result = curator.curate(
        proposals,
        reviews,
        [Experience(
            execution_id="exec-1",
            task_id="know_01",
            task_input="Question",
        )],
    )

    assert result.skipped == ["rejected", "invalid"]
    assert result.playbook_size == 0


def test_curator_reports_revise_verdict_without_revised_content(tmp_path):
    curator = Curator(tmp_path / "ace_playbook.json")
    result = curator.curate(
        GeneratorOutput(proposals=[make_proposal()]),
        ReflectorOutput(reviews=[make_review(verdict="revise")]),
        [Experience(
            execution_id="exec-1",
            task_id="know_01",
            task_input="Question",
        )],
    )

    assert result.skipped == ["p1"]
    assert "revised title and lesson" in result.skipped_reasons["p1"]
    assert result.playbook_size == 0


def test_curator_uses_reflector_revision_and_is_idempotent(tmp_path):
    playbook_path = tmp_path / "ace_playbook.json"
    curator = Curator(playbook_path)
    proposals = GeneratorOutput(proposals=[make_proposal()])
    reviews = ReflectorOutput(reviews=[make_review(
        verdict="revise",
        revised_title="Search local knowledge when needed",
        revised_lesson="Use local search when a response depends on project knowledge.",
    )])
    experiences = [Experience(
        execution_id="exec-1",
        task_id="know_01",
        task_input="Question",
    )]

    first = curator.curate(proposals, reviews, experiences)
    second = curator.curate(proposals, reviews, experiences)

    saved = json.loads(playbook_path.read_text())
    assert first.added == ["p1"]
    assert second.added == []
    assert second.updated == []
    assert saved[0]["title"] == "Search local knowledge when needed"


def test_curated_lessons_are_searchable(monkeypatch, tmp_path):
    playbook_path = tmp_path / "ace_playbook.json"
    playbook_path.write_text(json.dumps([{
        "id": "p1",
        "title": "Project-specific debugging",
        "content": "Inspect the execution trace before debugging tool failures.",
    }]))
    monkeypatch.setattr(tools, "ACE_PLAYBOOK_PATH", playbook_path)

    results = tools.search_knowledge("execution trace debugging")

    assert results["results"][0]["title"] == "Project-specific debugging"
