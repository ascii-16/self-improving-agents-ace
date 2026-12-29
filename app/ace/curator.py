import json
from pathlib import Path

from app.ace.schemas import (
    CuratorResult,
    Experience,
    GeneratorOutput,
    PlaybookLesson,
    ReflectorOutput,
)


PLAYBOOK_PATH = Path("data/ace_playbook.json")


class Curator:
    def __init__(self, playbook_path: Path = PLAYBOOK_PATH):
        self.playbook_path = playbook_path

    def curate(
        self,
        proposals: GeneratorOutput,
        reviews: ReflectorOutput,
        experiences: list[Experience],
    ) -> CuratorResult:
        proposal_by_id = {
            proposal.proposal_id: proposal
            for proposal in proposals.proposals
        }
        if len(proposal_by_id) != len(proposals.proposals):
            raise ValueError("Generator returned duplicate proposal IDs.")

        review_by_id = {
            review.proposal_id: review
            for review in reviews.reviews
        }
        if len(review_by_id) != len(reviews.reviews):
            raise ValueError("Reflector returned duplicate proposal reviews.")

        proposal_ids = set(proposal_by_id)
        review_ids = set(review_by_id)
        if proposal_ids != review_ids:
            raise ValueError(
                "Reflector reviews must correspond exactly to proposals. "
                f"Missing: {sorted(proposal_ids - review_ids)}; "
                f"Unknown: {sorted(review_ids - proposal_ids)}"
            )

        experiences_by_id = {
            experience.execution_id: experience
            for experience in experiences
        }
        if len(experiences_by_id) != len(experiences):
            raise ValueError("Experiences contain duplicate execution IDs.")

        if self.playbook_path.exists():
            saved_data = json.loads(
                self.playbook_path.read_text(encoding="utf-8")
            )
            if not isinstance(saved_data, list):
                raise ValueError("ACE playbook must contain a JSON list.")
            playbook = [
                PlaybookLesson.model_validate(item)
                for item in saved_data
            ]
        else:
            playbook = []

        lessons_by_id = {lesson.id: lesson for lesson in playbook}
        if len(lessons_by_id) != len(playbook):
            raise ValueError("ACE playbook contains duplicate lesson IDs.")

        added = []
        updated = []
        skipped = []
        skipped_reasons = {}

        for proposal_id, proposal in proposal_by_id.items():
            review = review_by_id[proposal_id]
            if review.verdict not in {"accept", "revise"}:
                skipped.append(proposal_id)
                skipped_reasons[proposal_id] = (
                    f"Reflector verdict was {review.verdict!r}."
                )
                continue
            if not review.evidence_valid:
                skipped.append(proposal_id)
                skipped_reasons[proposal_id] = (
                    "Reflector marked the evidence invalid."
                )
                continue

            evidence_ids = set(proposal.evidence_execution_ids)
            if not evidence_ids:
                raise ValueError(
                    f"Approved proposal {proposal_id} has no evidence."
                )
            unknown_evidence = evidence_ids - set(experiences_by_id)
            if unknown_evidence:
                raise ValueError(
                    f"Approved proposal {proposal_id} references unknown "
                    f"executions: {sorted(unknown_evidence)}"
                )

            if review.verdict == "revise":
                title = (review.revised_title or "").strip()
                content = (review.revised_lesson or "").strip()
                if not title or not content:
                    skipped.append(proposal_id)
                    skipped_reasons[proposal_id] = (
                        "Reflector returned a revise verdict without both "
                        "a revised title and lesson."
                    )
                    continue
            else:
                title = proposal.title
                content = proposal.lesson

            lesson = PlaybookLesson(
                id=proposal_id,
                category=proposal.category,
                title=title,
                content=content,
                when_to_apply=proposal.when_to_apply,
                evidence_execution_ids=sorted(evidence_ids),
                evidence_task_ids=sorted({
                    experiences_by_id[execution_id].task_id
                    for execution_id in evidence_ids
                    if experiences_by_id[execution_id].task_id
                }),
                observed_pattern=proposal.observed_pattern,
                rationale=proposal.rationale,
                review_rationale=review.rationale,
                generalizability=review.generalizability,
            )

            existing = lessons_by_id.get(proposal_id)
            if existing is None:
                added.append(proposal_id)
                playbook.append(lesson)
            elif existing != lesson:
                updated.append(proposal_id)
                playbook[playbook.index(existing)] = lesson
            lessons_by_id[proposal_id] = lesson

        self.playbook_path.parent.mkdir(parents=True, exist_ok=True)
        self.playbook_path.write_text(
            json.dumps(
                [lesson.model_dump(mode="json") for lesson in playbook],
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

        return CuratorResult(
            added=added,
            updated=updated,
            skipped=skipped,
            skipped_reasons=skipped_reasons,
            playbook_size=len(playbook),
        )
