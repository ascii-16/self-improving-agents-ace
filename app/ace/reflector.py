
import json

from app.llm import OllamaClient, OPTIMIZER_MODEL
from app.ace.schemas import (
    Experience,
    GeneratorOutput,
    ReflectorOutput,
)


SYSTEM_PROMPT = """
You are the Reflector component of an Agentic Context Engineering system.

Your job is to critically review candidate lessons proposed by the Generator.

You receive:
1. Original agent execution experiences.
2. Candidate lessons generated from those experiences.

Evaluate every proposal using these criteria:

1. Evidence validity
   - Do the cited executions actually support the proposal?
   - Does the observed pattern match the lesson?
   - Is the rationale supported by the evidence?

2. Generalizability
   - Can the lesson apply to multiple relevant tasks?
   - Is it overly specific to the benchmark examples?
   - Is there enough evidence to justify a reusable rule?

3. Redundancy
   - Do multiple proposals describe substantially the same behavior?
   - Can overlapping proposals be merged?

4. Causal scrutiny
   - Does the evidence establish the claimed improvement?
   - Do not confuse correlation with causation.
   - Search results being used does not prove they caused answer accuracy.

5. Actionability
   - Could an agent apply this lesson during execution?
   - Is the lesson specific enough to guide behavior?

Verdicts:

accept:
The proposal is evidence-supported, sufficiently generalizable,
and actionable.

revise:
The core idea is useful, but its wording, scope, or claims need correction.

reject:
The proposal is unsupported, misleading, redundant, or not useful.

merge:
The proposal substantially overlaps another proposal.
Specify the other proposal IDs in merge_with.

Rules:
- Review every supplied proposal exactly once.
- Never invent proposal IDs or execution IDs.
- Do not introduce new lessons.
- Do not modify the original evidence.
- Do not assume a high search relevance score means factual correctness.
- Do not accept a proposal merely because its cited executions succeeded.
- Be critical, but do not reject useful lessons simply because the dataset is small.
- Use low generalizability when evidence is limited.
- Use the revise verdict only when both revised_title and revised_lesson are
  provided; otherwise reject the proposal.
- If merging, identify the other proposal IDs.
- Keep each rationale concise (one or two sentences).
- Return only JSON matching the supplied schema.
"""


class Reflector:

    def __init__(self):
        self.llm = OllamaClient(model=OPTIMIZER_MODEL)

    def _serialize_experiences(
        self,
        experiences: list[Experience],
    ) -> list[dict]:

        return [
            {
                "execution_id": exp.execution_id,
                "task_id": exp.task_id,
                "task_input": exp.task_input,
                "final_output": exp.final_output,
                "tools_used": [
                    {
                        "tool": tool.tool,
                        "arguments": tool.arguments,
                        "failed": tool.failed,
                    }
                    for tool in exp.tools_used
                ],
                "evaluation_score": exp.evaluation_score,
                "evaluation_success": exp.evaluation_success,
                "tool_correct": exp.tool_correct,
                "outcome": exp.outcome,
                "observations": exp.observations,
            }
            for exp in experiences
        ]

    def reflect(
        self,
        proposals: GeneratorOutput,
        experiences: list[Experience],
    ) -> ReflectorOutput:

        if not proposals.proposals:
            return ReflectorOutput(reviews=[])

        if not experiences:
            raise ValueError(
                "Experiences are required to review proposals."
            )

        valid_execution_ids = {
            exp.execution_id
            for exp in experiences
        }

        proposal_ids = {
            proposal.proposal_id
            for proposal in proposals.proposals
        }

        # Reject proposals containing fabricated or unavailable evidence.
        for proposal in proposals.proposals:
            missing_ids = (
                set(proposal.evidence_execution_ids)
                - valid_execution_ids
            )

            if missing_ids:
                raise ValueError(
                    f"Proposal {proposal.proposal_id} references "
                    f"unknown executions: {sorted(missing_ids)}"
                )

        payload = {
            "experiences": self._serialize_experiences(experiences),
            "proposals": [
                proposal.model_dump(mode="json")
                for proposal in proposals.proposals
            ],
        }

        response = self.llm.chat(
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": (
                        "Review the following candidate lessons against "
                        "the original execution evidence.\n\n"
                        f"{json.dumps(payload, indent=2)}"
                    ),
                },
            ],
            format=ReflectorOutput.model_json_schema(),
            think=False,
        )

        content = response.message.content or ""

        if not content.strip():
            raise RuntimeError(
                "Reflector returned empty content. "
                f"Reason: {response.done_reason}, "
                f"Prompt tokens: {response.prompt_eval_count}, "
                f"Output tokens: {response.eval_count}"
            )

        if response.done_reason == "length":
            raise RuntimeError(
                "Reflector hit its generation limit. "
                f"Prompt tokens: {response.prompt_eval_count}, "
                f"Output tokens: {response.eval_count}"
            )

        result = ReflectorOutput.model_validate_json(content)

        # Validate that the model reviewed exactly the supplied proposals.
        reviewed_ids = [
            review.proposal_id
            for review in result.reviews
        ]

        if len(reviewed_ids) != len(set(reviewed_ids)):
            raise ValueError("Reflector returned duplicate reviews.")

        if set(reviewed_ids) != proposal_ids:
            raise ValueError(
                "Reflector did not review exactly the supplied proposals. "
                f"Missing: {sorted(proposal_ids - set(reviewed_ids))}; "
                f"Unknown: {sorted(set(reviewed_ids) - proposal_ids)}"
            )

        # Validate merge references.
        for review in result.reviews:
            invalid_merge_ids = (
                set(review.merge_with) - proposal_ids
            )

            if review.proposal_id in review.merge_with:
                raise ValueError(
                    f"Proposal {review.proposal_id} cannot merge with itself."
                )

            if invalid_merge_ids:
                raise ValueError(
                    f"Unknown merge targets: {sorted(invalid_merge_ids)}"
                )

            if review.verdict == "merge" and not review.merge_with:
                raise ValueError(
                    f"Proposal {review.proposal_id} has a merge verdict "
                    "but no merge targets."
                )

        return result
