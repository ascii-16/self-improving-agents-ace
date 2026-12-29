
import json
from uuid import uuid4

from app.llm import OllamaClient, OPTIMIZER_MODEL
from app.ace.schemas import Experience, GeneratorOutput


BATCH_SIZE = 5

SYSTEM_PROMPT = """
You are the Generator component of an Agentic Context Engineering system.

Analyze agent execution experiences and propose reusable behavioral lessons.

Identify:
1. Recurring successful strategies.
2. Recurring failure patterns.
3. Unnecessary tool usage or missed tool opportunities.
4. Actionable improvements to future agent behavior.

Rules:
- Only cite execution IDs present in the supplied experiences.
- Do not invent evidence.
- Do not assume correlation proves causation.
- Prefer reusable strategies over task-specific instructions.
- Do not propose benchmark or evaluator changes.
- Do not propose source-code modifications.
- A single observation may produce a hypothesis, but use low confidence.
- Return no more than 3 proposals per batch.
- Return an empty proposals list if no useful lesson exists.

Return JSON matching the supplied schema.
"""


class Generator:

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
                        "result": tool.result,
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

    def _generate_batch(
        self,
        experiences: list[Experience],
    ) -> GeneratorOutput:

        experience_data = self._serialize_experiences(experiences)

        response = self.llm.chat(
            messages=[
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": (
                        f"Analyze these {len(experience_data)} experiences "
                        "and identify reusable lessons:\n\n"
                        f"{json.dumps(experience_data, indent=2)}"
                    ),
                },
            ],
            format=GeneratorOutput.model_json_schema(),
            think=False,
        )

        content = response.message.content or ""

        if not content.strip():
            raise RuntimeError(
                "Optimizer returned empty content. "
                f"Reason: {response.done_reason}, "
                f"Prompt tokens: {response.prompt_eval_count}, "
                f"Output tokens: {response.eval_count}"
            )

        if response.done_reason == "length":
            raise RuntimeError(
                "Optimizer hit its generation limit. "
                f"Prompt tokens: {response.prompt_eval_count}, "
                f"Output tokens: {response.eval_count}"
            )

        return GeneratorOutput.model_validate_json(content)

    def _validate_proposals(
        self,
        generated: GeneratorOutput,
        experiences: list[Experience],
    ) -> list:

        valid_executions = {
            exp.execution_id: exp
            for exp in experiences
        }

        validated = []

        for proposal in generated.proposals:
            evidence_ids = set(proposal.evidence_execution_ids)

            if not evidence_ids:
                continue

            if not evidence_ids.issubset(valid_executions):
                continue

            task_ids = sorted({
                valid_executions[eid].task_id
                for eid in evidence_ids
                if valid_executions[eid].task_id
            })

            validated.append(
                proposal.model_copy(
                    update={
                        "proposal_id": str(uuid4()),
                        "evidence_task_ids": task_ids,
                    }
                )
            )

        return validated

    def generate(
        self,
        experiences: list[Experience],
    ) -> GeneratorOutput:

        if not experiences:
            return GeneratorOutput(proposals=[])

        all_proposals = []

        batches = [
            experiences[i:i + BATCH_SIZE]
            for i in range(0, len(experiences), BATCH_SIZE)
        ]

        print(f"Generating lessons from {len(batches)} batches")

        for index, batch in enumerate(batches, start=1):
            print(
                f"\nProcessing batch {index}/{len(batches)} "
                f"({len(batch)} experiences)"
            )

            generated = self._generate_batch(batch)

            validated = self._validate_proposals(
                generated,
                batch,
            )

            print(f"Valid proposals: {len(validated)}")

            all_proposals.extend(validated)

        return GeneratorOutput(
            proposals=all_proposals
        )
