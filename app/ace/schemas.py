
from typing import Any, Literal

from pydantic import BaseModel, Field


class ToolInteraction(BaseModel):
    tool_call_id: str
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result: Any = None
    iteration: int = 0
    failed: bool = False


class Experience(BaseModel):
    execution_id: str
    task_id: str | None = None

    task_input: str
    final_output: str | None = None

    model: str | None = None
    iterations: int = 0

    tools_used: list[ToolInteraction] = Field(default_factory=list)

    evaluation_score: float | None = None
    evaluation_success: bool | None = None
    tool_correct: bool | None = None

    outcome: Literal[
        "success",
        "failure",
        "unknown",
    ] = "unknown"

    observations: list[str] = Field(default_factory=list)


class LessonProposal(BaseModel):
    proposal_id: str
    category: Literal[
        "tool_usage",
        "reasoning_strategy",
        "workflow",
        "failure_prevention",
        "verification",
    ]

    title: str
    lesson: str
    when_to_apply: list[str] = Field(default_factory=list)

    evidence_execution_ids: list[str]
    evidence_task_ids: list[str] = Field(default_factory=list)

    observed_pattern: str
    rationale: str


class GeneratorOutput(BaseModel):
    proposals: list[LessonProposal]


class ProposalReview(BaseModel):
    proposal_id: str

    verdict: Literal[
        "accept",
        "revise",
        "reject",
        "merge",
    ]

    evidence_valid: bool

    generalizability: Literal[
        "high",
        "medium",
        "low",
    ]

    issues: list[str] = Field(default_factory=list)

    revised_title: str | None = None
    revised_lesson: str | None = None

    merge_with: list[str] = Field(default_factory=list)

    rationale: str


class ReflectorOutput(BaseModel):
    reviews: list[ProposalReview]


class PlaybookLesson(BaseModel):
    id: str
    category: Literal[
        "tool_usage",
        "reasoning_strategy",
        "workflow",
        "failure_prevention",
        "verification",
    ]
    title: str
    content: str
    when_to_apply: list[str] = Field(default_factory=list)
    evidence_execution_ids: list[str]
    evidence_task_ids: list[str] = Field(default_factory=list)
    observed_pattern: str
    rationale: str
    review_rationale: str
    generalizability: Literal["high", "medium", "low"]


class CuratorResult(BaseModel):
    added: list[str] = Field(default_factory=list)
    updated: list[str] = Field(default_factory=list)
    skipped: list[str] = Field(default_factory=list)
    skipped_reasons: dict[str, str] = Field(default_factory=dict)
    playbook_size: int
