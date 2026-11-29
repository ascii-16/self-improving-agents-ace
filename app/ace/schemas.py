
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
