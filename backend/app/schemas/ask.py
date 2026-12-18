from typing import Any, Literal

from pydantic import BaseModel, Field

Intent = Literal[
    "price_history", "price_drops", "best_value", "explanation", "product_lookup", "other"
]


# ---------- structured output produced by the LLM ----------


class EvidenceRef(BaseModel):
    source_id: str = Field(description="Evidence id from a tool result: Q1, Q2 ... or D1, D2 ...")
    supports: str = Field(description="Which statement of the answer this source supports")


class LLMAnswer(BaseModel):
    """The JSON object the model must return as its final message."""

    answer: str = Field(
        description="Answer in the user's language (markdown allowed). Cite sources inline "
        "as [Q1], [D2]. Every number must come from a tool result."
    )
    intent: Intent
    product_ids: list[int] = Field(description="Products the answer is about")
    evidence: list[EvidenceRef]
    confidence: Literal["high", "medium", "low"]
    limitations: str = Field(description="What the data cannot answer; empty string if nothing")


# ---------- API ----------


class AskIn(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    debug: bool = Field(False, description="Include the full orchestration trace")


class Citation(BaseModel):
    id: str
    kind: Literal["sql", "document"]
    tool: str
    args: dict
    summary: str
    supports: str | None = None
    text: str | None = Field(None, description="Chunk text for document citations")


class GroundingReport(BaseModel):
    passed: bool
    numbers_checked: int
    unsupported_numbers: list[str]
    unknown_citations: list[str]
    uncited: bool = Field(description="Answer has no inline citations at all")


class ToolCallTrace(BaseModel):
    round: int
    name: str
    input: dict
    is_error: bool
    duration_ms: float
    output: dict | None = None


class LLMCallTrace(BaseModel):
    round: int
    stop_reason: str | None
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    duration_ms: float


class AskTrace(BaseModel):
    model: str
    llm_calls: list[LLMCallTrace]
    tool_calls: list[ToolCallTrace]
    grounding_retries: int


class AskResponse(BaseModel):
    question: str
    answer: str
    intent: Intent
    confidence: Literal["high", "medium", "low"]
    limitations: str
    product_ids: list[int]
    citations: list[Citation]
    grounding: GroundingReport
    data: dict[str, Any] = Field(
        default_factory=dict,
        description="Raw SQL results by evidence id (for charts in the UI)",
    )
    cached: bool = False
    latency_ms: float
    usage: dict[str, int]
    trace: AskTrace | None = None
