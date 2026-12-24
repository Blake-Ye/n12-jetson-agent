"""Pydantic schemas and evidence-grounding validation for the N12 Jetson agent."""

from __future__ import annotations

from typing import Any, Literal, get_args

from pydantic import BaseModel, Field, field_validator

CacheMode = Literal["off", "within", "prefix"]
Profile = Literal["base", "prompt", "lora", "grounded", "grounded_short"]

DiagnosisStatus = Literal[
    "healthy",
    "memory_growth",
    "service_unresponsive",
    "high_load",
    "thermal_warning",
    "info",
    "unresolved",
]

ActionCode = Literal[
    "none",
    "inspect_service",
    "inspect_memory",
    "inspect_hardware",
    "collect_more_data",
]

ToolName = Literal[
    "get_service_health",
    "get_process_memory_history",
    "get_gpu_and_power",
    "get_jetson_status",
    "get_top_processes",
    "get_service_logs_tail",
]

# Keep the CLI catalog in the same order as the allowed tool names.
TOOL_NAMES: tuple[ToolName, ...] = get_args(ToolName)

SCENARIOS: tuple[str, ...] = (
    "healthy",
    "memory_growth",
    "service_unresponsive",
    "high_load",
    "thermal_warning",
    "info",
)

Outcome = Literal["answered", "replied", "unresolved", "failed"]


# An attempt has an ID even when it failed. Only successful IDs can support a claim.
class ToolObservation(BaseModel):
    """Structured record of a single read-only telemetry tool call."""

    evidence_id: str
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    ok: bool
    source: str = "unknown"
    data: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None


# The model proposes a diagnosis and an action code. No action is executed.
class DiagnosisOutput(BaseModel):
    """Structured final output returned by the diagnostic agent."""

    status: DiagnosisStatus
    action_code: ActionCode
    evidence_ids: list[str] = Field(default_factory=list)
    summary: str

    @field_validator("summary")
    @classmethod
    def _validate_non_empty_summary(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("summary must not be empty")
        return trimmed


# Store the short path for scoring alongside full readings and messages for review.
class RunRecord(BaseModel):
    """Complete execution trace and energy-experiment telemetry for a single run."""

    run_id: str
    case_id: str | None = None
    group_id: str | None = None
    profile: Profile
    backend: str
    model: str
    telemetry_source: str
    system_prompt_sha256: str
    question: str
    elapsed_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cache_mode: CacheMode | None = None
    cached_tokens: int | None = None
    prefill_tokens: int | None = None
    cache_turns: list[dict[str, int]] = Field(default_factory=list)
    tool_calls: int = 0
    retries: int = 0
    outcome: Outcome
    path: list[dict[str, Any]] = Field(default_factory=list)
    diagnosis: DiagnosisOutput | None = None
    failure: dict[str, Any] | str | None = None
    observations: list[ToolObservation] = Field(default_factory=list)
    events: list[dict[str, Any]] = Field(default_factory=list)


# This checks citation validity. Comparing a plan with a gold answer is a separate evaluation step.
def validate_diagnosis_evidence(
    diagnosis: DiagnosisOutput,
    available_evidence_ids: set[str],
    tool_calls: int,
) -> None:
    """Verify that diagnosis evidence_ids are grounded in successful observations.

    Empty ``evidence_ids`` is permitted only for:
    - direct informational replies when ``tool_calls == 0`` and ``status == "info"``
    - ``status == "unresolved"`` when evidence is missing or probes failed
    """
    invalid = [eid for eid in diagnosis.evidence_ids if eid not in available_evidence_ids]
    if invalid:
        raise ValueError(
            f"evidence_ids contain unknown or failed evidence {invalid}; "
            f"available={sorted(available_evidence_ids)}"
        )

    if not diagnosis.evidence_ids:
        is_direct_reply = tool_calls == 0 and diagnosis.status == "info"
        if not is_direct_reply and diagnosis.status != "unresolved":
            raise ValueError(
                "evidence_ids must be non-empty unless status is 'unresolved' "
                "or it is a direct reply with tool_calls=0 and status='info'"
            )
