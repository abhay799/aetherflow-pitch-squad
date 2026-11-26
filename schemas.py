from typing import Any, Literal
from pydantic import BaseModel, Field


class AccountProfile(BaseModel):
    company_name: str
    sector: str
    city: str = "Bengaluru"
    bottlenecks: list[str] = Field(default_factory=list)
    primary_channel: str = "WhatsApp + CRM"


class PitchStrategy(BaseModel):
    estimated_monthly_leakage_inr: int = 0
    hours_saved_per_month: int = 0
    recommended_tier: str = "Starter Pilot (₹4,999)"
    monthly_care_inr: int = 1499
    value_hook: str = ""


class MultiAgentState(BaseModel):
    """Shared state passed across Scout -> ROI Strategist -> Copywriter -> QA Critic."""

    thread_id: str
    target_query: str
    account: AccountProfile = Field(
        default_factory=lambda: AccountProfile(company_name="Target Business", sector="Indian B2B/D2C")
    )
    strategy: PitchStrategy = Field(default_factory=PitchStrategy)
    outreach_draft: str = ""
    qa_passed: bool = False
    qa_feedback: str = ""
    revision_count: int = 0
    max_revisions: int = 2
    final_pitch: str = ""
    status: Literal["scouted", "strategized", "drafted", "revised", "approved", "escalated"] = "scouted"


class SquadRequest(BaseModel):
    session_id: str
    message: str


class AgentHandoffTrace(BaseModel):
    agent: Literal["Scout", "ROI Strategist", "Copywriter", "QA Critic", "Fallback"]
    summary: str
    detail: str = ""


class SquadResponse(BaseModel):
    session_id: str
    reply: str
    company_name: str
    recommended_tier: str
    estimated_monthly_leakage_inr: int
    status: str
    revision_count: int
    traces: list[AgentHandoffTrace]
    state_snapshot: dict[str, Any]
