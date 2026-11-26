from schemas import (
    AccountProfile,
    AgentHandoffTrace,
    MultiAgentState,
    PitchStrategy,
    SquadResponse,
)
from tools import (
    call_llm_with_cascade,
    check_outreach_quality,
    compute_inr_roi_and_tier,
    detect_prospect_profile,
    deterministic_squad_fallback,
)

SQUAD_CHECKPOINTS: dict[str, MultiAgentState] = {}

SCOUT_SYSTEM = (
    "You are the Scout Agent for AetherFlow AI Studio (Bengaluru). "
    "Summarize the prospect's operational bottlenecks in 2 short bullet points (max 18 words each). Plain text only."
)

COPYWRITER_SYSTEM = (
    "You are the Outreach Copywriter Agent for AetherFlow AI Studio in Bengaluru. "
    "Write a concise, practical LinkedIn DM / WhatsApp pitch to the prospect using the exact ₹ savings estimate "
    "and recommended package tier provided. Avoid hype; keep it direct and helpful. "
    "If QA feedback is provided, fix every listed issue."
)

QA_SYSTEM = (
    "You are the QA Critic Agent reviewing B2B outreach copy. "
    "Check that it mentions INR (₹) value, fits the target business naturally, and has a clear low-pressure call to action. "
    "Reply 'PASS' or 'FAIL: <short reason>'."
)


def run_pitch_squad(session_id: str, message: str) -> SquadResponse:
    traces: list[AgentHandoffTrace] = []
    query = message.strip()

    # 1. Scout Agent
    raw_profile = detect_prospect_profile(query)
    scout_notes, s_meta = call_llm_with_cascade(
        f"Company: {raw_profile['company_name']} ({raw_profile['sector']}, {raw_profile['city']})\n"
        f"Channels: {raw_profile['primary_channel']}\n"
        f"Known bottlenecks: {raw_profile['bottlenecks']}\nUser prompt: {query}",
        SCOUT_SYSTEM,
        temperature=0.2,
    )
    bottlenecks = raw_profile["bottlenecks"]
    if scout_notes:
        parsed = [ln.lstrip("-•*0123456789. ").strip() for ln in scout_notes.splitlines() if ln.strip()]
        if parsed:
            bottlenecks = parsed[:3]
        traces.append(AgentHandoffTrace(agent="Scout", summary=f"Profiled {raw_profile['company_name']} ({s_meta})", detail=" | ".join(bottlenecks)))
    else:
        traces.append(AgentHandoffTrace(agent="Scout", summary=f"Loaded {raw_profile['company_name']} profile", detail=" | ".join(bottlenecks)))

    account = AccountProfile(
        company_name=raw_profile["company_name"],
        sector=raw_profile["sector"],
        city=raw_profile["city"],
        bottlenecks=bottlenecks,
        primary_channel=raw_profile["primary_channel"],
    )

    # 2. ROI & Pricing Strategist Agent
    roi_data = compute_inr_roi_and_tier(raw_profile)
    strategy = PitchStrategy(**roi_data)
    traces.append(
        AgentHandoffTrace(
            agent="ROI Strategist",
            summary=f"Mapped ~₹{strategy.estimated_monthly_leakage_inr:,}/mo value -> {strategy.recommended_tier}",
            detail=f"{strategy.hours_saved_per_month} hrs/mo reclaimed | ₹{strategy.monthly_care_inr:,}/mo care",
        )
    )

    state = MultiAgentState(
        thread_id=session_id,
        target_query=query,
        account=account,
        strategy=strategy,
        status="strategized",
    )

    # 3. Copywriter <-> QA Critic Handoff Loop (max 2 revisions)
    while True:
        cw_prompt = (
            f"Target Company: {account.company_name} ({account.sector}, {account.city})\n"
            f"Key Bottlenecks: {', '.join(account.bottlenecks)}\n"
            f"Monthly Hours Saved: {strategy.hours_saved_per_month} hrs\n"
            f"Estimated Monthly Value: ₹{strategy.estimated_monthly_leakage_inr:,}/mo\n"
            f"Recommended Tier: {strategy.recommended_tier} (optional ₹{strategy.monthly_care_inr:,}/mo care)\n"
            + (f"QA Critic Feedback to Fix: {state.qa_feedback}\n" if state.qa_feedback else "")
        )
        draft, c_meta = call_llm_with_cascade(cw_prompt, COPYWRITER_SYSTEM, temperature=0.3)
        if draft:
            traces.append(AgentHandoffTrace(agent="Copywriter", summary=f"Drafted outreach pitch ({c_meta})", detail=f"{len(draft)} chars"))
        else:
            draft = deterministic_squad_fallback(raw_profile, roi_data, feedback=state.qa_feedback)
            traces.append(AgentHandoffTrace(agent="Fallback", summary="Used deterministic fallback pitch generator", detail=c_meta))

        state.outreach_draft = draft
        state.status = "revised" if state.revision_count > 0 else "drafted"

        qa_det = check_outreach_quality(draft, roi_data)
        if not qa_det["passed"]:
            reason = "; ".join(qa_det["issues"])
            state.qa_passed = False
            state.qa_feedback = reason
            traces.append(AgentHandoffTrace(agent="QA Critic", summary="Flagged pitch gap — sending back for revision", detail=reason))
        else:
            verdict, q_meta = call_llm_with_cascade(
                f"Target: {account.company_name}\nExpected INR Value: ₹{strategy.estimated_monthly_leakage_inr:,}/mo\n\nPitch:\n{draft}",
                QA_SYSTEM,
                temperature=0.0,
            )
            if verdict and verdict.upper().startswith("FAIL"):
                reason = verdict.split(":", 1)[-1].strip() or "Tighten INR hook and CTA"
                state.qa_passed = False
                state.qa_feedback = reason
                traces.append(AgentHandoffTrace(agent="QA Critic", summary=f"Requested copy polish ({q_meta})", detail=reason))
            else:
                state.qa_passed = True
                state.qa_feedback = "INR ROI, tier alignment & tone approved"
                traces.append(AgentHandoffTrace(agent="QA Critic", summary="Approved outreach pitch", detail="All checks passed"))

        if state.qa_passed:
            state.final_pitch = draft
            state.status = "approved"
            break

        if state.revision_count >= state.max_revisions:
            state.final_pitch = f"{draft}\n\nNote (QA Flag): {state.qa_feedback}"
            state.status = "escalated"
            break

        state.revision_count += 1

    SQUAD_CHECKPOINTS[session_id] = state

    return SquadResponse(
        session_id=session_id,
        reply=state.final_pitch,
        company_name=account.company_name,
        recommended_tier=strategy.recommended_tier,
        estimated_monthly_leakage_inr=strategy.estimated_monthly_leakage_inr,
        status=state.status,
        revision_count=state.revision_count,
        traces=traces,
        state_snapshot=state.model_dump(),
    )
