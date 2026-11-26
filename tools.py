import os
import re
import time
from typing import Any
from google import genai
from google.genai import types

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
PRIMARY_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
FALLBACK_MODELS = list(dict.fromkeys([PRIMARY_MODEL, "gemini-3.8-flash-lite"]))

_client: genai.Client | None = None

PROSPECT_CATALOG: dict[str, dict[str, Any]] = {
    "d2c": {
        "company_name": "KayaVeda Naturals",
        "sector": "D2C Skincare & Wellness",
        "city": "Bengaluru",
        "daily_inquiries": 140,
        "manual_mins_per_case": 6,
        "hourly_ops_cost_inr": 240,
        "bottlenecks": [
            "High COD RTO & pre-dispatch address verification drop-off",
            "Repetitive WISMO order status & return queries on WhatsApp/Instagram",
            "Manual lead-to-sheet logging from Meta ad forms",
        ],
        "primary_channel": "WhatsApp + Shopify + Meta Leads",
    },
    "clinic": {
        "company_name": "SmileCraft Dental & Ortho",
        "sector": "Multi-Chair Dental & Aesthetic Clinic",
        "city": "Bengaluru",
        "daily_inquiries": 85,
        "manual_mins_per_case": 7,
        "hourly_ops_cost_inr": 260,
        "bottlenecks": [
            "Slow response to inbound implant/aligner inquiries outside clinic hours",
            "Front-desk time spent confirming appointments & sending prep instructions",
            "Unfollowed warm leads who asked for INR treatment estimates",
        ],
        "primary_channel": "WhatsApp + Google Maps/Ads + Calendar",
    },
    "agency": {
        "company_name": "GrowthPulse Performance Media",
        "sector": "B2B & D2C Performance Marketing Agency",
        "city": "Bengaluru",
        "daily_inquiries": 110,
        "manual_mins_per_case": 6,
        "hourly_ops_cost_inr": 300,
        "bottlenecks": [
            "Clients ask for WhatsApp lead bots & CRM sync that media buyers cannot build in-house",
            "Manual weekly campaign & lead-quality summary prep across client accounts",
            "Missed fast follow-ups on high-intent ad leads during peak hours",
        ],
        "primary_channel": "White-Label Client WhatsApp + CRM + Sheets",
    },
}


def get_genai_client() -> genai.Client | None:
    global _client
    if not GEMINI_API_KEY:
        return None
    if _client is None:
        _client = genai.Client(api_key=GEMINI_API_KEY)
    return _client


def detect_prospect_profile(query: str) -> dict[str, Any]:
    """Match or build a prospect profile from the user's prompt."""
    q = query.strip()
    lower = q.lower()

    if any(k in lower for k in ("clinic", "dental", "hospital", "doctor", "smilecraft", "health")):
        base = dict(PROSPECT_CATALOG["clinic"])
    elif any(k in lower for k in ("agency", "marketing", "growthpulse", "white-label", "white label", "shopify")):
        base = dict(PROSPECT_CATALOG["agency"])
    else:
        base = dict(PROSPECT_CATALOG["d2c"])

    m = re.search(r"\b(?:for|pitch|target)\s+([A-Z][A-Za-z0-9&\-. ]{2,28})", q)
    if m:
        candidate = m.group(1).strip().rstrip(".,")
        if candidate.lower() not in ("a", "an", "the", "my", "our", "indian", "bengaluru"):
            base["company_name"] = candidate

    for city in ("Bengaluru", "Mumbai", "Delhi", "Pune", "Hyderabad", "Chennai", "Jaipur", "Jamshedpur"):
        if city.lower() in lower:
            base["city"] = city
            break

    return base


def compute_inr_roi_and_tier(profile: dict[str, Any]) -> dict[str, Any]:
    """Deterministic INR leakage and package tier calculator."""
    daily_vol = int(profile.get("daily_inquiries", 100))
    mins = int(profile.get("manual_mins_per_case", 6))
    rate = int(profile.get("hourly_ops_cost_inr", 250))

    hours_saved = max(25, round(((daily_vol * mins) / 60.0) * 30 * 0.75))
    monthly_leakage_inr = hours_saved * rate

    if monthly_leakage_inr >= 95000:
        tier = "Custom Operations Stack (₹24,999)"
        care = 3999
    elif monthly_leakage_inr >= 45000:
        tier = "Growth Revenue Suite (₹11,999)"
        care = 2499
    else:
        tier = "Starter Pilot (₹4,999)"
        care = 1499

    return {
        "hours_saved_per_month": hours_saved,
        "estimated_monthly_leakage_inr": monthly_leakage_inr,
        "recommended_tier": tier,
        "monthly_care_inr": care,
        "value_hook": f"Reclaims ~{hours_saved} hrs/mo (~₹{monthly_leakage_inr:,}/mo operational value) starting at {tier}.",
    }


def check_outreach_quality(draft: str, strategy: dict[str, Any]) -> dict[str, Any]:
    """Deterministic QA check for INR clarity, package mention, and completeness."""
    issues: list[str] = []
    leakage = int(strategy["estimated_monthly_leakage_inr"])

    if "₹" not in draft:
        issues.append("Include clear INR (₹) figures for estimated monthly savings and setup pricing.")

    if str(leakage) not in draft and f"₹{leakage:,}" not in draft:
        issues.append(f"Reference the calculated monthly value estimate (₹{leakage:,}/mo).")

    if len(draft.strip()) < 110:
        issues.append("Expand outreach copy with a concrete bottleneck hook, INR ROI, and low-friction next step.")

    return {"passed": len(issues) == 0, "issues": issues}


def call_llm_with_cascade(prompt: str, system_instruction: str, temperature: float = 0.25) -> tuple[str | None, str]:
    client = get_genai_client()
    if client is None:
        return None, "GEMINI_API_KEY missing"

    last_err = ""
    for model_name in FALLBACK_MODELS:
        for attempt in range(2):
            try:
                resp = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=system_instruction,
                        temperature=temperature,
                    ),
                )
                text = (resp.text or "").strip()
                if text:
                    return text, model_name
            except Exception as exc:
                last_err = str(exc)
                if any(k in last_err for k in ("503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED")) and attempt == 0:
                    time.sleep(1.2)
                    continue
                break
    return None, last_err or "LLM unavailable"


def deterministic_squad_fallback(profile: dict[str, Any], strategy: dict[str, Any], feedback: str = "") -> str:
    """Zero-downtime fallback when Gemini API is unavailable or rate-limited."""
    comp = profile["company_name"]
    city = profile["city"]
    pain = profile["bottlenecks"][0]
    hrs = strategy["hours_saved_per_month"]
    leakage = strategy["estimated_monthly_leakage_inr"]
    tier = strategy["recommended_tier"]
    care = strategy["monthly_care_inr"]
    rev_note = f"\n[QA Revision Applied: {feedback}]" if feedback else ""

    return (
        f"Account Teardown — {comp} ({city} | {profile['sector']})\n"
        f"• Top Bottleneck: {pain}\n"
        f"• Estimated Value: ~{hrs} hrs/mo (~₹{leakage:,}/mo)\n"
        f"• Recommended Offer: {tier} (+ ₹{care:,}/mo optional care)\n\n"
        f"Outreach Message (LinkedIn / WhatsApp):\n"
        f"\"Hi team at {comp}, noticed how {pain.lower()} can slow down {city} operations. "
        f"At AetherFlow AI Studio, we build practical AI agents that can reclaim ~{hrs} hrs/mo (~₹{leakage:,}/mo in value), "
        f"starting with a {tier} delivered in 3–5 days. Happy to share a 2-minute live walkthrough if useful.\""
        f"{rev_note}"
    )
