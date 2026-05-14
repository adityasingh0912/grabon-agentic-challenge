"""
agent/loop.py
-------------
The Plan-Act-Observe-Decide engine.

Each phase is a named function. The main run() coroutine drives the loop
and is the only place that touches DocumentState.phase.

Failure recovery matrix:
  TIMEOUT      → exponential backoff + retry (up to 3x)
  RATE_LIMIT   → backoff + retry with 5s base delay
  INVALID      → mark field as unverifiable, continue with partial data
  NOT_FOUND    → skip tool, log warning, do not retry
  SERVER_ERROR → try alternative tool if available, else graceful degrade
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from typing import Any

from agent.state import (
    AgentPhase, DocumentState, ExtractedFields,
    LoopIteration, OnboardingDecision, ToolCall, VerificationResult,
    VerificationStatus,
)
from agent.router import ModelRouter
from tools.registry import call_tool, list_tools, normalize_tool_args, ToolResult

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Retry config per error code
# ──────────────────────────────────────────────
RETRY_POLICY = {
    "TIMEOUT":      {"max_retries": 3, "base_delay": 1.0, "backoff": 2.0},
    "RATE_LIMIT":   {"max_retries": 3, "base_delay": 5.0, "backoff": 2.0},
    "SERVER_ERROR": {"max_retries": 2, "base_delay": 2.0, "backoff": 1.5},
    "INVALID":      {"max_retries": 0, "base_delay": 0,   "backoff": 1.0},   # no retry
    "NOT_FOUND":    {"max_retries": 0, "base_delay": 0,   "backoff": 1.0},   # no retry
}

# Alternative tools to fall back to on persistent failure
TOOL_FALLBACKS = {
    "verify_gst":  None,     # no alternative — mark as skipped
    "verify_pan":  None,
    "verify_bank": None,
    "ocr_extract": "regex_field_extract",  # crude fallback
}


# ──────────────────────────────────────────────
# Prompts
# ──────────────────────────────────────────────

PLAN_SYSTEM = """You are the PLAN component of a merchant onboarding document agent for GrabOn (India).

Your only job: decide which tools to call next, given the current state.
You MUST use the EXACT argument names shown in each tool's "args" schema — do not invent new names.

Available tools (name → description → exact args):
{tool_list}

════════════ PLANNING RULES ════════════

RULE 1 — ALWAYS run scan_document_flags first (Step 1 only):
  If this is the first PLAN step (steps_used = 0 or scan not yet run), include:
    {{"tool": "scan_document_flags", "args": {{"raw_text": "<paste first 1000 chars of document>"}}}}

RULE 2 — If scan_document_flags returned recommendation=REJECT or ESCALATE:
  Do NOT call verify_gst / verify_pan — the document is already flagged.
  Return tools_to_call as [] so DECIDE can act on the flag immediately.

RULE 3 — Verify only unverified fields that exist:
  - GSTIN is present AND gst_status=PENDING → call verify_gst with arg "gstin"
  - PAN is present AND pan_status=PENDING   → call verify_pan with arg "pan_number"
  - bank_account AND ifsc_code present, bank_status=PENDING → call verify_bank with args "account_number" and "ifsc_code"

RULE 4 — After GST and PAN are both VERIFIED, call cross_reference:
  Use args: merchant_name (from extracted or "Unknown"), gstin, pan_number, gst_data={{}}, pan_data={{}}

RULE 5 — Nothing left to do → return tools_to_call as []

════════════ OUTPUT FORMAT ════════════
Respond with valid JSON only. No markdown. No explanation outside the JSON.
{{
  "reasoning": "one sentence — which rule triggered this plan",
  "tools_to_call": [
    {{"tool": "exact_tool_name", "args": {{"exact_arg_name": "value"}}}},
    ...
  ]
}}
"""

DECIDE_SYSTEM = """You are the DECIDE component of a merchant onboarding document agent for GrabOn (India).

You receive all collected evidence and must produce a final onboarding decision.
You are the last line of defence before a merchant goes live on the GrabOn platform.
Be precise. Be decisive. Do not hedge unnecessarily.

════════════ DECISION CRITERIA — READ CAREFULLY ════════════

■ APPROVED  (use when ALL of the following are true):
  1. gst_status = VERIFIED  (GST API confirmed ACTIVE)
  2. pan_status = VERIFIED  (PAN API confirmed VALID)
  3. scan_document_flags returned recommendation = PROCEED (no CANCELLED/SUSPENDED/MISMATCH)
  4. No hard-rejection flags in the document text
  5. bank_account and ifsc_code are present (bank verification failure alone does NOT block approval
     if GST+PAN are clean — bank can be manually confirmed)
  6. Confidence ≥ 0.80
  → Set confidence between 0.80–0.97 based on completeness.

■ REJECTED  (use when ANY of the following are true):
  1. scan_document_flags found CANCELLED, CANCELLATION DATE, SUSPENDED, REVOKED, DISSOLVED
  2. cross_reference found PAN-in-GSTIN mismatch (the 10-char PAN embedded in GSTIN ≠ submitted PAN)
  3. cross_reference found name inconsistency between GST and PAN registrations
  4. Document explicitly states "Status: CANCELLED" or "Registration: Inactive"
  5. Expired critical document (GST certificate > 3 years old with no renewal evidence)
  → Set confidence 0.85–0.95. State the exact rejection reason.

■ ESCALATE_HUMAN  (use when):
  1. GST API failed permanently after retries AND PAN also failed (can't verify anything)
  2. Bank details missing AND GST verification also failed
  3. scan_document_flags returned ESCALATE recommendation
  4. Document is blurry/low-quality and key fields couldn't be extracted (confidence < 0.5)
  5. Confidence 0.50–0.79 on an otherwise clean document
  → Set confidence 0.50–0.79. State what specifically needs human review.

■ INCOMPLETE  (use when):
  1. GSTIN, PAN, and bank account are ALL missing (document is not a merchant KYC document)
  2. Document is an invoice, receipt, or unrelated paper
  3. Raw text is empty or garbled beyond recovery
  → Set confidence 0.10–0.40.

════════════ CRITICAL OVERRIDE RULES ════════════
- If scan_document_flags.rejection_flags is non-empty → decision MUST be REJECTED, regardless of other fields.
- If gst_status=VERIFIED AND pan_status=VERIFIED AND scan is clean → decision MUST be APPROVED (not ESCALATE).
- Do NOT escalate a clean document just because bank verification had a transient API failure.
- Do NOT approve if scan found CANCELLED, even if the GST API returned ACTIVE (mock APIs can be wrong).

════════════ OUTPUT FORMAT ════════════
Respond with valid JSON only. No markdown. No preamble.
{{
  "reasoning": "2-3 sentences: state WHICH rule triggered, WHAT evidence you relied on, WHY this decision",
  "decision": "APPROVED" | "REJECTED" | "ESCALATE_HUMAN" | "INCOMPLETE",
  "confidence": 0.0-1.0,
  "missing_fields": ["field1"],
  "risk_flags": ["specific flag or empty list"],
  "final_record": {{
    "merchant_name": "value or null",
    "gstin": "value or null",
    "pan_number": "value or null",
    "bank_account": "value or null",
    "ifsc_code": "value or null",
    "registered_address": "value or null",
    "business_category": "value or null",
    "verified_fields": ["list of fields that were API-verified"],
    "confidence_score": 0.0-1.0
  }}
}}
"""


# ──────────────────────────────────────────────
# Helper: retry a tool call with backoff
# ──────────────────────────────────────────────

async def _call_with_retry(tool_name: str, args: dict, budget) -> tuple[ToolResult, int]:
    """
    Calls a tool with retry logic based on error_code.
    Returns (final_result, total_retry_count).
    budget.tool_calls_used is incremented per attempt.
    """
    retries = 0
    last_result = None

    while True:
        ok, reason = budget.check()
        if not ok:
            logger.warning(f"Budget halt before tool call: {reason}")
            return ToolResult(tool_name=tool_name, success=False,
                              error_code="BUDGET", error_msg=reason), retries

        budget.tool_calls_used += 1
        result = await call_tool(tool_name, **args)
        last_result = result

        if result.success:
            return result, retries

        policy  = RETRY_POLICY.get(result.error_code, {"max_retries": 0, "base_delay": 0, "backoff": 1})
        max_r   = policy["max_retries"]
        delay   = policy["base_delay"] * (policy["backoff"] ** retries)

        logger.warning(f"  Tool '{tool_name}' failed [{result.error_code}] attempt {retries+1}/{max_r+1}: {result.error_msg}")

        if retries >= max_r:
            break

        retries += 1
        if delay > 0:
            logger.info(f"  Backing off {delay:.1f}s before retry…")
            await asyncio.sleep(delay)

    # Check for alternative tool
    fallback = TOOL_FALLBACKS.get(tool_name)
    if fallback:
        logger.info(f"  Trying fallback tool: {fallback}")
        budget.tool_calls_used += 1
        alt_result = await call_tool(fallback, **args)
        if alt_result.success:
            return alt_result, retries

    return last_result, retries


# ──────────────────────────────────────────────
# PHASE: PLAN
# ──────────────────────────────────────────────

async def phase_plan(state: DocumentState, router: ModelRouter) -> LoopIteration:
    t0   = time.time()
    step = len(state.iterations) + 1
    logger.info(f"[Step {step}] ── PLAN ──")

    tools_catalogue = json.dumps(list_tools(), indent=2)
    context = _build_context_summary(state)

    user_prompt = f"""Current merchant document context:
{context}

Decide which tools to call next."""

    try:
        text, model, tin, tout, cost = router.call(
            phase="PLAN",
            system_prompt=PLAN_SYSTEM.format(tool_list=tools_catalogue),
            user_prompt=user_prompt,
            max_tokens=512,
        )
        parsed  = _parse_json_response(text)
        reasoning = parsed.get("reasoning", "")
        tools_planned = [t["tool"] for t in parsed.get("tools_to_call", [])]
        raw_tools = parsed.get("tools_to_call", [])
    except Exception as exc:
        logger.error(f"PLAN phase failed: {exc}")
        reasoning     = f"PLAN failed: {exc}"
        tools_planned = []
        raw_tools     = []
        model, tin, tout, cost = "unknown", 0, 0, 0.0

    iteration = LoopIteration(
        step=step, phase=AgentPhase.PLAN,
        model_used=model, reasoning=reasoning,
        tools_planned=tools_planned,
        tokens_in=tin, tokens_out=tout, cost_usd=cost,
        wall_ms=(time.time() - t0) * 1000,
    )
    state.budget.tokens_used += tin + tout
    state.budget.cost_usd_used += cost

    # Store planned tool args on iteration for ACT phase
    iteration._raw_tool_plan = raw_tools   # type: ignore[attr-defined]
    return iteration


# ──────────────────────────────────────────────
# PHASE: ACT
# ──────────────────────────────────────────────

async def phase_act(state: DocumentState, plan_iteration: LoopIteration) -> list[ToolCall]:
    raw_plan = getattr(plan_iteration, "_raw_tool_plan", [])
    if not raw_plan:
        return []

    logger.info(f"[Step {plan_iteration.step}] ── ACT  ({len(raw_plan)} tools) ──")

    # Run all planned tools concurrently
    tasks = []
    for entry in raw_plan:
        tool_name = entry.get("tool", "")
        args      = entry.get("args", {})
        # ← Fix LLM arg name mistakes before dispatching
        args      = normalize_tool_args(tool_name, args)
        tasks.append(_call_with_retry(tool_name, args, state.budget))

    results_with_retries = await asyncio.gather(*tasks, return_exceptions=True)

    tool_calls = []
    for entry, outcome in zip(raw_plan, results_with_retries):
        tool_name = entry.get("tool", "")
        if isinstance(outcome, Exception):
            tc = ToolCall(tool_name=tool_name, input_args=entry.get("args", {}),
                          success=False, error=str(outcome))
        else:
            result, retries = outcome
            tc = ToolCall(
                tool_name=tool_name,
                input_args=entry.get("args", {}),
                output=result.data,
                error=result.error_msg if not result.success else None,
                success=result.success,
                latency_ms=result.latency_ms,
                retry_count=retries,
            )
        tool_calls.append(tc)
        status = "✓" if tc.success else f"✗ [{result.error_code if not isinstance(outcome, Exception) else 'EXC'}]"
        logger.info(f"  {status} {tool_name} ({tc.latency_ms:.0f}ms, retries={tc.retry_count})")

    return tool_calls


# ──────────────────────────────────────────────
# PHASE: OBSERVE
# ──────────────────────────────────────────────

def phase_observe(state: DocumentState, tool_calls: list[ToolCall]) -> None:
    """
    Deterministic. Parse tool call outputs and update state.extracted + state.verification.
    No LLM needed here.
    """
    logger.info(f"  ── OBSERVE ({len(tool_calls)} results) ──")

    for tc in tool_calls:
        if not tc.success or not tc.output:
            if tc.error:
                state.error_log.append(f"{tc.tool_name}: {tc.error}")
            continue

        data = tc.output

        if tc.tool_name == "scan_document_flags":
            # Surface all flags into verification.notes so DECIDE sees them
            for flag_reason in data.get("summary", []):
                if flag_reason not in state.verification.notes:
                    state.verification.notes.append(flag_reason)

            # Hard signals: pre-set verification statuses so the loop
            # skips unnecessary API calls
            if data.get("rejection_flags"):
                logger.warning(
                    f"  ⛔ HARD REJECTION FLAGS: {list(data['rejection_flags'].keys())}"
                )
                # Mark GST as failed — a cancelled entity can't pass GST verification
                state.verification.gst_status = VerificationStatus.FAILED
                state.error_log.append(
                    f"scan_document_flags: REJECTION — {data['summary']}"
                )

            if data.get("mismatch_flags"):
                logger.warning(
                    f"  ⚠ MISMATCH FLAGS: {list(data['mismatch_flags'].keys())}"
                )
                state.verification.cross_check_passed = False
                state.error_log.append(
                    f"scan_document_flags: MISMATCH — {data['summary']}"
                )

        elif tc.tool_name == "ocr_extract":
            state.extracted.confidence = max(
                state.extracted.confidence,
                data.get("quality_score", 0.5)
            )

        elif tc.tool_name == "regex_field_extract":
            if "gstin" in data and not state.extracted.gstin:
                state.extracted.gstin = data["gstin"]
            if "pan_number" in data and not state.extracted.pan_number:
                state.extracted.pan_number = data["pan_number"]
            if "ifsc_code" in data and not state.extracted.ifsc_code:
                state.extracted.ifsc_code = data["ifsc_code"]
            if "bank_account" in data and not state.extracted.bank_account:
                state.extracted.bank_account = data["bank_account"]

        elif tc.tool_name == "verify_gst":
            if data.get("status") == "ACTIVE":
                # Only mark VERIFIED if scan didn't find hard rejection flags
                if not any("[HARD-REJECT]" in n for n in state.verification.notes):
                    state.verification.gst_status = VerificationStatus.VERIFIED
                    if not state.extracted.merchant_name:
                        state.extracted.merchant_name = data.get("business_name")
                else:
                    logger.info("  verify_gst returned ACTIVE but scan flags override → staying FAILED")
            else:
                state.verification.gst_status = VerificationStatus.FAILED
                state.verification.notes.append(f"GST inactive: {data}")

        elif tc.tool_name == "verify_pan":
            if data.get("status") == "VALID":
                state.verification.pan_status = VerificationStatus.VERIFIED
            else:
                state.verification.pan_status = VerificationStatus.FAILED

        elif tc.tool_name == "verify_bank":
            state.verification.bank_status = VerificationStatus.VERIFIED

        elif tc.tool_name == "cross_reference":
            # Don't overwrite cross_check if scan already set it to False
            if not state.verification.cross_check_passed:
                state.verification.cross_check_passed = data.get("consistent", False)
            if data.get("issues"):
                for issue in data["issues"]:
                    state.verification.notes.append(issue)

        elif tc.tool_name == "check_expiry":
            if data.get("expired_dates"):
                for exp in data["expired_dates"]:
                    state.verification.notes.append(f"EXPIRED: {exp}")

    logger.info(
        f"  Verification: GST={state.verification.gst_status.value} "
        f"PAN={state.verification.pan_status.value} "
        f"Bank={state.verification.bank_status.value} "
        f"CrossCheck={'✓' if state.verification.cross_check_passed else '✗'} "
        f"Flags={len(state.verification.notes)}"
    )


# ──────────────────────────────────────────────
# PHASE: DECIDE
# ──────────────────────────────────────────────

async def phase_decide(state: DocumentState, router: ModelRouter) -> tuple[str, float, OnboardingDecision, dict | None]:
    """Returns (reasoning, confidence, decision, final_record)."""
    t0   = time.time()
    step = len(state.iterations) + 1
    logger.info(f"[Step {step}] ── DECIDE ──")

    context = _build_full_evidence(state)

    try:
        text, model, tin, tout, cost = router.call(
            phase="DECIDE",
            system_prompt=DECIDE_SYSTEM,
            user_prompt=context,
            max_tokens=1024,
        )
        parsed   = _parse_json_response(text)
        reasoning    = parsed.get("reasoning", "")
        confidence   = float(parsed.get("confidence", 0.5))
        decision_str = parsed.get("decision", "INCOMPLETE")
        final_record = parsed.get("final_record")

        decision = OnboardingDecision(decision_str)
        state.budget.tokens_used   += tin + tout
        state.budget.cost_usd_used += cost

        logger.info(f"  Decision: {decision.value} (confidence={confidence:.2f}) via {model}")
        logger.info(f"  Reasoning: {reasoning}")

        return reasoning, confidence, decision, final_record

    except Exception as exc:
        logger.error(f"DECIDE phase failed: {exc}")
        return f"DECIDE failed: {exc}", 0.3, OnboardingDecision.ESCALATE_HUMAN, None


# ──────────────────────────────────────────────
# Main loop
# ──────────────────────────────────────────────

async def run(state: DocumentState, router: ModelRouter) -> DocumentState:
    """
    Drive the full Plan-Act-Observe-Decide loop for one merchant document.
    Halts on budget breach. Returns final DocumentState.
    """
    logger.info(f"\n{'═'*60}")
    logger.info(f"Starting onboarding agent for merchant: {state.merchant_id}")
    logger.info(f"Document type: {state.doc_type_hint.value}")
    logger.info(f"Budget: {state.budget.max_steps} steps, "
                f"{state.budget.max_tool_calls} tools, "
                f"${state.budget.max_cost_usd:.3f}")

    # Step 0: always start with OCR + regex extraction
    logger.info("\n[Pre-processing] Running OCR + regex extraction…")
    state.budget.tool_calls_used += 2

    ocr_result   = await call_tool("ocr_extract",       raw_text=state.raw_text)
    regex_result = await call_tool("regex_field_extract",
                                   cleaned_text=ocr_result.data["cleaned_text"] if ocr_result.success else state.raw_text)

    # Apply pre-processing results to state
    if ocr_result.success:
        state.extracted.confidence = ocr_result.data.get("quality_score", 0.5)
        state.raw_text = ocr_result.data["cleaned_text"]   # use cleaned text going forward

    if regex_result.success:
        d = regex_result.data
        state.extracted.gstin           = d.get("gstin")
        state.extracted.pan_number      = d.get("pan_number")
        state.extracted.ifsc_code       = d.get("ifsc_code")
        state.extracted.bank_account    = d.get("bank_account")

    # ── Main loop ────────────────────────────────────────────────────────
    while True:
        ok, halt_reason = state.budget.check()
        if not ok:
            logger.warning(f"\n⚠ Budget halt: {halt_reason}")
            state.phase        = AgentPhase.HALTED
            state.halt_reason  = halt_reason
            state.decision     = OnboardingDecision.INCOMPLETE
            break

        # ── PLAN ──
        state.phase     = AgentPhase.PLAN
        plan_iter       = await phase_plan(state, router)
        state.iterations.append(plan_iter)
        state.budget.steps_used += 1

        # If PLAN returns no tools → we're done gathering data, move to DECIDE
        if not plan_iter.tools_planned:
            logger.info("  No more tools planned → proceeding to final DECIDE")
            break

        # ── ACT ──
        state.phase   = AgentPhase.ACT
        tool_calls    = await phase_act(state, plan_iter)
        plan_iter.tool_calls.extend(tool_calls)

        # ── OBSERVE ──
        state.phase   = AgentPhase.OBSERVE
        phase_observe(state, tool_calls)

        # Budget recheck after tool round
        ok, halt_reason = state.budget.check()
        if not ok:
            logger.warning(f"\n⚠ Budget halt after tools: {halt_reason}")
            state.phase       = AgentPhase.HALTED
            state.halt_reason = halt_reason
            break

    # ── DECIDE (always runs unless hard error) ──
    if state.phase != AgentPhase.HALTED:
        state.phase = AgentPhase.DECIDE
        reasoning, confidence, decision, final_record = await phase_decide(state, router)

        state.decision          = decision
        state.confidence_score  = confidence
        state.final_record      = final_record
        state.phase             = AgentPhase.DONE

        # Log a final iteration for the DECIDE step
        state.iterations.append(LoopIteration(
            step=len(state.iterations) + 1,
            phase=AgentPhase.DECIDE,
            model_used="see router",
            reasoning=reasoning,
        ))

    logger.info(f"\n{'─'*60}")
    logger.info(f"Agent done: {state.decision.value} | "
                f"confidence={state.confidence_score:.2f} | "
                f"steps={state.budget.steps_used} | "
                f"tokens={state.total_tokens()} | "
                f"cost=${state.total_cost_usd():.5f}")

    return state


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def _build_context_summary(state: DocumentState) -> str:
    ext = state.extracted
    ver = state.verification
    return f"""Document (first 800 chars):
{state.raw_text[:800]}

Already extracted:
  merchant_name:  {ext.merchant_name or 'NOT FOUND'}
  gstin:          {ext.gstin or 'NOT FOUND'}
  pan_number:     {ext.pan_number or 'NOT FOUND'}
  ifsc_code:      {ext.ifsc_code or 'NOT FOUND'}
  bank_account:   {ext.bank_account or 'NOT FOUND'}
  confidence:     {ext.confidence:.2f}

Verification status:
  GST:   {ver.gst_status.value}
  PAN:   {ver.pan_status.value}
  Bank:  {ver.bank_status.value}
  CrossCheck: {'PASSED' if ver.cross_check_passed else 'NOT YET RUN'}

Previous errors: {state.error_log[-3:] if state.error_log else 'none'}
Steps used: {state.budget.steps_used}/{state.budget.max_steps}
"""


def _build_full_evidence(state: DocumentState) -> str:
    ext = state.extracted
    ver = state.verification

    # ── Extract scan_document_flags output from tool call history ─────────
    scan_result = None
    for it in state.iterations:
        for tc in it.tool_calls:
            if tc.tool_name == "scan_document_flags" and tc.success and tc.output:
                scan_result = tc.output
                break

    if scan_result:
        scan_section = f"""scan_document_flags result:
  recommendation:   {scan_result.get('recommendation', 'UNKNOWN')}
  rejection_flags:  {scan_result.get('rejection_flags', {})}
  mismatch_flags:   {scan_result.get('mismatch_flags', {})}
  escalation_flags: {scan_result.get('escalation_flags', {})}
  summary:          {scan_result.get('summary', [])}
  clean:            {scan_result.get('clean', 'unknown')}"""
    else:
        scan_section = "scan_document_flags: NOT RUN (treat as unscanned — be conservative)"

    iterations_summary = "\n".join(
        f"  Step {i.step} [{i.phase.value}]: {i.reasoning[:120]}"
        for i in state.iterations
    )

    return f"""FULL EVIDENCE FOR FINAL DECISION:

Merchant ID: {state.merchant_id}

════ DOCUMENT FLAGS (most important — check these first) ════
{scan_section}

════ EXTRACTED FIELDS ════
  merchant_name:       {ext.merchant_name}
  gstin:               {ext.gstin}
  pan_number:          {ext.pan_number}
  bank_account:        {ext.bank_account}
  ifsc_code:           {ext.ifsc_code}
  registered_address:  {ext.registered_address}
  business_category:   {ext.business_category}
  document_date:       {ext.document_date}
  ocr_confidence:      {ext.confidence:.2f}

════ VERIFICATION API RESULTS ════
  gst_status:          {ver.gst_status.value}
  pan_status:          {ver.pan_status.value}
  bank_status:         {ver.bank_status.value}
  cross_check:         {'PASSED' if ver.cross_check_passed else 'FAILED/NOT RUN'}
  verification_notes:  {ver.notes}

════ ERROR LOG ════
{state.error_log if state.error_log else 'none'}

════ STEP HISTORY ════
{iterations_summary}

════ RAW DOCUMENT (first 800 chars) ════
{state.raw_text[:800]}
"""


def _parse_json_response(text: str) -> dict:
    """Strip markdown fences and parse JSON."""
    text = re.sub(r"```(?:json)?", "", text).strip().rstrip("`").strip()
    # Find first { ... } block
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        return json.loads(match.group())
    return {}
