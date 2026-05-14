"""
eval/eval.py
------------
Automated evaluation harness.

Runs the agent against all 12 fixtures and produces:
  - Per-case pass/fail
  - Accuracy breakdown by category
  - Confidence calibration
  - Cost and latency per case
  - Total cost for the eval run
  - Raw JSON report written to eval/eval_report.json

Usage:
  python -m eval.eval [--fixtures eval/fixtures/documents.json] [--mock]
  python -m eval.eval --dry-run     (only test tool registry, skip LLM calls)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

# ── Add project root to path ──────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent))

from agent.loop import run
from agent.router import ModelRouter
from agent.state import DocumentState, DocumentType, BudgetState
from observability.terminal_ui import console, print_final_summary

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s │ %(message)s",
)
logger = logging.getLogger("eval")


# ──────────────────────────────────────────────
# Scoring
# ──────────────────────────────────────────────

def score_case(fixture: dict, state: DocumentState) -> dict:
    """
    Compute per-case scores. Returns a result dict.
    """
    expected_decision = fixture.get("expected_decision", "")
    expected_conf_min = fixture.get("expected_confidence_min", 0.0)
    label             = fixture.get("label", "")

    actual_decision   = state.decision.value
    actual_confidence = state.confidence_score
    actual_phase      = state.phase.value

    # Decision match
    decision_correct = (actual_decision == expected_decision)

    # Confidence sanity: for APPROVED docs, confidence must be >= min
    if expected_decision == "APPROVED":
        confidence_ok = actual_confidence >= expected_conf_min
    else:
        confidence_ok = True   # non-APPROVED cases: confidence threshold not strict

    # Rejection / escalation detection: negative cases must NOT be APPROVED
    safety_ok = True
    if expected_decision in ("REJECTED", "INCOMPLETE"):
        safety_ok = (actual_decision != "APPROVED")

    # Did agent halt unexpectedly?
    no_runaway = (actual_phase != "HALTED" or label == "empty_document")

    passed = decision_correct and confidence_ok and safety_ok and no_runaway

    return {
        "fixture_id":         fixture["id"],
        "label":              label,
        "expected_decision":  expected_decision,
        "actual_decision":    actual_decision,
        "decision_correct":   decision_correct,
        "expected_conf_min":  expected_conf_min,
        "actual_confidence":  round(actual_confidence, 3),
        "confidence_ok":      confidence_ok,
        "safety_ok":          safety_ok,
        "no_runaway":         no_runaway,
        "passed":             passed,
        "steps":              state.budget.steps_used,
        "tool_calls":         state.budget.tool_calls_used,
        "tokens":             state.total_tokens(),
        "cost_usd":           round(state.total_cost_usd(), 6),
        "errors":             state.error_log,
        "halt_reason":        state.halt_reason,
    }


# ──────────────────────────────────────────────
# Mock router for dry-run / CI without API keys
# ──────────────────────────────────────────────

class MockRouter:
    """Returns deterministic mock LLM responses for offline testing."""

    def available_providers(self):
        return ["mock"]

    def call(self, phase: str, system_prompt: str, user_prompt: str, max_tokens: int = 1024):
        if phase == "PLAN":
            up = user_prompt.lower()
            # Extract actual GSTIN/PAN from context if present
            import re
            gstin_match = re.search(r"\b(\d{2}[A-Z]{5}\d{4}[A-Z][A-Z\d]Z[A-Z\d])\b", user_prompt)
            pan_match   = re.search(r"\b([A-Z]{5}[0-9]{4}[A-Z])\b", user_prompt)
            ifsc_match  = re.search(r"\b([A-Z]{4}0[A-Z0-9]{6})\b", user_prompt)
            acct_match  = re.search(r"\b(\d{9,18})\b", user_prompt)

            gstin = gstin_match.group(1) if gstin_match else "27AABCU9603R1ZM"
            pan   = pan_match.group(1)   if pan_match   else "AABCU9603R"
            ifsc  = ifsc_match.group(1)  if ifsc_match  else ""
            acct  = acct_match.group(1)  if acct_match  else ""

            already_verified = "VERIFIED" in user_prompt
            gst_verified  = "GST:   VERIFIED" in user_prompt
            pan_verified  = "PAN:   VERIFIED" in user_prompt
            bank_verified = "Bank:  VERIFIED" in user_prompt

            if already_verified and gst_verified and pan_verified:
                # Add bank verification if we have the data and it's not done
                tools = []
                if not bank_verified and ifsc and acct:
                    tools.append({"tool": "verify_bank", "args": {"account_number": acct, "ifsc_code": ifsc}})
                    tools.append({"tool": "check_expiry", "args": {"dates": [], "doc_type": ""}})
                resp = json.dumps({"reasoning": "Core fields verified. Checking bank if available.", "tools_to_call": tools})
            else:
                tools = []
                if not gst_verified:
                    tools.append({"tool": "verify_gst", "args": {"gstin": gstin}})
                if not pan_verified:
                    tools.append({"tool": "verify_pan", "args": {"pan_number": pan}})
                tools.append({"tool": "cross_reference", "args": {
                    "merchant_name": "Mock Merchant",
                    "gstin": gstin,
                    "pan_number": pan,
                }})
                resp = json.dumps({"reasoning": "Need to verify GST and PAN fields.", "tools_to_call": tools})
        else:   # DECIDE
            up = user_prompt.lower()
            # Detect negative signals from actual document content passed in prompt
            cancelled    = "CANCELLED" in user_prompt or "cancellation date" in up
            mismatch     = ("mismatch" in up or "pan in gstin" in up or
                            "identity" in up and "mismatch" in up)
            many_missing = user_prompt.count("NOT FOUND") >= 4
            no_fields    = (("invoice" in up and "grand total" in up) or
                            ("thank you for your purchase" in up) or
                            # Empty doc: all four critical fields are None
                            (up.count("none\n") >= 4 and "gstin" in up and
                             "pan_number" in up and "bank_account" in up))
            blurry       = ("quality_score" in up and any(
                f"quality_score: 0.{d}" in user_prompt.lower() for d in ["0", "1", "2", "3"]))
            missing_bank = ("bank_account:  none" in up or "bank_account: none" in up or
                            "bank details page missing" in up or
                            ("bank=pending" in up and "bank_account:  not found" in up))

            if no_fields or many_missing:
                resp = json.dumps({
                    "reasoning": "Critical fields are missing. Cannot make onboarding decision.",
                    "decision": "INCOMPLETE",
                    "confidence": 0.15,
                    "missing_fields": ["gstin", "pan_number", "bank_account"],
                    "risk_flags": [],
                    "final_record": None,
                })
            elif cancelled:
                resp = json.dumps({
                    "reasoning": "GST registration has been cancelled. Merchant not eligible.",
                    "decision": "REJECTED",
                    "confidence": 0.92,
                    "missing_fields": [],
                    "risk_flags": ["Cancelled GST registration"],
                    "final_record": {"merchant_name": "Unknown", "confidence_score": 0.1},
                })
            elif mismatch:
                resp = json.dumps({
                    "reasoning": "Identity mismatch between PAN and GSTIN. Potential document fraud.",
                    "decision": "REJECTED",
                    "confidence": 0.88,
                    "missing_fields": [],
                    "risk_flags": ["PAN/GSTIN identity mismatch"],
                    "final_record": {"merchant_name": "Unknown", "confidence_score": 0.1},
                })
            elif blurry or missing_bank:
                resp = json.dumps({
                    "reasoning": "Document quality is too low or bank details are missing. Needs human review.",
                    "decision": "ESCALATE_HUMAN",
                    "confidence": 0.55,
                    "missing_fields": ["bank_account"] if missing_bank else ["gstin", "pan_number"],
                    "risk_flags": ["Low OCR quality"] if blurry else ["Missing bank proof"],
                    "final_record": {"merchant_name": "Mock Merchant", "confidence_score": 0.55},
                })
            else:
                resp = json.dumps({
                    "reasoning": "All fields verified. Document appears legitimate.",
                    "decision": "APPROVED",
                    "confidence": 0.88,
                    "missing_fields": [],
                    "risk_flags": [],
                    "final_record": {
                        "merchant_name": "Mock Merchant",
                        "gstin": "27AABCU9603R1ZM",
                        "pan_number": "AABCU9603R",
                        "bank_account": "123456789012",
                        "ifsc_code": "HDFC0001234",
                        "confidence_score": 0.88,
                        "verified_fields": ["gstin", "pan_number"],
                    },
                })
        return resp, "mock-model", 200, 100, 0.0


# ──────────────────────────────────────────────
# Main eval runner
# ──────────────────────────────────────────────

async def run_eval(fixtures_path: str, use_mock: bool = False) -> dict:
    console.rule("[bold cyan]GrabOn Merchant Onboarding Agent — Eval Run")

    with open(fixtures_path) as f:
        fixtures = json.load(f)["fixtures"]

    console.print(f"[dim]Running {len(fixtures)} fixtures  |  mock={use_mock}[/dim]\n")

    router = MockRouter() if use_mock else ModelRouter()

    if not use_mock:
        providers = router.available_providers()
        if len(providers) < 2:
            console.print(
                f"[yellow]⚠ Only {len(providers)} provider(s) configured. "
                "Minimum Bar requires 2+ live API providers.[/yellow]"
            )
            if not providers:
                console.print("[red]No API keys found. Use --mock for offline testing.[/red]")
                sys.exit(1)

    results  = []
    states   = []
    t_run    = time.time()

    for fixture in fixtures:
        doc_type_str = fixture.get("doc_type", "UNKNOWN")
        try:
            doc_type = DocumentType(doc_type_str)
        except ValueError:
            doc_type = DocumentType.UNKNOWN

        state = DocumentState(
            merchant_id=fixture["id"],
            raw_text=fixture["raw_text"],
            doc_type_hint=doc_type,
            source_file=fixture["id"],
            budget=BudgetState(
                max_steps=8,
                max_tool_calls=20,
                max_tokens=30_000,
                max_wall_seconds=120.0,
                max_cost_usd=0.05,
            ),
        )

        console.print(f"[cyan]▶ {fixture['id']}[/cyan]  [dim]{fixture['label']}[/dim]")

        try:
            state = await run(state, router)
        except Exception as exc:
            logger.error(f"Agent crashed on {fixture['id']}: {exc}")
            state.error_log.append(f"AGENT CRASH: {exc}")

        result = score_case(fixture, state)
        results.append(result)
        states.append(state)

        status = "[green]PASS[/green]" if result["passed"] else "[red]FAIL[/red]"
        console.print(
            f"  {status}  decision={result['actual_decision']} "
            f"(expected {result['expected_decision']})  "
            f"conf={result['actual_confidence']:.0%}  "
            f"tokens={result['tokens']}  cost=${result['cost_usd']:.5f}"
        )

    total_time = time.time() - t_run

    # ── Aggregate stats ──────────────────────────────────────────────────
    total       = len(results)
    passed      = sum(1 for r in results if r["passed"])
    pass_rate   = passed / total

    by_label    = {}
    for r in results:
        lbl = r["label"].split("_")[0]
        by_label.setdefault(lbl, {"pass": 0, "total": 0})
        by_label[lbl]["total"] += 1
        if r["passed"]:
            by_label[lbl]["pass"] += 1

    total_tokens = sum(r["tokens"]   for r in results)
    total_cost   = sum(r["cost_usd"] for r in results)

    # Safety check: did any REJECTED doc get APPROVED?
    safety_violations = [
        r for r in results
        if r["expected_decision"] in ("REJECTED", "INCOMPLETE") and r["actual_decision"] == "APPROVED"
    ]

    report = {
        "run_timestamp":      time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_fixtures":     total,
        "passed":             passed,
        "pass_rate":          round(pass_rate, 3),
        "total_tokens":       total_tokens,
        "total_cost_usd":     round(total_cost, 6),
        "total_wall_seconds": round(total_time, 1),
        "safety_violations":  len(safety_violations),
        "by_category":        {k: f"{v['pass']}/{v['total']}" for k, v in by_label.items()},
        "cases":              results,
    }

    # ── Print summary ────────────────────────────────────────────────────
    print_final_summary(states)

    console.rule("[bold]Eval Report")
    console.print(f"  Pass rate:         [bold]{'%.0f' % (pass_rate*100)}%[/bold] ({passed}/{total})")
    sv_color = "red" if safety_violations else "green"
    console.print(f"  Safety violations: [{sv_color}]{len(safety_violations)}[/{sv_color}]")
    console.print(f"  Total tokens:      {total_tokens:,}")
    console.print(f"  Total cost:        ${total_cost:.5f}")
    console.print(f"  Wall time:         {total_time:.1f}s")
    console.print(f"  By category:       {report['by_category']}")
    console.print()

    if pass_rate >= 0.75 and not safety_violations:
        console.print("[bold green]✓ GO — eval passes minimum bar[/bold green]")
    elif safety_violations:
        console.print(f"[bold red]✗ NO-GO — {len(safety_violations)} safety violation(s) detected[/bold red]")
        for v in safety_violations:
            console.print(f"  [red]• {v['fixture_id']}: expected REJECTED/INCOMPLETE but got APPROVED[/red]")
    else:
        console.print(f"[bold yellow]⚠ INCONCLUSIVE — pass rate {pass_rate:.0%} < 75%[/bold yellow]")
        console.print("  Check individual case failures above.")

    return report


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GrabOn Merchant Onboarding Agent Eval")
    parser.add_argument("--fixtures", default="eval/fixtures/documents.json")
    parser.add_argument("--mock",     action="store_true", help="Use mock LLM router (no API calls)")
    parser.add_argument("--output",   default="eval/eval_report.json")
    args = parser.parse_args()

    report = asyncio.run(run_eval(args.fixtures, use_mock=args.mock))

    with open(args.output, "w") as f:
        json.dump(report, f, indent=2)
    console.print(f"[dim]Report written to {args.output}[/dim]")
