"""
tools/registry.py
-----------------
Runtime tool registry. Tools are registered via decorator, not hardcoded
in the agent loop. The agent discovers available tools at startup and selects
from the registry by name.

Each tool:
  - Has a typed input schema (Pydantic)
  - Returns a structured ToolResult (not a raw string)
  - Has a per-call timeout enforced
  - Annotates its approximate cost
"""

from __future__ import annotations

import asyncio
import logging
import random
import re
import time
from typing import Any, Callable

from pydantic import BaseModel

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Tool result envelope
# ──────────────────────────────────────────────

class ToolResult(BaseModel):
    tool_name:  str
    success:    bool
    data:       Any             = None
    error_code: str             = ""   # "TIMEOUT", "NOT_FOUND", "RATE_LIMIT", "INVALID", "SERVER_ERROR"
    error_msg:  str             = ""
    latency_ms: float           = 0.0


# ──────────────────────────────────────────────
# Registry
# ──────────────────────────────────────────────

_REGISTRY: dict[str, dict] = {}


def register_tool(name: str, description: str, timeout_s: float = 5.0, cost_note: str = ""):
    """Decorator to register a tool in the global registry."""
    def decorator(fn: Callable):
        _REGISTRY[name] = {
            "fn":          fn,
            "description": description,
            "timeout_s":   timeout_s,
            "cost_note":   cost_note,
        }
        return fn
    return decorator


# Arg normalizer: maps LLM-guessed param names -> actual function param names
_ARG_ALIASES: dict[str, dict[str, str]] = {
    "verify_gst":  {"gst_number": "gstin", "gst": "gstin", "gst_no": "gstin",
                    "gstNumber": "gstin", "gst_id": "gstin", "gstn": "gstin",
                    "registration_number": "gstin", "gst_registration_number": "gstin"},
    "verify_pan":  {"pan": "pan_number", "pan_no": "pan_number", "panNumber": "pan_number",
                    "pan_id": "pan_number", "permanent_account_number": "pan_number",
                    "pan_card_number": "pan_number"},
    "verify_bank": {"account": "account_number", "acc_number": "account_number",
                    "account_no": "account_number", "bank_account": "account_number",
                    "account_num": "account_number",
                    "ifsc": "ifsc_code", "ifsc_no": "ifsc_code",
                    "bank_ifsc": "ifsc_code", "ifsc_number": "ifsc_code"},
    "cross_reference": {"name": "merchant_name", "business_name": "merchant_name",
                         "company_name": "merchant_name",
                         "gst": "gstin", "gst_number": "gstin", "pan": "pan_number"},
    "scan_document_flags": {"text": "raw_text", "document": "raw_text",
                              "doc_text": "raw_text", "content": "raw_text"},
    "check_expiry": {"date_list": "dates", "date": "dates", "date_strings": "dates"},
}

def normalize_tool_args(tool_name: str, args: dict) -> dict:
    """Remap alias arg names to canonical parameter names."""
    aliases = _ARG_ALIASES.get(tool_name, {})
    if not aliases:
        return args
    normalized = {aliases.get(k, k): v for k, v in args.items()}
    if normalized != args:
        logger.debug(f"  normalize_tool_args({tool_name}): {args} -> {normalized}")
    return normalized


def list_tools() -> list[dict]:
    """
    Return tool catalogue for the agent's PLAN phase.
    Includes exact arg schemas so the LLM never guesses argument names.
    """
    # Arg schemas are defined here centrally — single source of truth
    ARG_SCHEMAS: dict[str, dict] = {
        "ocr_extract": {
            "raw_text": "string — the raw document text to clean"
        },
        "regex_field_extract": {
            "cleaned_text": "string — OCR-cleaned document text"
        },
        "verify_gst": {
            "gstin": "string — 15-character GSTIN e.g. '27AABCU9603R1ZM'"
        },
        "verify_pan": {
            "pan_number": "string — 10-character PAN e.g. 'AABCU9603R'"
        },
        "verify_bank": {
            "account_number": "string — 9-18 digit bank account number",
            "ifsc_code":      "string — 11-character IFSC e.g. 'HDFC0001234'"
        },
        "cross_reference": {
            "merchant_name": "string — business name from document",
            "gstin":         "string — GSTIN (optional, pass empty string if unknown)",
            "pan_number":    "string — PAN (optional, pass empty string if unknown)",
            "gst_data":      "object — output from verify_gst, or {} if not run",
            "pan_data":      "object — output from verify_pan, or {} if not run",
        },
        "check_expiry": {
            "dates":    "array of strings — date strings found in document e.g. ['15/03/2022']",
            "doc_type": "string — document type hint e.g. 'GST_CERTIFICATE'"
        },
        "scan_document_flags": {
            "raw_text": "string — full document text to scan for status flags"
        },
    }

    return [
        {
            "name":        k,
            "description": v["description"],
            "args":        ARG_SCHEMAS.get(k, {}),
            "timeout_s":   v["timeout_s"],
        }
        for k, v in _REGISTRY.items()
    ]


async def call_tool(name: str, **kwargs) -> ToolResult:
    """Dispatch a tool call with timeout enforcement."""
    if name not in _REGISTRY:
        return ToolResult(tool_name=name, success=False,
                          error_code="NOT_FOUND", error_msg=f"Tool '{name}' not in registry")

    entry = _REGISTRY[name]
    t0    = time.time()
    try:
        fn = entry["fn"]
        if asyncio.iscoroutinefunction(fn):
            result = await asyncio.wait_for(fn(**kwargs), timeout=entry["timeout_s"])
        else:
            result = await asyncio.wait_for(
                asyncio.get_event_loop().run_in_executor(None, lambda: fn(**kwargs)),
                timeout=entry["timeout_s"],
            )
        result.latency_ms = (time.time() - t0) * 1000
        return result
    except asyncio.TimeoutError:
        return ToolResult(tool_name=name, success=False,
                          error_code="TIMEOUT",
                          error_msg=f"Tool '{name}' timed out after {entry['timeout_s']}s",
                          latency_ms=(time.time() - t0) * 1000)
    except Exception as exc:
        return ToolResult(tool_name=name, success=False,
                          error_code="SERVER_ERROR",
                          error_msg=str(exc),
                          latency_ms=(time.time() - t0) * 1000)


# ══════════════════════════════════════════════
# Tool implementations
# ══════════════════════════════════════════════

# ── 1. OCR / Text Extractor ──────────────────

@register_tool(
    name="ocr_extract",
    description="Run OCR on a raw document string. Returns cleaned text, language detected, and quality score. Works on Hindi/Telugu mixed content.",
    timeout_s=4.0,
    cost_note="deterministic — no LLM",
)
def ocr_extract(raw_text: str) -> ToolResult:
    """
    Simulates OCR cleaning: strips noise chars, detects script, scores quality.
    In production this would call Tesseract or AWS Textract.
    """
    cleaned = re.sub(r"[^\w\s\.\,\-\/\(\)\:\@]", " ", raw_text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    # Detect dominant script (crude heuristic)
    devanagari = len(re.findall(r"[\u0900-\u097F]", raw_text))
    telugu     = len(re.findall(r"[\u0C00-\u0C7F]", raw_text))
    total      = max(len(raw_text), 1)

    if devanagari / total > 0.15:
        language = "hi"
    elif telugu / total > 0.15:
        language = "te"
    else:
        language = "en"

    # Quality: penalise high noise ratio
    noise_ratio = len(re.findall(r"[^\w\s]", raw_text)) / total
    quality     = round(max(0.0, 1.0 - noise_ratio * 3), 2)

    return ToolResult(
        tool_name="ocr_extract",
        success=True,
        data={"cleaned_text": cleaned, "language": language, "quality_score": quality},
    )


# ── 2. Field Extractor (regex-based, no LLM) ─

@register_tool(
    name="regex_field_extract",
    description="Extract structured fields (GSTIN, PAN, IFSC, dates, account numbers) from cleaned text using regex patterns. Deterministic.",
    timeout_s=2.0,
    cost_note="deterministic — no LLM",
)
def regex_field_extract(cleaned_text: str) -> ToolResult:
    """Extract known-format fields deterministically before sending to LLM."""
    patterns = {
        "gstin":        r"\b(\d{2}[A-Z]{5}\d{4}[A-Z]{1}[A-Z\d]{1}[Z]{1}[A-Z\d]{1})\b",
        "pan_number":   r"\b([A-Z]{5}[0-9]{4}[A-Z]{1})\b",
        "ifsc_code":    r"\b([A-Z]{4}0[A-Z0-9]{6})\b",
        "bank_account": r"\b(\d{9,18})\b",
        "date":         r"\b(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4})\b",
        "phone":        r"\b([6-9]\d{9})\b",
        "email":        r"\b([\w\.\-]+@[\w\-]+\.[a-z]{2,})\b",
        "pincode":      r"\b([1-9]\d{5})\b",
    }
    found = {}
    for field, pattern in patterns.items():
        matches = re.findall(pattern, cleaned_text, re.IGNORECASE)
        if matches:
            found[field] = matches[0] if len(matches) == 1 else matches

    return ToolResult(
        tool_name="regex_field_extract",
        success=True,
        data=found,
    )


# ── 3. GST Portal Verifier (30% failure) ──────

@register_tool(
    name="verify_gst",
    description="Verify a GSTIN against the mock GST portal API. Returns business name, registration status, state code, and filing status.",
    timeout_s=5.0,
    cost_note="mock external API",
)
def verify_gst(gstin: str) -> ToolResult:
    """
    Mock GST portal. Intentionally fails 30% of the time to test recovery.
    This mirrors real-world GST API instability.
    """
    # Simulate transient failure
    if random.random() < 0.30:
        # randomly pick a failure mode
        mode = random.choice(["RATE_LIMIT", "TIMEOUT", "SERVER_ERROR"])
        return ToolResult(
            tool_name="verify_gst",
            success=False,
            error_code=mode,
            error_msg=f"GST portal returned {mode} for {gstin}",
        )

    # Validate format
    pattern = r"^\d{2}[A-Z]{5}\d{4}[A-Z]{1}[A-Z\d]{1}Z[A-Z\d]{1}$"
    if not re.match(pattern, gstin.upper()):
        return ToolResult(
            tool_name="verify_gst",
            success=False,
            error_code="INVALID",
            error_msg=f"GSTIN format invalid: {gstin}",
        )

    state_codes = {
        "07": "Delhi", "09": "Uttar Pradesh", "27": "Maharashtra",
        "29": "Karnataka", "33": "Tamil Nadu", "36": "Telangana",
    }
    state = state_codes.get(gstin[:2], "Unknown State")

    return ToolResult(
        tool_name="verify_gst",
        success=True,
        data={
            "gstin":             gstin.upper(),
            "business_name":     f"Mock Business {gstin[2:7]}",
            "status":            "ACTIVE",
            "state":             state,
            "registration_date": "01/04/2022",
            "filing_status":     "REGULAR",
            "last_filed":        "Mar 2025",
        },
    )


# ── 4. PAN Validator (30% failure) ───────────

@register_tool(
    name="verify_pan",
    description="Verify PAN number with the mock Income Tax API. Returns name, status, and type (Individual/Company).",
    timeout_s=5.0,
    cost_note="mock external API",
)
def verify_pan(pan_number: str) -> ToolResult:
    """Mock PAN validation. 30% transient failure rate."""
    if random.random() < 0.30:
        return ToolResult(
            tool_name="verify_pan",
            success=False,
            error_code="RATE_LIMIT",
            error_msg="PAN API rate limit exceeded. Retry after 2s.",
        )

    pattern = r"^[A-Z]{5}[0-9]{4}[A-Z]{1}$"
    if not re.match(pattern, pan_number.upper()):
        return ToolResult(
            tool_name="verify_pan",
            success=False,
            error_code="INVALID",
            error_msg=f"PAN format invalid: {pan_number}",
        )

    pan_types = {"P": "Individual", "C": "Company", "F": "Firm", "H": "HUF"}
    pan_type  = pan_types.get(pan_number[3].upper(), "Entity")

    return ToolResult(
        tool_name="verify_pan",
        success=True,
        data={
            "pan_number": pan_number.upper(),
            "name":       f"Mock {pan_type} {pan_number[:5]}",
            "type":       pan_type,
            "status":     "VALID",
            "aadhaar_linked": True,
        },
    )


# ── 5. Bank Proof Verifier ───────────────────

@register_tool(
    name="verify_bank",
    description="Validate bank account number and IFSC code. Returns bank name, branch, and MICR code.",
    timeout_s=4.0,
    cost_note="mock external API",
)
def verify_bank(account_number: str, ifsc_code: str) -> ToolResult:
    """Mock bank verification. 15% failure rate (more stable than GST/PAN)."""
    if random.random() < 0.30:
        raise Exception("504 Gateway Timeout: Bank Verification API is currently unreachable.")
    # ----------------------------------

    ifsc_pattern = r"^[A-Z]{4}0[A-Z0-9]{6}$"
    if not re.match(ifsc_pattern, ifsc_code.upper()):
        return ToolResult(
            tool_name="verify_bank",
            success=False,
            error_code="INVALID",
            error_msg=f"IFSC format invalid: {ifsc_code}",
        )

    banks = {
        "HDFC": "HDFC Bank", "ICIC": "ICICI Bank", "SBIN": "State Bank of India",
        "AXIS": "Axis Bank", "KOTAK": "Kotak Mahindra", "YESB": "Yes Bank",
    }
    bank_prefix = ifsc_code[:4].upper()
    bank_name   = banks.get(bank_prefix, "Unknown Bank")

    return ToolResult(
        tool_name="verify_bank",
        success=True,
        data={
            "account_number": account_number,
            "ifsc_code":      ifsc_code.upper(),
            "bank_name":      bank_name,
            "branch":         "Main Branch",
            "micr_code":      "400002001",
            "account_type":   "Current",
        },
    )


# ── 6. Cross-Reference Checker ───────────────

@register_tool(
    name="cross_reference",
    description="Cross-check that merchant name, PAN, and GSTIN belong to the same entity. Flags discrepancies.",
    timeout_s=3.0,
    cost_note="deterministic — no LLM",
)
def cross_reference(
    merchant_name: str,
    gstin: str         = "",
    pan_number: str    = "",
    gst_data:   dict   = None,
    pan_data:   dict   = None,
) -> ToolResult:
    """Deterministic cross-check. No LLM needed for this logic."""
    issues  = []
    passed  = True
    gst_data  = gst_data  or {}
    pan_data  = pan_data  or {}

    # Check PAN embedded in GSTIN (chars 3-12 of GSTIN = PAN)
    if gstin and pan_number and len(gstin) >= 12:
        gstin_pan = gstin[2:12].upper()
        if gstin_pan != pan_number.upper():
            issues.append(f"PAN in GSTIN ({gstin_pan}) ≠ submitted PAN ({pan_number.upper()})")
            passed = False

    # Check name consistency (fuzzy: both must share ≥1 word)
    if gst_data.get("business_name") and pan_data.get("name"):
        gst_words = set(gst_data["business_name"].lower().split())
        pan_words = set(pan_data["name"].lower().split())
        common    = gst_words & pan_words - {"pvt", "ltd", "private", "limited", "mock"}
        if not common:
            issues.append(
                f"Name mismatch: GST says '{gst_data['business_name']}', PAN says '{pan_data['name']}'"
            )
            passed = False

    return ToolResult(
        tool_name="cross_reference",
        success=True,
        data={"consistent": passed, "issues": issues},
    )


# ── 7. Document Expiry Checker ────────────────

@register_tool(
    name="check_expiry",
    description="Check if any dates found in the document suggest expired documents. Returns expiry flags.",
    timeout_s=1.0,
    cost_note="deterministic — no LLM",
)
def check_expiry(dates: list[str], doc_type: str = "") -> ToolResult:
    """
    Parses date strings and checks for expiry.
    In production would compare against today's date.
    """
    import datetime

    today    = datetime.date.today()
    expired  = []
    warnings = []

    for date_str in dates:
        # Try common Indian date formats
        for fmt in ["%d/%m/%Y", "%d-%m-%Y", "%d/%m/%y", "%d-%m-%y"]:
            try:
                parsed = datetime.datetime.strptime(date_str, fmt).date()
                if parsed < today:
                    age_days = (today - parsed).days
                    if age_days > 365 * 3:
                        expired.append(f"{date_str} ({age_days} days old)")
                    elif age_days > 180:
                        warnings.append(f"{date_str} is {age_days} days old — review recommended")
                break
            except ValueError:
                continue

    return ToolResult(
        tool_name="check_expiry",
        success=True,
        data={"expired_dates": expired, "warnings": warnings, "total_dates_checked": len(dates)},
    )


# ── 8. Document Status Flag Scanner ──────────

@register_tool(
    name="scan_document_flags",
    description=(
        "Scan raw document text for explicit status keywords that indicate "
        "the document or registration is invalid: CANCELLED, SUSPENDED, "
        "INACTIVE, REVOKED, BLACKLISTED, DEFUNCT, STRUCK OFF, NON-FILING. "
        "Also detects identity mismatch hints in the text itself. "
        "Run this FIRST before any verification tool — it catches hard-rejection "
        "signals without any API call."
    ),
    timeout_s=1.0,
    cost_note="deterministic — no LLM",
)
def scan_document_flags(raw_text: str) -> ToolResult:
    """
    Deterministic keyword scan. No LLM. No API.
    Surfaces structured flags so DECIDE never has to re-read raw text.
    """
    text_upper = raw_text.upper()

    # ── Hard rejection signals ────────────────────────────────────────────
    REJECTION_KEYWORDS = {
        "CANCELLED":          "GST/PAN registration has been cancelled",
        "CANCELLATION DATE":  "Document shows a cancellation date — registration ended",
        "SUSPENDED":          "Registration suspended by authorities",
        "INACTIVE":           "Entity marked as inactive",
        "REVOKED":            "Certificate revoked",
        "BLACKLISTED":        "Entity blacklisted",
        "STRUCK OFF":         "Company struck off register",
        "NON-FILING":         "GST non-filer — returns not submitted",
        "DISSOLVED":          "Company dissolved",
        "WOUND UP":           "Company wound up",
    }

    # ── Identity mismatch signals (in the document itself) ────────────────
    MISMATCH_KEYWORDS = {
        "PAN MISMATCH":        "PAN mismatch noted in document",
        "DOES NOT MATCH":      "Identity fields don't match",
        "MISMATCH":            "Mismatch flag in document",
        "DISCREPANCY":         "Discrepancy noted",
        "INCORRECT PAN":       "PAN marked incorrect",
    }

    # ── Suspicious signals (escalate, not reject) ─────────────────────────
    ESCALATION_KEYWORDS = {
        "PROVISIONAL":         "Provisional registration — may not be final",
        "UNDER INVESTIGATION": "Entity under investigation",
        "NOTICE ISSUED":       "Compliance notice issued",
        "SHOW CAUSE":          "Show cause notice present",
    }

    # ── Document quality signals ──────────────────────────────────────────
    QUALITY_KEYWORDS = {
        "PHOTOCOPY":      "Document is a photocopy — original not confirmed",
        "UNREADABLE":     "Fields explicitly noted as unreadable",
        "ILLEGIBLE":      "Illegible content noted",
        "PARTIALLY":      "Partial/incomplete document noted",
    }

    found_rejections  = {}
    found_mismatches  = {}
    found_escalations = {}
    found_quality     = {}

    for kw, reason in REJECTION_KEYWORDS.items():
        if kw in text_upper:
            found_rejections[kw] = reason

    for kw, reason in MISMATCH_KEYWORDS.items():
        if kw in text_upper:
            found_mismatches[kw] = reason

    for kw, reason in ESCALATION_KEYWORDS.items():
        if kw in text_upper:
            found_escalations[kw] = reason

    for kw, reason in QUALITY_KEYWORDS.items():
        if kw in text_upper:
            found_quality[kw] = reason

    # ── Determine recommended pre-decision ────────────────────────────────
    if found_rejections or found_mismatches:
        recommendation = "REJECT"
    elif found_escalations or found_quality:
        recommendation = "ESCALATE"
    else:
        recommendation = "PROCEED"

    summary = []
    for kw, reason in {**found_rejections, **found_mismatches}.items():
        summary.append(f"[HARD-REJECT] {reason}")
    for kw, reason in found_escalations.items():
        summary.append(f"[ESCALATE] {reason}")
    for kw, reason in found_quality.items():
        summary.append(f"[QUALITY] {reason}")

    return ToolResult(
        tool_name="scan_document_flags",
        success=True,
        data={
            "recommendation":  recommendation,
            "rejection_flags": found_rejections,
            "mismatch_flags":  found_mismatches,
            "escalation_flags": found_escalations,
            "quality_flags":   found_quality,
            "summary":         summary,
            "clean":           recommendation == "PROCEED",
        },
    )
