"""
agent/state.py
--------------
All Pydantic models for agent state. Nothing in the system passes raw dicts
between components — everything is typed here.
"""

from __future__ import annotations

import time
from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field


# ──────────────────────────────────────────────
# Enums
# ──────────────────────────────────────────────

class AgentPhase(str, Enum):
    PLAN    = "PLAN"
    ACT     = "ACT"
    OBSERVE = "OBSERVE"
    DECIDE  = "DECIDE"
    DONE    = "DONE"
    HALTED  = "HALTED"   # budget / safety breach


class DocumentType(str, Enum):
    GST_CERTIFICATE   = "GST_CERTIFICATE"
    PAN_CARD          = "PAN_CARD"
    BANK_PROOF        = "BANK_PROOF"
    SIGNED_AGREEMENT  = "SIGNED_AGREEMENT"
    UNKNOWN           = "UNKNOWN"


class VerificationStatus(str, Enum):
    VERIFIED   = "VERIFIED"
    FAILED     = "FAILED"
    PENDING    = "PENDING"
    SKIPPED    = "SKIPPED"


class OnboardingDecision(str, Enum):
    APPROVED          = "APPROVED"
    REJECTED          = "REJECTED"
    ESCALATE_HUMAN    = "ESCALATE_HUMAN"
    INCOMPLETE        = "INCOMPLETE"


# ──────────────────────────────────────────────
# Tool call tracking
# ──────────────────────────────────────────────

class ToolCall(BaseModel):
    tool_name:    str
    input_args:   dict[str, Any]
    output:       Optional[Any]   = None
    error:        Optional[str]   = None
    success:      bool            = False
    latency_ms:   float           = 0.0
    timestamp:    float           = Field(default_factory=time.time)
    retry_count:  int             = 0


# ──────────────────────────────────────────────
# Per-document extraction result
# ──────────────────────────────────────────────

class ExtractedFields(BaseModel):
    merchant_name:      Optional[str]  = None
    gstin:              Optional[str]  = None   # 15-char GST number
    pan_number:         Optional[str]  = None   # 10-char PAN
    bank_account:       Optional[str]  = None
    ifsc_code:          Optional[str]  = None
    registered_address: Optional[str]  = None
    business_category:  Optional[str]  = None
    document_date:      Optional[str]  = None
    expiry_date:        Optional[str]  = None
    signatory_name:     Optional[str]  = None
    confidence:         float          = 0.0    # 0–1


class VerificationResult(BaseModel):
    gst_status:   VerificationStatus = VerificationStatus.PENDING
    pan_status:   VerificationStatus = VerificationStatus.PENDING
    bank_status:  VerificationStatus = VerificationStatus.PENDING
    cross_check_passed: bool         = False    # name/PAN/GST consistency
    notes:        list[str]          = Field(default_factory=list)


# ──────────────────────────────────────────────
# Loop iteration snapshot (full audit trail)
# ──────────────────────────────────────────────

class LoopIteration(BaseModel):
    step:           int
    phase:          AgentPhase
    model_used:     str
    reasoning:      str             # LLM's stated reasoning at Decide
    tools_planned:  list[str]       = Field(default_factory=list)
    tool_calls:     list[ToolCall]  = Field(default_factory=list)
    tokens_in:      int             = 0
    tokens_out:     int             = 0
    cost_usd:       float           = 0.0
    wall_ms:        float           = 0.0
    timestamp:      float           = Field(default_factory=time.time)


# ──────────────────────────────────────────────
# Budget tracker
# ──────────────────────────────────────────────

class BudgetState(BaseModel):
    max_steps:         int   = 10
    max_tool_calls:    int   = 30
    max_tokens:        int   = 40_000
    max_wall_seconds:  float = 180.0   # 3 minutes per doc
    max_cost_usd:      float = 0.10    # ~Rs 8.5 per doc

    steps_used:        int   = 0
    tool_calls_used:   int   = 0
    tokens_used:       int   = 0
    wall_seconds_used: float = 0.0
    cost_usd_used:     float = 0.0

    start_time:        float = Field(default_factory=time.time)

    def check(self) -> tuple[bool, str]:
        """Returns (ok, reason). ok=False means halt immediately."""
        elapsed = time.time() - self.start_time
        self.wall_seconds_used = elapsed

        if self.steps_used >= self.max_steps:
            return False, f"Max steps reached ({self.max_steps})"
        if self.tool_calls_used >= self.max_tool_calls:
            return False, f"Max tool calls reached ({self.max_tool_calls})"
        if self.tokens_used >= self.max_tokens:
            return False, f"Max tokens reached ({self.max_tokens})"
        if elapsed >= self.max_wall_seconds:
            return False, f"Wall-clock limit reached ({self.max_wall_seconds}s)"
        if self.cost_usd_used >= self.max_cost_usd:
            return False, f"Cost ceiling reached (${self.max_cost_usd:.4f})"
        return True, "ok"


# ──────────────────────────────────────────────
# Master document state (passed through every loop iteration)
# ──────────────────────────────────────────────

class DocumentState(BaseModel):
    # input
    merchant_id:      str
    raw_text:         str
    doc_type_hint:    DocumentType = DocumentType.UNKNOWN
    source_file:      str = ""

    # processing state
    phase:            AgentPhase       = AgentPhase.PLAN
    iterations:       list[LoopIteration] = Field(default_factory=list)
    extracted:        ExtractedFields  = Field(default_factory=ExtractedFields)
    verification:     VerificationResult = Field(default_factory=VerificationResult)
    budget:           BudgetState      = Field(default_factory=BudgetState)

    # output
    decision:         OnboardingDecision = OnboardingDecision.INCOMPLETE
    confidence_score: float              = 0.0
    final_record:     Optional[dict]     = None
    halt_reason:      Optional[str]      = None
    error_log:        list[str]          = Field(default_factory=list)

    def total_cost_usd(self) -> float:
        return sum(i.cost_usd for i in self.iterations)

    def total_tokens(self) -> int:
        return sum(i.tokens_in + i.tokens_out for i in self.iterations)

    def last_reasoning(self) -> str:
        if self.iterations:
            return self.iterations[-1].reasoning
        return ""
