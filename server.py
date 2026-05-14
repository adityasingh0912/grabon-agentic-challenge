"""
server.py
---------
FastAPI backend for the Merchant Onboarding Agent UI.

Endpoints:
  GET  /                    → serves index.html
  GET  /api/fixtures        → list all fixtures
  POST /api/run             → run agent on a fixture or custom text, streams SSE updates
  GET  /api/history         → last N completed runs (in-memory)

SSE event types emitted during a run:
  state_update  → full DocumentState snapshot after each phase
  tool_call     → individual tool result as it completes
  done          → final state + decision
  error         → agent crashed
"""

from __future__ import annotations

import asyncio
import json
from dotenv import load_dotenv
load_dotenv()
import os
import sys
import time
from pathlib import Path
from typing import AsyncGenerator

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from sse_starlette.sse import EventSourceResponse

sys.path.insert(0, str(Path(__file__).parent))

from agent.loop import run
from agent.state import BudgetState, DocumentState, DocumentType
from eval.eval import MockRouter

try:
    from agent.router import ModelRouter
    _has_real_router = True
except Exception:
    _has_real_router = False

app = FastAPI(title="Merchant Onboarding Agent")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ── In-memory history ──────────────────────────────────────────────────────
_run_history: list[dict] = []
_MAX_HISTORY = 50

# ── Load fixtures ──────────────────────────────────────────────────────────
_fixtures_path = Path(__file__).parent / "eval" / "fixtures" / "documents.json"
with open(_fixtures_path, encoding="utf-8") as f:
    _fixtures = json.load(f)["fixtures"]


def _get_router():
    """Use real router if keys available, else mock."""
    keys = [os.getenv(k) for k in ["ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY", "GOOGLE_API_KEY"]]
    if _has_real_router and any(keys):
        r = ModelRouter()
        if r.available_providers():
            return r, False
    return MockRouter(), True


# ── SSE stream generator ──────────────────────────────────────────────────

async def _stream_agent(merchant_id: str, raw_text: str, doc_type: str) -> AsyncGenerator[dict, None]:
    """Run the agent and yield SSE events at each phase transition."""

    router, is_mock = _get_router()

    try:
        doc_type_enum = DocumentType(doc_type)
    except ValueError:
        doc_type_enum = DocumentType.UNKNOWN

    state = DocumentState(
        merchant_id=merchant_id,
        raw_text=raw_text,
        doc_type_hint=doc_type_enum,
        budget=BudgetState(
            max_steps=10,
            max_tool_calls=30,
            max_tokens=40_000,
            max_wall_seconds=180.0,
            max_cost_usd=0.10,
        ),
    )

    # Yield initial state
    yield {
        "event": "state_update",
        "data": json.dumps({
            "state":   _serialize_state(state),
            "is_mock": is_mock,
        }),
    }

    # Monkey-patch loop to emit SSE at each phase
    import agent.loop as loop_module

    original_plan    = loop_module.phase_plan
    original_act     = loop_module.phase_act
    original_observe = loop_module.phase_observe
    original_decide  = loop_module.phase_decide

    event_queue: asyncio.Queue = asyncio.Queue()

    async def patched_plan(s, r):
        result = await original_plan(s, r)
        await event_queue.put(("state_update", _serialize_state(s)))
        return result

    async def patched_act(s, plan_iter):
        results = await original_act(s, plan_iter)
        for tc in results:
            await event_queue.put(("tool_call", {
                "tool_name":  tc.tool_name,
                "success":    tc.success,
                "latency_ms": round(tc.latency_ms, 1),
                "retry_count": tc.retry_count,
                "output":     tc.output,
                "error":      tc.error,
            }))
        await event_queue.put(("state_update", _serialize_state(s)))
        return results

    def patched_observe(s, tool_calls):
        original_observe(s, tool_calls)
        event_queue.put_nowait(("state_update", _serialize_state(s)))

    async def patched_decide(s, r):
        result = await original_decide(s, r)
        await event_queue.put(("state_update", _serialize_state(s)))
        return result

    loop_module.phase_plan    = patched_plan
    loop_module.phase_act     = patched_act
    loop_module.phase_observe = patched_observe
    loop_module.phase_decide  = patched_decide

    try:
        agent_task = asyncio.create_task(run(state, router))

        while not agent_task.done():
            try:
                event_type, payload = await asyncio.wait_for(
                    event_queue.get(), timeout=0.1
                )
                yield {"event": event_type, "data": json.dumps(payload)}
            except asyncio.TimeoutError:
                continue

        # Drain remaining events
        while not event_queue.empty():
            event_type, payload = event_queue.get_nowait()
            yield {"event": event_type, "data": json.dumps(payload)}

        final_state = await agent_task
        serialized  = _serialize_state(final_state)

        yield {"event": "done", "data": json.dumps(serialized)}

        # Store in history
        _run_history.insert(0, {
            "timestamp":   time.strftime("%H:%M:%S"),
            "merchant_id": merchant_id,
            "decision":    final_state.decision.value,
            "confidence":  round(final_state.confidence_score, 2),
            "steps":       final_state.budget.steps_used,
            "tokens":      final_state.total_tokens(),
            "cost":        round(final_state.total_cost_usd(), 5),
            "is_mock":     is_mock,
        })
        if len(_run_history) > _MAX_HISTORY:
            _run_history.pop()

    except Exception as exc:
        yield {"event": "error", "data": json.dumps({"message": str(exc)})}
    finally:
        loop_module.phase_plan    = original_plan
        loop_module.phase_act     = original_act
        loop_module.phase_observe = original_observe
        loop_module.phase_decide  = original_decide


def _serialize_state(state: DocumentState) -> dict:
    ext = state.extracted
    ver = state.verification
    b   = state.budget

    tool_log = []
    for it in state.iterations:
        for tc in it.tool_calls:
            tool_log.append({
                "step":       it.step,
                "tool":       tc.tool_name,
                "success":    tc.success,
                "latency_ms": round(tc.latency_ms, 1),
                "retries":    tc.retry_count,
                "output":     tc.output,
                "error":      tc.error,
            })

    return {
        "merchant_id":     state.merchant_id,
        "phase":           state.phase.value,
        "decision":        state.decision.value,
        "confidence":      round(state.confidence_score, 3),
        "halt_reason":     state.halt_reason,
        "doc_type":        state.doc_type_hint.value,
        "extracted": {
            "merchant_name":  ext.merchant_name,
            "gstin":          ext.gstin,
            "pan_number":     ext.pan_number,
            "bank_account":   ext.bank_account,
            "ifsc_code":      ext.ifsc_code,
            "address":        ext.registered_address,
            "business_cat":   ext.business_category,
            "ocr_confidence": round(ext.confidence, 2),
        },
        "verification": {
            "gst":        ver.gst_status.value,
            "pan":        ver.pan_status.value,
            "bank":       ver.bank_status.value,
            "cross_check": ver.cross_check_passed,
            "notes":      ver.notes,
        },
        "budget": {
            "steps_used":     b.steps_used,
            "max_steps":      b.max_steps,
            "tokens_used":    b.tokens_used,
            "max_tokens":     b.max_tokens,
            "cost_used":      round(b.cost_usd_used, 5),
            "max_cost":       b.max_cost_usd,
            "tools_used":     b.tool_calls_used,
            "max_tools":      b.max_tool_calls,
            "wall_s":         round(time.time() - b.start_time, 1),
            "max_wall_s":     b.max_wall_seconds,
        },
        "tool_log":    tool_log,
        "error_log":   state.error_log,
        "reasoning":   [
            {"step": i.step, "phase": i.phase.value, "text": i.reasoning}
            for i in state.iterations
        ],
        "raw_text_snippet": state.raw_text[:400],
    }


# ── Routes ─────────────────────────────────────────────────────────────────

@app.get("/api/fixtures")
async def get_fixtures():
    return JSONResponse([
        {
            "id":                f["id"],
            "label":             f["label"],
            "doc_type":          f.get("doc_type", "UNKNOWN"),
            "expected_decision": f.get("expected_decision", ""),
            "raw_text":          f["raw_text"],
        }
        for f in _fixtures
    ])


@app.post("/api/run")
async def run_agent(request: Request):
    body        = await request.json()
    merchant_id = body.get("merchant_id", f"MERCH_{int(time.time())}")
    raw_text    = body.get("raw_text", "")
    doc_type    = body.get("doc_type", "UNKNOWN")

    return EventSourceResponse(_stream_agent(merchant_id, raw_text, doc_type))


@app.get("/api/history")
async def get_history():
    return JSONResponse(_run_history)


@app.get("/", response_class=HTMLResponse)
async def serve_ui():
    html_path = Path(__file__).parent / "ui" / "index.html"
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)