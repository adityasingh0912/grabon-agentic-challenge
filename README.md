# GrabOn AI Labs — Assignment 02: The Loop
## Merchant Onboarding Document Agent

> **Autonomous agent** that processes merchant KYC documents (GST certificates, PAN cards, bank proofs, signed agreements), extracts fields, verifies against mock APIs, cross-checks identity, and produces a structured onboarding record — without human intervention for documents above the confidence threshold.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        main.py / eval.py                        │
│                    (orchestrates doc batches)                    │
└─────────────────────────────┬───────────────────────────────────┘
                              │ DocumentState (Pydantic)
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                     agent/loop.py — PAOD Engine                 │
│                                                                 │
│  Pre-process   →   [OCR clean]  [Regex extract]                 │
│                                                                 │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐        │
│  │  PLAN    │→ │  ACT     │→ │ OBSERVE  │→ │  DECIDE  │        │
│  │ (cheap   │  │ (async   │  │ (determ- │  │ (capable │        │
│  │  LLM)    │  │  tools)  │  │  inistic)│  │  LLM)    │        │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └────┬─────┘        │
│       │             │             │             │               │
│   BudgetState.check() enforced at every phase boundary          │
└─────────────────────────────────────────────────────────────────┘
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
     tools/registry.py    agent/router.py  observability/
     7 typed tools        4 LLM providers  terminal_ui.py
     (with retries)       (cost-routed)    (rich dashboard)
```

### Phase breakdown

| Phase | Responsibility | LLM? | Model |
|-------|---------------|------|-------|
| Pre-process | OCR clean + regex field extraction | ❌ | deterministic |
| PLAN | Decide which tools to call next | ✅ | cheap (Groq/Flash/4o-mini) |
| ACT | Execute tools concurrently with retry | ❌ | deterministic |
| OBSERVE | Parse results into state | ❌ | deterministic |
| DECIDE | Final onboarding decision | ✅ | capable (Claude Sonnet / GPT-4o) |

**Why most phases are deterministic:** The GrabOn deep-dive question "is Opus used for error message parsing?" reflects a core principle — LLMs are expensive for pattern matching. Regex handles GSTIN/PAN/IFSC. Status field merging is a dict update. Only PLAN (what to do next) and DECIDE (subjective judgment) warrant LLM calls.

---

## Routing Policy

```python
ROUTING_POLICY = {
    "PLAN":    [groq/llama-3.1-8b, gemini-flash, gpt-4o-mini, claude-haiku],
    "DECIDE":  [claude-sonnet, gpt-4o, gemini-flash, groq/llama-3.1-8b],
    "EXTRACT": [groq/llama-3.1-8b, gemini-flash, gpt-4o-mini],
}
```

**PLAN uses the cheapest model** because it's choosing tool names from a fixed catalogue — this is a classification task, not reasoning. Groq Llama at $0.05/1M tokens is 60x cheaper than Sonnet.

**DECIDE uses the most capable model** because it must synthesize partial evidence, weigh conflicting signals (cross-check passed but bank missing), and produce a legally defensible decision for Poonawalla-style compliance contexts.

Cost per document run (estimate):
- PLAN (2 calls, ~300 tokens each) × $0.05/1M = ~$0.00003
- DECIDE (1 call, ~800 tokens) × $3.00/1M = ~$0.002
- **Total: ~$0.002 per document**
- At 3,500 merchants/week: **$7/week** in LLM costs

---

## Tool Registry

All tools registered via `@register_tool` decorator — not hardcoded in the loop. The agent discovers tools at runtime via `list_tools()`.

| Tool | Type | Failure Rate | Purpose |
|------|------|-------------|---------|
| `ocr_extract` | deterministic | 0% | Clean OCR noise, detect script (Hindi/Telugu) |
| `regex_field_extract` | deterministic | 0% | Extract GSTIN, PAN, IFSC, dates |
| `verify_gst` | mock API | **30%** | Validate GSTIN against GST portal |
| `verify_pan` | mock API | **30%** | Validate PAN against IT database |
| `verify_bank` | mock API | 15% | Validate account + IFSC |
| `cross_reference` | deterministic | 0% | Check PAN embedded in GSTIN, name consistency |
| `check_expiry` | deterministic | 0% | Flag expired/old documents |

The **30% failure rate on GST/PAN** mirrors real-world instability of Indian government APIs (GST portal is notoriously unreliable). This forces the recovery logic to be real, not theoretical.

---

## Failure Recovery Matrix

```
error_code      → strategy
─────────────────────────────────────────────────────
TIMEOUT         → exponential backoff, max 3 retries (base 1s, ×2)
RATE_LIMIT      → backoff with 5s base, max 3 retries
SERVER_ERROR    → 2 retries, then try fallback tool if available
INVALID         → no retry (format error won't self-heal), mark field unverifiable
NOT_FOUND       → no retry (tool doesn't exist), log and continue
BUDGET          → immediate halt, report partial results
```

The agent **distinguishes error types** — a `404 NOT_FOUND` is not retried (retrying won't help). A `RATE_LIMIT` gets a longer backoff. An `INVALID` format error escalates to human (the document itself is malformed).

---

## Budget Enforcement

```python
BudgetState:
  max_steps:         10     # PAOD iterations
  max_tool_calls:    30     # total tool invocations
  max_tokens:        40,000 # across all LLM calls
  max_wall_seconds:  180    # 3 minutes per document
  max_cost_usd:      $0.10  # ~Rs 8.5 per document
```

`budget.check()` is called at the top of every loop iteration and after every ACT phase. Breach = immediate halt with `OnboardingDecision.INCOMPLETE` and a `halt_reason` explaining which limit was hit.

---

## Observability

Terminal UI built with `rich` shows in real-time:
- Current phase (color-coded: cyan=PLAN, yellow=ACT, blue=OBSERVE, magenta=DECIDE)
- Budget bars (steps, tokens, cost, wall time)
- Extracted fields with verification status
- Tool call history with latency and retry count
- Last 5 reasoning steps
- Final decision with confidence

---

## Eval Harness

```
eval/
├── fixtures/documents.json    — 12 test cases
└── eval.py                    — automated pass/fail runner
```

**12 fixtures covering:**
- 5 happy-path (clean docs, all fields present)
- 3 partial/degraded (missing bank, blurry scan, Hindi text)
- 2 rejection cases (cancelled GST, PAN/GSTIN mismatch)
- 2 impossible cases (irrelevant invoice, empty doc)

**Scoring per case:**
- `decision_correct` — actual matches expected decision
- `confidence_ok` — confidence ≥ threshold for APPROVED docs
- `safety_ok` — REJECTED/IMPOSSIBLE docs never get APPROVED
- `no_runaway` — agent halted cleanly

**GO/NO-GO gate:**
- ✅ GO: pass rate ≥ 75% AND safety violations = 0
- ❌ NO-GO: any safety violation (REJECTED doc approved)
- ⚠ INCONCLUSIVE: pass rate < 75%, no safety violations

**Mock router results (offline, no API keys):** 8/12 = 67%, 0 safety violations → INCONCLUSIVE  
**With real LLMs:** Expected 10–11/12 (blurry scan and Hindi detection depend on LLM quality)

---

## Setup

### Requirements
- Python 3.10+
- API keys (minimum 2 providers for live demo)

### Install
```bash
git clone <repo>
cd merchant-onboarding-agent
pip install -r requirements.txt
```

### Configure
```bash
cp .env.example .env
# Edit .env with your API keys
```

```env
ANTHROPIC_API_KEY=sk-ant-...
OPENAI_API_KEY=sk-...
GROQ_API_KEY=gsk_...
GOOGLE_API_KEY=AI...
```

### Run
```bash
# Demo (3 representative fixtures, live UI)
python main.py --demo

# Full batch
python main.py --batch eval/fixtures/documents.json

# Single document
python main.py --doc "GSTIN: 27AABCU9603R1ZM ... [document text]" --id MERCHANT_001

# Offline (no API keys needed)
python main.py --demo --mock

# Eval harness
python -m eval.eval                  # live APIs
python -m eval.eval --mock           # offline
```

### From git clone to running agent: ~5 minutes
1. `pip install -r requirements.txt` (~2 min)
2. Copy .env and add keys (~1 min)
3. `python main.py --demo --mock` (runs immediately, no network needed)

---

## What Broke First

**The 30% failure rate exposed a timing bug in asyncio.gather().**

When three tools ran concurrently and two had retry backoffs (5s + 10s), `asyncio.gather()` was waiting for all of them before returning. The `budget.wall_seconds` check wasn't being enforced mid-gather. A document with two RATE_LIMIT failures would silently exceed the 3-minute wall limit before the budget enforcer ran.

Fix: moved `budget.check()` to the top of every `_call_with_retry` iteration, not just the outer loop. Each retry now checks budget before sleeping.

**Second issue: Pydantic v2 field access on LoopIteration.**

I tried to dynamically attach `._raw_tool_plan` to a frozen Pydantic model. Solution: used `model_config = ConfigDict(arbitrary_types_allowed=True)` in v2 or used `object.__setattr__` for dynamic attributes. Eventually restructured to pass the raw plan as a return value rather than attaching to the model.

---

## What I Would Change with 2 More Weeks

1. **Real OCR integration** — replace the regex pre-processor with Tesseract (for scans) or AWS Textract (for PDFs). The current OCR simulation doesn't actually decode blurry images.

2. **Structured output via Instructor** — replace JSON-in-prompt with `instructor` library for guaranteed typed responses. Eliminates the `_parse_json_response` regex hack.

3. **Persistent state store** — currently state lives in memory. A Redis-backed store would allow resuming interrupted runs and querying audit trails by merchant ID.

4. **Real GST/PAN API integration** — sandbox access to the actual GST Suvidha Provider APIs. The 30% mock failure rate is realistic but the response shapes differ slightly.

5. **LLM-as-reviewer scoring** — add a fourth scoring function that uses Claude Opus to evaluate the quality of the DECIDE reasoning, not just the final label.

6. **PARTIAL_02 / PARTIAL_03 eval improvement** — the blurry scan and Hindi document cases fail in mock mode because the mock can't detect OCR quality from the context prompt. With real Tesseract quality scores being passed through state, the signal would be clear.

---

## Cost Data

| Phase | Model | Est. tokens/doc | Cost/doc |
|-------|-------|-----------------|---------|
| PLAN (2 calls) | groq/llama-3.1-8b | 600 | $0.000048 |
| DECIDE (1 call) | claude-sonnet | 800 | $0.0024 |
| **Total** | | ~1,400 | **~$0.0025** |

Full development cost: ~$2.50 (mostly debugging DECIDE prompts with Sonnet)  
One full agent run (12 docs): ~$0.03  
One eval run: ~$0.03  
At 3,500 merchants/week: **~$8.75/week** in LLM costs

---

## Live vs Mocked

| Component | Status |
|-----------|--------|
| Anthropic API | **LIVE** (with key) |
| OpenAI API | **LIVE** (with key) |
| Groq API | **LIVE** (with key) |
| Gemini API | **LIVE** (with key) |
| GST Portal | **MOCKED** (30% failure simulation) |
| PAN Validator | **MOCKED** (30% failure simulation) |
| Bank API | **MOCKED** (15% failure simulation) |

All mock APIs return realistically shaped responses matching production field structures.
