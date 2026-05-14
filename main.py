"""
main.py
-------
Entry point. Run a single document or a batch of documents through the
onboarding agent with the live terminal observability UI.

Usage:
  python main.py --doc "GST doc text here"
  python main.py --file path/to/document.txt
  python main.py --batch eval/fixtures/documents.json  [--mock]
  python main.py --demo                                 # runs 3 fixtures as a demo
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
load_dotenv()  # Leaving this empty tells it to auto-find the .env in the root folder!
from rich.console import Console
from rich.live import Live

# ── Ensure project root on path ───────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from agent.loop import run
from agent.router import ModelRouter
from agent.state import BudgetState, DocumentState, DocumentType
from eval.eval import MockRouter
from observability.terminal_ui import console, print_final_summary, render_state

logging.basicConfig(level=logging.WARNING, format="%(levelname)s │ %(message)s")
logger = logging.getLogger("main")


DEFAULT_BUDGET = BudgetState(
    max_steps=10,
    max_tool_calls=30,
    max_tokens=40_000,
    max_wall_seconds=180.0,
    max_cost_usd=0.10,
)

DEMO_FIXTURES = ["HAPPY_01", "PARTIAL_01", "PARTIAL_04"]   # approved / escalate / rejected


async def process_document(
    merchant_id: str,
    raw_text: str,
    router,
    doc_type: DocumentType = DocumentType.UNKNOWN,
    live_ui: bool = True,
) -> DocumentState:
    state = DocumentState(
        merchant_id=merchant_id,
        raw_text=raw_text,
        doc_type_hint=doc_type,
        budget=BudgetState(**DEFAULT_BUDGET.model_dump()),
    )

    if live_ui:
        with Live(render_state(state), console=console, refresh_per_second=4) as live:
            # Monkey-patch loop to refresh UI at each iteration
            original_run = run.__wrapped__ if hasattr(run, "__wrapped__") else run

            async def run_with_ui(s, r):
                import agent.loop as loop_module
                original_phase_plan  = loop_module.phase_plan
                original_phase_act   = loop_module.phase_act
                original_phase_obs   = loop_module.phase_observe
                original_phase_dec   = loop_module.phase_decide

                async def patched_plan(state, router):
                    result = await original_phase_plan(state, router)
                    live.update(render_state(state))
                    return result

                async def patched_act(state, plan_iter):
                    result = await original_phase_act(state, plan_iter)
                    live.update(render_state(state))
                    return result

                def patched_obs(state, tool_calls):
                    original_phase_obs(state, tool_calls)
                    live.update(render_state(state))

                async def patched_dec(state, router):
                    result = await original_phase_dec(state, router)
                    live.update(render_state(state))
                    return result

                loop_module.phase_plan    = patched_plan
                loop_module.phase_act     = patched_act
                loop_module.phase_observe = patched_obs
                loop_module.phase_decide  = patched_dec

                try:
                    return await original_run(s, r)
                finally:
                    loop_module.phase_plan    = original_phase_plan
                    loop_module.phase_act     = original_phase_act
                    loop_module.phase_observe = original_phase_obs
                    loop_module.phase_decide  = original_phase_dec

            state = await run_with_ui(state, router)
            live.update(render_state(state))
    else:
        state = await run(state, router)

    return state


async def main():
    parser = argparse.ArgumentParser(description="GrabOn Merchant Onboarding Agent")
    group  = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--doc",   help="Raw document text (inline)")
    group.add_argument("--file",  help="Path to text file containing document")
    group.add_argument("--batch", help="Path to fixtures JSON for batch processing")
    group.add_argument("--demo",  action="store_true", help="Run 3 demo fixtures")
    parser.add_argument("--mock", action="store_true", help="Use mock LLM router")
    parser.add_argument("--id",   default="MERCHANT_001", help="Merchant ID (for --doc / --file)")
    parser.add_argument("--no-ui", action="store_true", help="Disable live terminal UI")
    args = parser.parse_args()

    router = MockRouter() if args.mock else ModelRouter()

    if not args.mock:
        providers = router.available_providers()
        console.print(f"[dim]Active providers: {providers}[/dim]")
        if not providers:
            console.print("[red]No API keys found in environment. Use --mock for offline testing.[/red]")
            console.print("[dim]Set ANTHROPIC_API_KEY, OPENAI_API_KEY, GROQ_API_KEY, or GOOGLE_API_KEY[/dim]")
            sys.exit(1)

    # ── Single document ──────────────────────────────────────────────────
    if args.doc:
        state = await process_document(args.id, args.doc, router, live_ui=not args.no_ui)
        print_final_summary([state])

    elif args.file:
        text = Path(args.file).read_text()
        state = await process_document(args.id, text, router, live_ui=not args.no_ui)
        print_final_summary([state])

    # ── Batch / demo ─────────────────────────────────────────────────────
    else:
        fixtures_path = "eval/fixtures/documents.json"
        if args.batch:
            fixtures_path = args.batch

        with open(fixtures_path, encoding="utf-8") as f:
            all_fixtures = json.load(f)["fixtures"]

        if args.demo:
            fixtures = [f for f in all_fixtures if f["id"] in DEMO_FIXTURES]
            console.print(f"[cyan]Demo mode: running {len(fixtures)} fixtures[/cyan]\n")
        else:
            fixtures = all_fixtures
            console.print(f"[cyan]Batch mode: running {len(fixtures)} fixtures[/cyan]\n")

        states = []
        for fixture in fixtures:
            console.rule(f"[dim]{fixture['id']} — {fixture['label']}")
            state = await process_document(
                fixture["id"],
                fixture["raw_text"],
                router,
                live_ui=not args.no_ui,
            )
            states.append(state)

        print_final_summary(states)


if __name__ == "__main__":
    asyncio.run(main())
