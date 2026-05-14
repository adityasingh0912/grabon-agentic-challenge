"""
observability/terminal_ui.py
-----------------------------
Real-time terminal dashboard using `rich`.
Shows: current phase, tool call history, token curve, per-step reasoning.
"""

from __future__ import annotations

import time
from typing import Optional

from rich import box
from rich.columns import Columns
from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn
from rich.table import Table
from rich.text import Text

from agent.state import AgentPhase, DocumentState

console = Console()


def phase_color(phase: AgentPhase) -> str:
    return {
        AgentPhase.PLAN:    "cyan",
        AgentPhase.ACT:     "yellow",
        AgentPhase.OBSERVE: "blue",
        AgentPhase.DECIDE:  "magenta",
        AgentPhase.DONE:    "green",
        AgentPhase.HALTED:  "red",
    }.get(phase, "white")


def decision_color(decision: str) -> str:
    return {
        "APPROVED":       "green",
        "REJECTED":       "red",
        "ESCALATE_HUMAN": "yellow",
        "INCOMPLETE":     "dim white",
    }.get(decision, "white")


def render_state(state: DocumentState) -> Panel:
    """Build the full live panel for one document's state."""

    # ── Header ──────────────────────────────────────────────────────────
    phase_txt = Text(f"● {state.phase.value}", style=f"bold {phase_color(state.phase)}")
    header    = Text(f"Merchant: {state.merchant_id}  ", style="bold white")
    header.append_text(phase_txt)

    # ── Budget bar ──────────────────────────────────────────────────────
    b = state.budget
    elapsed = time.time() - b.start_time
    step_pct  = int((b.steps_used      / b.max_steps)        * 20)
    tok_pct   = int((b.tokens_used     / b.max_tokens)       * 20)
    cost_pct  = int((b.cost_usd_used   / b.max_cost_usd)     * 20)

    def bar(filled: int, total: int = 20, color: str = "green") -> Text:
        t = Text()
        t.append("█" * filled,          style=color)
        t.append("░" * (total - filled), style="dim")
        return t

    budget_table = Table(box=None, show_header=False, padding=(0, 1))
    budget_table.add_column(width=12)
    budget_table.add_column(width=22)
    budget_table.add_column(width=18)
    budget_table.add_row("Steps",   bar(step_pct,  color="cyan"),    f"{b.steps_used}/{b.max_steps}")
    budget_table.add_row("Tokens",  bar(tok_pct,   color="yellow"),  f"{b.tokens_used:,}/{b.max_tokens:,}")
    budget_table.add_row("Cost",    bar(cost_pct,  color="green"),   f"${b.cost_usd_used:.5f} / ${b.max_cost_usd}")
    budget_table.add_row("Time",    bar(int(min(elapsed / b.max_wall_seconds, 1) * 20), color="magenta"),
                         f"{elapsed:.1f}s / {b.max_wall_seconds}s")

    # ── Extracted fields ────────────────────────────────────────────────
    ext = state.extracted
    ver = state.verification
    fields_table = Table(box=box.SIMPLE, show_header=True, header_style="bold dim")
    fields_table.add_column("Field",   width=20)
    fields_table.add_column("Value",   width=30)
    fields_table.add_column("Status",  width=12)

    def vstyle(status) -> str:
        return {"VERIFIED": "green", "FAILED": "red", "PENDING": "yellow", "SKIPPED": "dim"}.get(status, "white")

    fields_table.add_row("Merchant Name",  ext.merchant_name or "—",  "")
    fields_table.add_row("GSTIN",          ext.gstin or "—",          Text(ver.gst_status.value,  style=vstyle(ver.gst_status.value)))
    fields_table.add_row("PAN",            ext.pan_number or "—",     Text(ver.pan_status.value,  style=vstyle(ver.pan_status.value)))
    fields_table.add_row("Bank Account",   ext.bank_account or "—",   Text(ver.bank_status.value, style=vstyle(ver.bank_status.value)))
    fields_table.add_row("IFSC",           ext.ifsc_code or "—",      "")
    fields_table.add_row("Cross-check",    "PASSED" if ver.cross_check_passed else "—",
                         Text("✓" if ver.cross_check_passed else "✗",
                              style="green" if ver.cross_check_passed else "dim"))

    # ── Tool call history ────────────────────────────────────────────────
    tools_table = Table(box=box.SIMPLE, show_header=True, header_style="bold dim")
    tools_table.add_column("Tool",     width=22)
    tools_table.add_column("Status",  width=8)
    tools_table.add_column("Lat(ms)", width=8)
    tools_table.add_column("Retry",   width=5)

    for it in state.iterations:
        for tc in it.tool_calls:
            ok_txt  = Text("✓", style="green") if tc.success else Text("✗", style="red")
            tools_table.add_row(tc.tool_name, ok_txt, f"{tc.latency_ms:.0f}", str(tc.retry_count))

    # ── Step reasoning log ───────────────────────────────────────────────
    reasoning_lines = []
    for it in state.iterations[-5:]:   # show last 5
        color = phase_color(it.phase)
        reasoning_lines.append(
            Text(f"[{it.phase.value}] ", style=f"bold {color}") +
            Text(it.reasoning[:100], style="dim white")
        )

    reasoning_text = Text("\n").join(reasoning_lines) if reasoning_lines else Text("(no steps yet)", style="dim")

    # ── Decision banner ──────────────────────────────────────────────────
    dec_str   = state.decision.value
    dec_color = decision_color(dec_str)
    decision_panel = Panel(
        Text(f"{dec_str}  (confidence: {state.confidence_score:.0%})", style=f"bold {dec_color}"),
        title="Decision",
        border_style=dec_color,
        height=3,
    )

    if state.halt_reason:
        halt_note = Panel(Text(f"HALTED: {state.halt_reason}", style="bold red"), border_style="red", height=3)
    else:
        halt_note = Text("")

    # ── Assemble layout ──────────────────────────────────────────────────
    layout = Table.grid(padding=1)
    layout.add_column()
    layout.add_column()

    layout.add_row(
        Panel(budget_table,  title="Budget",      border_style="dim"),
        Panel(fields_table,  title="Extracted",   border_style="dim"),
    )
    layout.add_row(
        Panel(tools_table,   title="Tool Calls",  border_style="dim"),
        Panel(reasoning_text, title="Reasoning",  border_style="dim"),
    )
    if state.phase in (AgentPhase.DONE, AgentPhase.HALTED):
        layout.add_row(decision_panel, halt_note or Text(""))

    return Panel(layout, title=header, border_style=phase_color(state.phase), padding=0)


def print_final_summary(states: list[DocumentState]) -> None:
    """Print a summary table across all processed documents."""
    console.print("\n")
    table = Table(title="Onboarding Run Summary", box=box.ROUNDED, header_style="bold cyan")
    table.add_column("Merchant ID",   width=20)
    table.add_column("Decision",      width=18)
    table.add_column("Confidence",    width=12)
    table.add_column("Steps",         width=7)
    table.add_column("Tools",         width=7)
    table.add_column("Tokens",        width=10)
    table.add_column("Cost (USD)",    width=12)
    table.add_column("Phase",         width=10)

    for s in states:
        dec_color = decision_color(s.decision.value)
        table.add_row(
            s.merchant_id,
            Text(s.decision.value, style=f"bold {dec_color}"),
            f"{s.confidence_score:.0%}",
            str(s.budget.steps_used),
            str(s.budget.tool_calls_used),
            f"{s.total_tokens():,}",
            f"${s.total_cost_usd():.5f}",
            Text(s.phase.value, style=phase_color(s.phase)),
        )

    console.print(table)

    total_cost  = sum(s.total_cost_usd() for s in states)
    total_tok   = sum(s.total_tokens()   for s in states)
    approved    = sum(1 for s in states if s.decision.value == "APPROVED")
    escalated   = sum(1 for s in states if s.decision.value == "ESCALATE_HUMAN")
    rejected    = sum(1 for s in states if s.decision.value == "REJECTED")

    console.print(f"\n[bold]Total:[/bold] {len(states)} docs | "
                  f"[green]Approved: {approved}[/green] | "
                  f"[yellow]Escalated: {escalated}[/yellow] | "
                  f"[red]Rejected: {rejected}[/red] | "
                  f"Tokens: {total_tok:,} | Cost: ${total_cost:.5f}")
    console.print()
