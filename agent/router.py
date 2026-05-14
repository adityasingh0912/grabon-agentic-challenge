"""
agent/router.py
---------------
Multi-model routing logic.

Routing policy:
  PLAN phase   → cheap fast model  (Gemini Flash / GPT-4o-mini / Groq Llama)
  ACT phase    → deterministic (no LLM needed — just tool execution)
  OBSERVE      → deterministic (parse tool outputs)
  DECIDE phase → capable model   (Claude Sonnet / GPT-4o)

Cost annotations (approximate, USD per 1M tokens):
  gemini-1.5-flash      : input $0.075,  output $0.30
  gpt-4o-mini           : input $0.15,   output $0.60
  groq/llama-3.1-8b     : input $0.05,   output $0.08   (extremely cheap)
  claude-sonnet-4-5     : input $3.00,   output $15.00
  gpt-4o                : input $2.50,   output $10.00
"""

from __future__ import annotations

import os
import json
import time
import logging
from typing import Any

import anthropic
import openai
import google.generativeai as genai
from groq import Groq

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────
# Cost table  (USD per 1k tokens)
# ──────────────────────────────────────────────
COST_PER_1K = {
    "gemini-1.5-flash":          {"in": 0.000075,  "out": 0.000300},
    "gpt-4o-mini":               {"in": 0.000150,  "out": 0.000600},
    "llama-3.1-8b-instant":      {"in": 0.000050,  "out": 0.000080},
    "llama-3.3-70b-versatile":   {"in": 0.000590,  "out": 0.000790}, # <--- ADD THIS LINE
    "claude-haiku-4-5-20251001": {"in": 0.000800,  "out": 0.004000},
    "claude-sonnet-4-5":         {"in": 0.003000,  "out": 0.015000},
    "gpt-4o":                    {"in": 0.002500,  "out": 0.010000},
}

# Phase → preferred model (in priority order, first available wins)
# Phase → preferred model (in priority order, first available wins)
ROUTING_POLICY = {
    "PLAN": [
        ("groq",      "llama-3.3-70b-versatile"),  # <--- Upgrade to 70B here!
        ("openai",    "gpt-4o-mini"),
        ("anthropic", "claude-haiku-4-5-20251001"),
        ("google",    "gemini-1.5-flash"),
    ],
    "DECIDE": [
        ("anthropic", "claude-sonnet-4-5"),
        ("openai",    "gpt-4o"),
        ("groq",      "llama-3.3-70b-versatile"),  # <--- Upgrade to 70B as a solid backup here too
        ("google",    "gemini-1.5-flash"),
    ],
    "EXTRACT": [   # field extraction sub-task
        ("groq",    "llama-3.1-8b-instant"),       # Keeping 8B here is fine since extraction is simple
        ("google",  "gemini-1.5-flash"),
        ("openai",  "gpt-4o-mini"),
    ],
}

def _calc_cost(model: str, tokens_in: int, tokens_out: int) -> float:
    table = COST_PER_1K.get(model, {"in": 0.003, "out": 0.015})
    return (tokens_in / 1000) * table["in"] + (tokens_out / 1000) * table["out"]


class ModelRouter:
    """
    Initialises all available providers once.
    Routes calls to the cheapest available model that meets the phase requirement.
    Tracks per-call cost and latency.
    Falls back gracefully if a provider errors.
    """

    def __init__(self):
        self._anthropic = None
        self._openai    = None
        self._groq      = None
        self._gemini_ok = False

        # Anthropic
        key = os.getenv("ANTHROPIC_API_KEY", "")
        if key:
            self._anthropic = anthropic.Anthropic(api_key=key)
            logger.info("✓ Anthropic client initialised")

        # OpenAI
        key = os.getenv("OPENAI_API_KEY", "")
        if key:
            self._openai = openai.OpenAI(api_key=key)
            logger.info("✓ OpenAI client initialised")

        # Groq
        key = os.getenv("GROQ_API_KEY", "")
        if key:
            self._groq = Groq(api_key=key)
            logger.info("✓ Groq client initialised")

        # Gemini
        key = os.getenv("GOOGLE_API_KEY", "")
        if key:
            genai.configure(api_key=key)
            self._gemini_ok = True
            logger.info("✓ Gemini client initialised")

    def available_providers(self) -> list[str]:
        out = []
        if self._anthropic:  out.append("anthropic")
        if self._openai:     out.append("openai")
        if self._groq:       out.append("groq")
        if self._gemini_ok:  out.append("google")
        return out

    def call(
        self,
        phase: str,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 1024,
    ) -> tuple[str, str, int, int, float]:
        """
        Returns (response_text, model_used, tokens_in, tokens_out, cost_usd).
        Tries providers in routing priority order; raises RuntimeError if all fail.
        """
        providers_to_try = ROUTING_POLICY.get(phase, ROUTING_POLICY["DECIDE"])

        for provider, model in providers_to_try:
            if provider not in self.available_providers():
                continue
            try:
                t0 = time.time()
                text, tin, tout = self._dispatch(provider, model, system_prompt, user_prompt, max_tokens)
                latency = (time.time() - t0) * 1000
                cost = _calc_cost(model, tin, tout)
                logger.debug(f"  [{provider}/{model}] {tin}in {tout}out ${cost:.5f} {latency:.0f}ms")
                return text, model, tin, tout, cost
            except Exception as exc:
                logger.warning(f"  [{provider}/{model}] failed: {exc} — trying next")
                continue

        raise RuntimeError(f"All providers failed for phase={phase}")

    # ── private dispatchers ──────────────────────────────────────────────

    def _dispatch(self, provider: str, model: str, system: str, user: str, max_tokens: int):
        if provider == "anthropic":
            return self._call_anthropic(model, system, user, max_tokens)
        if provider == "openai":
            return self._call_openai(model, system, user, max_tokens)
        if provider == "groq":
            return self._call_groq(model, system, user, max_tokens)
        if provider == "google":
            return self._call_gemini(model, system, user, max_tokens)
        raise ValueError(f"Unknown provider: {provider}")

    def _call_anthropic(self, model, system, user, max_tokens):
        resp = self._anthropic.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = resp.content[0].text
        return text, resp.usage.input_tokens, resp.usage.output_tokens

    def _call_openai(self, model, system, user, max_tokens):
        # Only use JSON mode if we are in a planning or deciding phase that requires it
        is_json_request = "JSON" in system or "json" in system.lower()
        kwargs = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ]
        }
        if is_json_request:
            kwargs["response_format"] = {"type": "json_object"}

        resp = self._openai.chat.completions.create(**kwargs)
        text = resp.choices[0].message.content
        
        # Safe token extraction
        tin = resp.usage.prompt_tokens if getattr(resp, 'usage', None) else 0
        tout = resp.usage.completion_tokens if getattr(resp, 'usage', None) else 0
        return text, tin, tout

    def _call_groq(self, model, system, user, max_tokens):
        is_json_request = "JSON" in system or "json" in system.lower()
        kwargs = {
            "model": model,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user",   "content": user},
            ]
        }
        if is_json_request:
            kwargs["response_format"] = {"type": "json_object"}

        resp = self._groq.chat.completions.create(**kwargs)
        text = resp.choices[0].message.content
        
        # Safe token extraction
        tin = resp.usage.prompt_tokens if getattr(resp, 'usage', None) else 0
        tout = resp.usage.completion_tokens if getattr(resp, 'usage', None) else 0
        return text, tin, tout

    def _call_gemini(self, model, system, user, max_tokens):
        m = genai.GenerativeModel(
            model_name=model,
            system_instruction=system,
            generation_config={"max_output_tokens": max_tokens},
        )
        resp = m.generate_content(user)
        text = resp.text
        # Gemini token counts
        tin  = getattr(resp.usage_metadata, "prompt_token_count", 200)
        tout = getattr(resp.usage_metadata, "candidates_token_count", 100)
        return text, tin, tout
