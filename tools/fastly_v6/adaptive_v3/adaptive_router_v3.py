#!/usr/bin/env python3
"""Adaptive Recursive Thinking V3 — 9-mode router separating Reasoning Depth from Compute Approximation.

9 Modes:
  Manual concrete modes:
    - instant : T=1, 0 think, fast UI/trivial actions
    - fast    : T=1, 160 think, everyday requests (approx=fast)
    - medium  : T=1, 512 think, standard engineering (approx=balanced)
    - smart   : T=2, 768 think, complex coding & analysis (approx=balanced)
    - high    : T=2, 1536 think, deep reasoning + critique + 1 repair (approx=balanced)
    - xhigh   : T=2, 2560 think, hard engineering + 2 hypotheses + critique (approx=pure)
    - deep    : T=2, 3072 think, maximum accuracy, zero approximation (approx=pure)
    - max     : T=3, 4096 think, multi-hypothesis + critique + 2 repairs (approx=pure)
  Automatic mode:
    - auto    : classifies task complexity, consults error/tool history, starts cheap,
                escalates depth AND tightens approximation (fast -> balanced -> pure) on failures.

NOTE: Never enables GPU governor `max`; mode name `max` refers solely to thinking depth.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Literal

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "adaptive_thinking"))
from adaptive_router import CallTelemetry, ModelProfile, OpenAICompatibleProvider  # type: ignore

ApproxTier = Literal["fast", "balanced", "pure"]
V3ConcreteMode = Literal["instant", "fast", "medium", "smart", "high", "xhigh", "deep", "max"]
V3ModeName = Literal["instant", "fast", "medium", "smart", "high", "xhigh", "deep", "max", "auto"]

LADDER_V3: tuple[V3ConcreteMode, ...] = ("instant", "fast", "medium", "smart", "high", "xhigh", "deep", "max")


@dataclass(frozen=True)
class ThinkingTierV3:
    name: V3ConcreteMode
    reasoning_effort: str
    thinking_budget: int
    max_tokens: int
    loop_passes: int          # T=1, 2, or 3 (clamped to backend capability)
    approx_tier: ApproxTier   # decoupled compute approximation axis!
    hypotheses: int
    critique: bool
    max_repairs: int
    temperature: float


TIERS_V3: dict[V3ConcreteMode, ThinkingTierV3] = {
    "instant": ThinkingTierV3("instant", "none", 0, 384, 1, "fast", 1, False, 0, 0.0),
    "fast":    ThinkingTierV3("fast",    "low",  192, 768, 1, "fast", 1, False, 0, 0.0),
    "medium":  ThinkingTierV3("medium",  "low",  512, 1408, 1, "balanced", 1, False, 1, 0.0),
    "smart":   ThinkingTierV3("smart",   "low",  896, 1792, 2, "balanced", 1, False, 1, 0.0),
    "high":    ThinkingTierV3("high",    "high", 1536, 2304, 2, "balanced", 1, True, 1, 0.0),
    "xhigh":   ThinkingTierV3("xhigh",   "high", 2560, 3072, 2, "pure", 2, True, 2, 0.35),
    "deep":    ThinkingTierV3("deep",    "high", 3072, 3584, 2, "pure", 1, True, 2, 0.0),
    "max":     ThinkingTierV3("max",     "xhigh", 4096, 4608, 3, "pure", 2, True, 2, 0.45),
}


@dataclass
class HistoryContext:
    recent_failures: int = 0
    recent_tool_errors: int = 0
    requires_strict_verification: bool = False
    is_computer_use_click: bool = False


@dataclass
class AdaptiveV3Result:
    mode_requested: V3ModeName
    tiers_used: list[str]
    approx_tiers_used: list[str]
    final_answer: str
    verified: bool | None
    verify_detail: str
    total_ct: int
    total_pt: int
    total_wall_s: float
    escalated_on_error: bool = False
    calls: list[dict[str, Any]] = field(default_factory=list)


def _norm_tokens(prompt: str) -> list[str]:
    buf = []
    cur = []
    for ch in prompt.lower():
        if ch.isalnum() or ch in ("_", "+"):
            cur.append(ch)
        else:
            if cur:
                buf.append("".join(cur))
                cur = []
    if cur:
        buf.append("".join(cur))
    return buf


def classify_start_tier(prompt: str, history: HistoryContext | None = None) -> V3ConcreteMode:
    """Estimate minimal reliable starting tier from task structure + failure/tool history (zero regex hacks)."""
    h = history or HistoryContext()
    if h.is_computer_use_click and h.recent_failures == 0 and h.recent_tool_errors == 0:
        return "instant"

    toks = _norm_tokens(prompt)
    tset = set(toks)
    word_count = len(toks)

    hard_kw = {
        "diophantine", "tarjan", "scc", "fenwick", "dijkstra", "knapsack", "stirling",
        "derangement", "semver", "cron", "deadlock", "overflow", "underflow", "utf8",
        "c++20", "cpp", "rust", "rustc", "architecture", "critical", "bottleneck", "bisect",
    }
    med_kw = {
        "lru", "trie", "rpn", "interval", "intervals", "binary", "matrix", "crc8", "uleb128",
        "zigzag", "ipv4", "roman", "posix", "csv", "median", "dp", "dynamic", "python",
        "fix", "bug", "debug", "refactor", "json", "schema",
    }
    trivial_kw = {"click", "button", "ok", "hello", "status", "ping", "port", "sha256", "translate"}

    hard_score = len(tset & hard_kw)
    med_score = len(tset & med_kw)
    if any(k in prompt.lower() for k in ("o(n log n)", "o(log n)", "o(1)", "multi-step", "многоэтап")):
        hard_score += 1
    if h.requires_strict_verification:
        hard_score += 1

    # Bump tier up when previous attempts or tool calls failed
    bump = min(2, h.recent_failures + (1 if h.recent_tool_errors > 0 else 0))

    if word_count <= 22 and (tset & trivial_kw) and hard_score == 0 and med_score == 0:
        base_idx = 0  # instant
    elif hard_score >= 2 or (hard_score == 1 and word_count > 65):
        base_idx = 3  # smart
    elif hard_score == 1 or med_score >= 2:
        base_idx = 2  # medium
    elif med_score == 1 or word_count > 35:
        base_idx = 1  # fast
    else:
        base_idx = 0  # instant

    return LADDER_V3[min(len(LADDER_V3) - 1, base_idx + bump)]


def is_format_issue(detail: str) -> bool:
    low = (detail or "").lower()
    markers = ("missing answer", "no int", "bad json", "empty", "not dict", "no choice")
    return any(m in low for m in markers)


class AdaptiveRecursiveThinkerV3:
    SYSTEM_PREFIX = (
        "You are a precise software & systems engineer. Follow the requested output format strictly. "
        "For code, emit a single clean fenced code block. Verify edge cases mentally before finishing."
    )

    def __init__(
        self,
        providers: dict[ApproxTier, OpenAICompatibleProvider] | OpenAICompatibleProvider,
        default_mode: V3ModeName = "auto",
    ):
        if isinstance(providers, dict):
            self.providers = providers
        else:
            # Single live server fallback (approx axis recorded for routing/telemetry)
            self.providers = {"fast": providers, "balanced": providers, "pure": providers}
        self.mode: V3ModeName = default_mode

    def set_mode(self, mode: V3ModeName) -> None:
        if mode not in (*LADDER_V3, "auto"):
            raise ValueError(f"Unsupported mode: {mode}")
        self.mode = mode

    def _provider_for(self, approx: ApproxTier) -> OpenAICompatibleProvider:
        return self.providers.get(approx) or next(iter(self.providers.values()))

    def _call_once(
        self,
        tier: ThinkingTierV3,
        prompt: str,
        *,
        role: str,
        extra_system: str = "",
        temp_override: float | None = None,
        verifier: Callable[[str], tuple[bool, str]] | None = None,
    ) -> tuple[str, bool | None, str, dict[str, Any]]:
        prov = self._provider_for(tier.approx_tier)
        sys_msg = self.SYSTEM_PREFIX + (f"\n{extra_system}" if extra_system else "")
        msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": prompt}]
        temp = tier.temperature if temp_override is None else temp_override
        txt, _reasoning, tel = prov.chat(
            msgs,
            reasoning_effort=tier.reasoning_effort,
            thinking_budget=tier.thinking_budget,
            max_tokens=tier.max_tokens,
            temperature=temp,
            loop_passes=tier.loop_passes,
            role=role,
            tier_name=tier.name,
        )
        ok: bool | None = None
        detail = ""
        if verifier is not None:
            ok, detail = verifier(txt)
        cdict = asdict(tel)
        cdict["approx_tier"] = tier.approx_tier
        cdict["verified"] = ok
        cdict["detail"] = detail[:90]
        return txt, ok, detail, cdict

    def solve(
        self,
        prompt: str,
        *,
        mode: V3ModeName | None = None,
        verifier: Callable[[str], tuple[bool, str]] | None = None,
        history: HistoryContext | None = None,
        max_auto_tier: V3ConcreteMode = "deep",
        wall_budget_s: float = 180.0,
    ) -> AdaptiveV3Result:
        eff_mode = mode or self.mode
        t0 = time.perf_counter()
        calls: list[dict[str, Any]] = []
        tiers_used: list[str] = []
        approx_used: list[str] = []
        total_ct = 0
        total_pt = 0
        escalated = False

        if eff_mode != "auto":
            start_idx = LADDER_V3.index(eff_mode)
            end_idx = start_idx
        else:
            start_tier = classify_start_tier(prompt, history)
            start_idx = LADDER_V3.index(start_tier)
            end_idx = max(start_idx, LADDER_V3.index(max_auto_tier))

        best_txt = ""
        best_ok: bool | None = None
        best_detail = ""
        cur_prompt = prompt

        for idx in range(start_idx, end_idx + 1):
            if time.perf_counter() - t0 >= wall_budget_s:
                break
            tier = TIERS_V3[LADDER_V3[idx]]
            tiers_used.append(tier.name)
            if tier.approx_tier not in approx_used:
                approx_used.append(tier.approx_tier)

            # 1. Generate 1..H hypotheses
            cand_ok: bool | None = None
            cand_txt = ""
            cand_detail = ""
            for h_i in range(tier.hypotheses):
                txt, ok, detail, cdict = self._call_once(
                    tier, cur_prompt,
                    role=f"gen_h{h_i+1}",
                    temp_override=(0.0 if h_i == 0 else tier.temperature),
                    verifier=verifier,
                )
                calls.append(cdict)
                total_ct += int(cdict.get("ct", 0))
                total_pt += int(cdict.get("pt", 0))
                if not cand_txt or ok is True:
                    cand_txt, cand_ok, cand_detail = txt, ok, detail
                if ok is True:
                    break

            best_txt, best_ok, best_detail = cand_txt, cand_ok, cand_detail
            if verifier is None or cand_ok is True:
                break

            # Cheap format-only repair without escalating compute tier
            if is_format_issue(cand_detail) and (time.perf_counter() - t0 < wall_budget_s):
                fix_p = f"{prompt}\n\nYour previous reply violated the required format ({cand_detail}). Output ONLY the properly formatted final answer."
                txt, ok, detail, cdict = self._call_once(tier, fix_p, role="format_retry", temp_override=0.0, verifier=verifier)
                calls.append(cdict)
                total_ct += int(cdict.get("ct", 0))
                total_pt += int(cdict.get("pt", 0))
                if ok is True:
                    best_txt, best_ok, best_detail = txt, ok, detail
                    break
                best_txt, best_ok, best_detail = txt, ok, detail

            # Independent critique + repair inside higher tiers
            if tier.critique and tier.max_repairs > 0 and (time.perf_counter() - t0 < wall_budget_s):
                crit_p = (
                    f"Task:\n{prompt}\n\nDraft solution:\n{best_txt}\n\n"
                    f"Verifier failure:\n{best_detail}\n\n"
                    "Identify the exact root cause in <=3 bullets, then provide the corrected complete solution."
                )
                txt, ok, detail, cdict = self._call_once(tier, crit_p, role="critique_repair", temp_override=0.0, verifier=verifier)
                calls.append(cdict)
                total_ct += int(cdict.get("ct", 0))
                total_pt += int(cdict.get("pt", 0))
                best_txt, best_ok, best_detail = txt, ok, detail
                if ok is True:
                    break

            if idx < end_idx:
                escalated = True
                cur_prompt = (
                    f"{prompt}\n\nPrevious attempt failed verification with: {best_detail}\n"
                    f"Fix the root cause cleanly. Previous snippet:\n{best_txt[:1200]}"
                )

        return AdaptiveV3Result(
            mode_requested=eff_mode,
            tiers_used=tiers_used,
            approx_tiers_used=approx_used,
            final_answer=best_txt,
            verified=best_ok,
            verify_detail=best_detail,
            total_ct=total_ct,
            total_pt=total_pt,
            total_wall_s=round(time.perf_counter() - t0, 3),
            escalated_on_error=escalated,
            calls=calls,
        )


def _self_test() -> None:
    assert classify_start_tier("click the OK button", HistoryContext(is_computer_use_click=True)) == "instant"
    assert classify_start_tier("Implement Tarjan SCC and Fenwick tree in Rust with O(n log n)") == "smart"
    assert classify_start_tier("Implement Tarjan SCC in Rust", HistoryContext(recent_failures=2)) == "xhigh"
    assert classify_start_tier("Implement Tarjan SCC in Rust", HistoryContext(recent_failures=1)) == "high"
    assert classify_start_tier("Write a Python LRU cache class") in ("medium", "smart")
    assert is_format_issue("bad json: Expecting value")
    assert not is_format_issue("AssertionError: got 5 expected 6")
    assert len(LADDER_V3) == 8 and len(TIERS_V3) == 8
    # Verify decoupled approximation axis
    assert TIERS_V3["fast"].approx_tier == "fast"
    assert TIERS_V3["smart"].loop_passes == 2 and TIERS_V3["smart"].approx_tier == "balanced"
    assert TIERS_V3["deep"].loop_passes == 2 and TIERS_V3["deep"].approx_tier == "pure"
    assert TIERS_V3["max"].loop_passes == 3 and TIERS_V3["max"].approx_tier == "pure"
    print("ADAPTIVE_ROUTER_V3_SELFTEST_OK")


if __name__ == "__main__":
    _self_test()
