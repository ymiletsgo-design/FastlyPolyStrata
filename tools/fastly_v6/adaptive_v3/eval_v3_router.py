#!/usr/bin/env python3
"""Evaluate Adaptive Recursive Thinking V3 across all 9 modes (instant..max + auto).

Uses hard deterministic unseen problems from sealed_eval_120 (zero tuning!),
comparing accuracy, token cost, wall time, and escalation behavior.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

WS = Path(r"c:\Users\Yrik2\Downloads\YMI\Fastlylocalai")
sys.path.insert(0, str(WS / "scratch"))
sys.path.insert(0, str(WS / "scratch" / "nemochonk_exp"))
sys.path.insert(0, str(WS / "scratch" / "adaptive_thinking"))
sys.path.insert(0, str(WS / "scratch" / "v6_adaptive_thinking"))

import resource_coordinator as rc
from gpu_lock import GpuLock
import sealed_eval_120 as se
import run_sealed_120_and_ablations as rs
import test_fastly_v5_e2e as e2e
from adaptive_router import ModelProfile, OpenAICompatibleProvider
from adaptive_router_v3 import AdaptiveRecursiveThinkerV3, HistoryContext

PORT = 18399
LOOP_V4 = WS / "scratch" / "models" / "looped_qwen4_v4_t3"


def pick_eval_slice() -> list[se.SealedTask]:
    tasks = se.build_tasks()
    # Pick 1 hard task per coding/reasoning/math/bugfix/algo category (10 tasks)
    picked = []
    seen = set()
    for t in tasks:
        if t.difficulty >= 2 and t.category not in seen and t.category in ("rust", "python", "cpp", "bugfix", "algorithms", "math", "architecture", "russian", "planning"):
            picked.append(t)
            seen.add(t.category)
    return picked[:9]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="instant,fast,medium,smart,high,xhigh,deep,max,auto")
    ap.add_argument("--out", default=str(WS / "scratch" / "neon_mega_results" / "v6_adaptive_v3.json"))
    args = ap.parse_args()

    rc.lower_own_priority()
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tasks = pick_eval_slice()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    # Run with Looped-Qwen4 v4 T=3-capable server so instant..max (T=1/2/3) all execute natively
    extra = ["--dflash2-conf-cut", "auto", "--loop-adapter", str(LOOP_V4), "--loop-passes", "2"]
    results: list[dict[str, Any]] = []

    with rc.HeavyTaskLock("v6_adaptive_v3", min_ram_gib=4.0, wait_s=300), GpuLock("v6_adaptive_v3", wait_s=300):
        proc, fh = rs.start_custom_v5("adaptive_v3", extra, {}, out_p.parent / "v6_adaptive_v3.srv.log")
        wd = rc.RamWatchdog(proc, crit_ram_gib=1.2, crit_commit_gib=1.5).start()
        try:
            prof = ModelProfile(
                id="agent-venus-35ba3b-heretic-max",
                base_url=f"http://127.0.0.1:{PORT}/v1",
                model="agent-venus-35ba3b-heretic-max",
                supports_reasoning_effort=True,
                supports_thinking_budget=True,
                supports_loop_passes=True,
                max_loop_passes=3,
                supports_vision=True,
            )
            prov = OpenAICompatibleProvider(prof)
            thinker = AdaptiveRecursiveThinkerV3(prov, default_mode="auto")

            for mode in modes:
                passed = 0
                tot_ct = 0
                tot_s = 0.0
                items = []
                for t in tasks:
                    res = thinker.solve(
                        t.prompt,
                        mode=mode,  # type: ignore[arg-type]
                        verifier=(None if t.expects_tool else t.verifier),
                        history=HistoryContext(requires_strict_verification=(t.difficulty >= 3)),
                        max_auto_tier=("max" if mode == "auto" else "deep"),
                        wall_budget_s=90.0,
                    )
                    ok = bool(res.verified)
                    passed += int(ok)
                    tot_ct += res.total_ct
                    tot_s += res.total_wall_s
                    items.append({
                        "id": t.id, "ok": ok, "ct": res.total_ct, "wall_s": res.total_wall_s,
                        "tiers": res.tiers_used, "approx": res.approx_tiers_used, "escalated": res.escalated_on_error,
                    })
                row = {
                    "mode": mode,
                    "score": f"{passed}/{len(tasks)}",
                    "pct": round(100.0 * passed / max(1, len(tasks)), 1),
                    "total_ct": tot_ct,
                    "avg_ct": round(tot_ct / max(1, len(tasks)), 1),
                    "total_wall_s": round(tot_s, 2),
                    "items": items,
                }
                results.append(row)
                print(f"  [mode={mode:7s}] {row['score']} ({row['pct']:5.1f}%) | avg_ct={row['avg_ct']:6.1f} | wall={row['total_wall_s']:5.1f}s", flush=True)
                out_p.write_text(json.dumps({"results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
        finally:
            wd.stop()
            e2e.stop_v5_server(proc, fh)
    print(f"\nSaved: {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
