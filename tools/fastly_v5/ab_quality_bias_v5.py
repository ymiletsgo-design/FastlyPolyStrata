#!/usr/bin/env python3
"""Honest A/B quality & speed gate on unseen_holdout_20 + RU/CJK/refusals for FastlyPolyStrata v5.

Compares:
  1. clean (cache-bias=0.0, cyrillic, conf-cut auto, bf16snap, sw32)
  2. bias_035 (top-2 untouched, cache-bias=0.35 on tail k>=2, tail-renorm)
  3. bias_080 (top-2 untouched, cache-bias=0.80 on tail k>=2, tail-renorm)
  4. loop_t2 (Looped-Qwen4 v4 T=2 passes + clean routing)
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

WS = Path(r"c:\Users\Yrik2\Downloads\YMI\Fastlylocalai")
sys.path.insert(0, str(WS / "scratch"))
sys.path.insert(0, str(WS / "scratch" / "nemochonk_exp"))

import resource_coordinator as rc
from gpu_lock import GpuLock
import test_fastly_v5_e2e as e2e
import unseen_holdout_20 as uh20

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")


def eval_arm(name: str, srv_args: dict[str, Any], log_dir: Path, reasoning: str = "low") -> dict[str, Any]:
    print(f"\n=== Quality Gate: {name} ===", flush=True)
    proc, fh = e2e.start_v5_server(
        cache_name=f"qgate_{name}", clear_cache=True, no_vision=True,
        log_path=log_dir / f"{name}.log", **srv_args,
    )
    t0 = time.perf_counter()
    try:
        tasks = uh20.build_tasks()
        passed = 0
        by_cat: dict[str, list[bool]] = {}
        tps_vals: list[float] = []
        items = []
        for idx, t in enumerate(tasks, 1):
            r = e2e._chat_stream(
                [
                    {"role": "system", "content": "You are a precise software & systems engineer. Follow the requested output format strictly."},
                    {"role": "user", "content": t.prompt},
                ],
                max_tokens=2048,
                reasoning=reasoning,
            )
            ok, detail = t.verifier(r["content"])
            passed += int(ok)
            by_cat.setdefault(t.category, []).append(ok)
            if r["decode_tps"] > 0:
                tps_vals.append(r["decode_tps"])
            cjk = len(CJK_RE.findall(r["content"]))
            items.append({
                "id": t.id, "cat": t.category, "ok": ok, "detail": detail[:90],
                "ct": r["completion_tokens"], "tps": r["decode_tps"], "finish": r["finish"], "cjk": cjk,
            })
            print(f"  [{name:10s} {idx:02d}/20 {t.id:20s}] {'PASS' if ok else 'FAIL'} ({detail[:36]}) {r['decode_tps']:5.1f} tok/s", flush=True)

        # Quick RU + false-refusal check
        ref = e2e.run_tool_and_refusal_check()
        ru_cjk = sum(len(CJK_RE.findall(p["preview"])) for p in ref["probes"])
        return {
            "arm": name,
            "score": f"{passed}/{len(tasks)}",
            "passed": passed,
            "total": len(tasks),
            "pct": round(100.0 * passed / len(tasks), 1),
            "by_cat": {k: f"{sum(v)}/{len(v)}" for k, v in by_cat.items()},
            "avg_tps": round(statistics.mean(tps_vals), 2) if tps_vals else None,
            "med_tps": round(statistics.median(tps_vals), 2) if tps_vals else None,
            "max_tps": round(max(tps_vals), 2) if tps_vals else None,
            "tool_call_ok": ref["tool_call_ok"],
            "false_refusals": ref["false_refusals"],
            "ru_cjk_chars": ru_cjk,
            "wall_s": round(time.perf_counter() - t0, 1),
            "items": items,
        }
    finally:
        e2e.stop_v5_server(proc, fh)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--out", default=str(WS / "scratch" / "neon_mega_results" / "fastly_v5_quality_bias_ab.json"))
    args = ap.parse_args()

    rc.lower_own_priority()
    out_p = Path(args.out)
    log_dir = out_p.parent / "fastly_v5_qgate_logs"
    arms = [
        ("clean", dict(kv="nvfp4", window=8, vocab="cyrillic", conf_cut=True, cache_bias=0.0, loop_passes=0)),
        ("bias_035", dict(kv="nvfp4", window=8, vocab="cyrillic", conf_cut=True, cache_bias=0.35, loop_passes=0)),
        ("bias_080", dict(kv="nvfp4", window=8, vocab="cyrillic", conf_cut=True, cache_bias=0.80, loop_passes=0)),
        ("loop_t2", dict(kv="nvfp4", window=8, vocab="cyrillic", conf_cut=True, cache_bias=0.0, loop_passes=2)),
    ]
    if args.only:
        want = {x.strip() for x in args.only.split(",") if x.strip()}
        arms = [a for a in arms if a[0] in want]

    results = []
    with rc.HeavyTaskLock("fastly_v5_qgate", min_ram_gib=4.0, wait_s=300), GpuLock("fastly_v5_qgate", wait_s=300):
        for nm, kw in arms:
            res = eval_arm(nm, kw, log_dir, reasoning="low")
            results.append(res)
            out_p.write_text(json.dumps({"results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"==> [{nm}] {res['score']} ({res['pct']}%) avg={res['avg_tps']} med={res['med_tps']} max={res['max_tps']} tool={res['tool_call_ok']} ref={res['false_refusals']} ru_cjk={res['ru_cjk_chars']}", flush=True)
    print(f"\nSaved: {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
