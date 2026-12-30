#!/usr/bin/env python3
"""Final honest quality gate for FastlyPolyStrata v5 Monster configs on unseen_holdout_20 + RU/CJK/tools/refusals."""
from __future__ import annotations

import json
import sys
from pathlib import Path

WS = Path(r"c:\Users\Yrik2\Downloads\YMI\Fastlylocalai")
sys.path.insert(0, str(WS / "scratch"))
sys.path.insert(0, str(WS / "scratch" / "nemochonk_exp"))

import resource_coordinator as rc
from gpu_lock import GpuLock
import ab_quality_bias_v5 as qg


def main() -> int:
    rc.lower_own_priority()
    out_p = WS / "scratch" / "neon_mega_results" / "fastly_v5_quality_monster.json"
    log_dir = out_p.parent / "fastly_v5_qmonster_logs"
    arms = [
        ("t1_b16_dense_def4", dict(
            kv="nvfp4", window=8, vocab="cyrillic", conf_cut=True,
            cache_bias=1.60, loop_passes=0, dense_requant="q4_k", defer_rank=4,
        )),
        ("loop_t2_b16_densehead", dict(
            kv="nvfp4", window=8, vocab="cyrillic", conf_cut=True,
            cache_bias=1.60, loop_passes=2, dense_requant="q4_k+head", defer_rank=4,
        )),
        ("loop_t2_b035_dense", dict(
            kv="nvfp4", window=8, vocab="cyrillic", conf_cut=True,
            cache_bias=0.35, loop_passes=2, dense_requant="q4_k", defer_rank=-1,
        )),
    ]
    results = []
    with rc.HeavyTaskLock("fastly_v5_qmonster", min_ram_gib=4.0, wait_s=300), GpuLock("fastly_v5_qmonster", wait_s=300):
        for nm, kw in arms:
            res = qg.eval_arm(nm, kw, log_dir, reasoning="low")
            results.append(res)
            out_p.write_text(json.dumps({"results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"==> [{nm}] {res['score']} ({res['pct']}%) avg={res['avg_tps']} med={res['med_tps']} max={res['max_tps']} tool={res['tool_call_ok']} ref={res['false_refusals']} ru_cjk={res['ru_cjk_chars']}", flush=True)
    print(f"\nSaved: {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
