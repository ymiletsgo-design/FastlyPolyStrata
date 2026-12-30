#!/usr/bin/env python3
"""Confirm the winning sm89-8g-wddm-32g stack (AB/BA) before patching cuda_hw_topo.hpp for V6!"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Any

WS = Path(r"c:\Users\Yrik2\Downloads\YMI\Fastlylocalai")
sys.path.insert(0, str(WS / "scratch"))
sys.path.insert(0, str(WS / "scratch" / "nemochonk_exp"))

import resource_coordinator as rc
from gpu_lock import GpuLock
import bench_vs_strata as bvs
import test_fastly_v5_e2e as e2e
import bench_v6_sm89_tier_unlock as tu
import bench_v6_io_sub as ios

WIN_LEAN = {
    "STRATA_POLY_WIN_READ_CACHED_NORMAL": "1",
    "STRATA_PLE_GLOBAL_PREFETCH": "1",
    "STRATA_POLY_PLE_WIN_STRIDE": "-1",
}
WIN_FULL = {
    **ios.WIN_CORE,
    **WIN_LEAN,
}
WIN_FULL_NO_AGG = {
    k: v for k, v in WIN_FULL.items()
    if not k.startswith("STRATA_POLY_CUDA_AGG_") and k not in ("STRATA_POLY_CUDA_MOE_AGG", "STRATA_POLY_CUDA_MOE_KQUANT_TC")
}

ARMS: list[tuple[str, list[str], dict[str, str]]] = [
    ("v5_base_fast_a", ios.FAST, {}),
    ("lean_fast", ios.FAST, WIN_LEAN),
    ("full_no_agg_fast", ios.FAST, WIN_FULL_NO_AGG),
    ("full_fast", ios.FAST, WIN_FULL),
    ("full_fast_pb05", ios.FAST + ["--prefill-cache-bias", "0.5", "--prefill-cache-bias-max", "4096"], WIN_FULL),
    ("lean_fast_pb05", ios.FAST + ["--prefill-cache-bias", "0.5", "--prefill-cache-bias-max", "4096"], WIN_LEAN),
    ("v5_base_fast_b", ios.FAST, {}),
    ("v5_base_pure", ios.PURE, {}),
    ("full_pure", ios.PURE, WIN_FULL),
    ("v5_base_smart", ios.SMART, {}),
    ("full_smart", ios.SMART, WIN_FULL),
]


def main() -> int:
    rc.lower_own_priority()
    out_p = WS / "scratch" / "neon_mega_results" / "v6_winner_confirm.json"
    results: list[dict[str, Any]] = []
    with rc.HeavyTaskLock("v6_win_confirm", min_ram_gib=4.0, wait_s=300), GpuLock("v6_win_confirm", wait_s=300):
        for nm, eargs, eenv in ARMS:
            print(f"\n=== Confirm [{nm}] ===", flush=True)
            row: dict[str, Any] = {"arm": nm}
            try:
                proc, fh, load_s = tu.start_arm(tu.DEFAULT_BIN, nm, eargs, eenv, out_p.parent / f"conf_{nm}.srv.log")
                wd = rc.RamWatchdog(proc, crit_ram_gib=1.2, crit_commit_gib=1.5).start()
                probe = bvs.UxProbe(proc.pid)
                probe.start()
                try:
                    e2e._chat_stream([{"role": "user", "content": "Reply OK"}], max_tokens=16, reasoning="none")
                    ps = []
                    for pid, prompt in tu.PROMPTS:
                        r = e2e._chat_stream([{"role": "user", "content": prompt}], max_tokens=512, reasoning="none", temperature=0.0)
                        ps.append({"id": pid, "tps": r["decode_tps"], "ttft_s": r["ttft_s"]})
                    rp = e2e._chat_stream([{"role": "user", "content": tu.PREFILL_4K_PROMPT}], max_tokens=128, reasoning="none", temperature=0.0)
                    tps = [x["tps"] for x in ps if x["tps"] > 0]
                    row.update({
                        "status": "ok", "load_s": load_s,
                        "avg_tps": round(statistics.mean(tps), 2),
                        "med_tps": round(statistics.median(tps), 2),
                        "max_tps": round(max(tps), 2),
                        "prefill_tps": round(rp["prompt_tokens"] / max(rp["ttft_s"], 0.05), 1),
                        "prefill_ttft_s": rp["ttft_s"],
                        "prompts": ps,
                        "ux": probe.summary(),
                    })
                    print(
                        f"  [{nm:20s}] avg={row['avg_tps']:6.2f} med={row['med_tps']:6.2f} max={row['max_tps']:5.1f} "
                        f"| pf={row['prefill_tps']:6.1f} ({row['prefill_ttft_s']}s) | vram={row['ux'].get('vram_free_min_mib','-')}M ram={row['ux'].get('ram_free_min_gib','-')}G frz={row['ux'].get('freezes_gt_50ms','-')}",
                        flush=True,
                    )
                finally:
                    wd.stop()
                    e2e.stop_v5_server(proc, fh)
            except Exception as exc:
                row["status"] = "error"
                row["error"] = str(exc)[:220]
                print(f"  [{nm:20s}] ERROR: {row['error']}", flush=True)
            results.append(row)
            out_p.write_text(json.dumps({"results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
