#!/usr/bin/env python3
"""Sub-bisect `grp_win_io_fast` (80.2 tok/s decode, 395 tok/s prefill) + validate combined V6 stack!"""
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

FAST = ["--dflash2-conf-cut", "auto", "--cache-bias-from-rank", "2", "--cache-bias", "0.80", "--tail-renorm"]
PURE = ["--dflash2-conf-cut", "auto"]
SMART = ["--dflash2-conf-cut", "auto", "--dense-requant", "q4_k", "--cache-bias-from-rank", "2", "--cache-bias", "0.35", "--tail-renorm",
         "--loop-adapter", str(tu.LOOP_V4), "--loop-passes", "2"]

WIN_CORE = {
    "STRATA_POLY_CUDA_MOE_AGG": "1",
    "STRATA_POLY_CUDA_MOE_KQUANT_TC": "1",
    "STRATA_POLY_CUDA_AGG_RING_STAGE": "3",
    "STRATA_POLY_CUDA_AGG_RING_STAGE_CAP_MIB": "192",
    "STRATA_POLY_CUDA_AGG_WIN_OUTER": "18432",
    "STRATA_POLY_CUDA_AGG_EMBED_BCAST": "1",
    "STRATA_POLY_CUDA_AGG_DEFER_SAVE": "1",
    "STRATA_POLY_CUDA_GR_PLANES_MMA": "1",
    "STRATA_POLY_Q8P_WIDE_TC": "1",
    "STRATA_POLY_CUDA_GR_PREFILL_OPT": "1",
    "STRATA_POLY_GR_NORM_Q8_FUSED": "1",
    "STRATA_POLY_GR_Q8_DOWN_INJECT_PAIR": "1",
    "STRATA_POLY_QSA_GATHER_EPOCH_REUSE": "1",
    "STRATA_POLY_DENSE_TC_SKIP_OUTPUT_NOTE": "1",
    "STRATA_POLY_CUDA_CANON_WKEY": "1",
    "STRATA_POLY_HC_FP8_GR_OPT": "1",
    "STRATA_POLY_HC_FP8_UP_TC": "1",
    "STRATA_POLY_WIDE_FAST_N32": "1",
    "STRATA_POLY_WIDE_MMA_FAST": "1",
    "STRATA_POLY_CUDA_BF16_WIDE_GEMV": "1",
    "STRATA_POLY_CUDA_INDIRECT_GRAPH": "1",
    "STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH": "1",
    "STRATA_POLY_CUDA_DRAFT_GRAPH": "1",
    "STRATA_POLY_DRAFT_GRAPH": "1",
    "STRATA_POLY_GPU_TOPK": "1",
    "STRATA_POLY_FAST_TOPP": "1",
    "STRATA_POLY_DF2_FUSED_TOPK": "1",
    "STRATA_POLY_DF2_HEAD_MMA": "1",
    "STRATA_POLY_DF2_ATTN_TC": "1",
    "STRATA_POLY_DF2_GEMM_TC": "1",
    "STRATA_POLY_QSA_TOPK_V2": "1",
    "STRATA_POLY_QSA_SHARED_PFX": "1",
    "STRATA_POLY_DENSE_Q8_REQUANT": "1",
}

ARMS: list[tuple[str, list[str], dict[str, str]]] = [
    ("io_only_read_ahead0", FAST, {"STRATA_READ_AHEAD": "0"}),
    ("io_only_mirror0", FAST, {"STRATA_POLY_MIRROR": "0"}),
    ("io_only_cached_norm", FAST, {"STRATA_POLY_WIN_READ_CACHED_NORMAL": "1"}),
    ("io_only_ple_prefetch", FAST, {"STRATA_PLE_GLOBAL_PREFETCH": "1", "STRATA_POLY_PLE_WIN_STRIDE": "-1"}),
    ("v6_core_fast", FAST, WIN_CORE),
    ("v6_core_fast_pb05", FAST + ["--prefill-cache-bias", "0.5", "--prefill-cache-bias-max", "4096"], WIN_CORE),
    ("v6_core_fast_ra0", FAST, {**WIN_CORE, "STRATA_READ_AHEAD": "0"}),
    ("v6_core_fast_ple", FAST, {**WIN_CORE, "STRATA_PLE_GLOBAL_PREFETCH": "1", "STRATA_POLY_PLE_WIN_STRIDE": "-1"}),
    ("v6_core_pure", PURE, WIN_CORE),
    ("v6_core_smart", SMART, WIN_CORE),
]


def main() -> int:
    rc.lower_own_priority()
    out_p = WS / "scratch" / "neon_mega_results" / "v6_io_and_core.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    with rc.HeavyTaskLock("v6_io_core", min_ram_gib=4.0, wait_s=300), GpuLock("v6_io_core", wait_s=300):
        for nm, eargs, eenv in ARMS:
            print(f"\n=== IO/Core [{nm}] ===", flush=True)
            row: dict[str, Any] = {"arm": nm}
            try:
                proc, fh, load_s = tu.start_arm(tu.DEFAULT_BIN, nm, eargs, eenv, out_p.parent / f"ioc_{nm}.srv.log")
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
                        f"  [{nm:22s}] avg={row['avg_tps']:6.2f} med={row['med_tps']:6.2f} max={row['max_tps']:5.1f} "
                        f"| pf={row['prefill_tps']:6.1f} ({row['prefill_ttft_s']}s) | vram={row['ux'].get('vram_free_min_mib','-')}M ram={row['ux'].get('ram_free_min_gib','-')}G frz={row['ux'].get('freezes_gt_50ms','-')}",
                        flush=True,
                    )
                finally:
                    wd.stop()
                    e2e.stop_v5_server(proc, fh)
            except Exception as exc:
                row["status"] = "error"
                row["error"] = str(exc)[:220]
                print(f"  [{nm:22s}] ERROR: {row['error']}", flush=True)
            results.append(row)
            out_p.write_text(json.dumps({"results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
