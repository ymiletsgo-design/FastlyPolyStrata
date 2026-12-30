#!/usr/bin/env python3
"""Surgical group bisection of CUDA/WDDM env switches on RTX 4060 Ti 8 GB (sm_89).

v6_sm89_tier_unlock.json showed:
  - sm89_16g / sm120_extra full bundles CRUSHED prefill (659 -> 399..474 tok/s) and hurt fast decode!
  - sm89_df2_qsa_pure GAINED +9.8% avg / +16.1% med decode AND +412 MiB free VRAM!

This script isolates each switch group cleanly on top of V5 baseline (both `fast` and `pure`)
to keep ONLY genuine wins and pinpoint the exact prefill regression culprit!
"""
from __future__ import annotations

import argparse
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

FAST_ARGS = ["--dflash2-conf-cut", "auto", "--cache-bias-from-rank", "2", "--cache-bias", "0.80", "--tail-renorm"]
PURE_ARGS = ["--dflash2-conf-cut", "auto"]

GROUPS: dict[str, tuple[list[str], dict[str, str]]] = {
    "base_fast": (FAST_ARGS, {}),
    "grp_df2_qsa_fast": (FAST_ARGS, {
        "STRATA_POLY_DF2_FUSED_TOPK": "1",
        "STRATA_POLY_DF2_HEAD_MMA": "1",
        "STRATA_POLY_DF2_ATTN_TC": "1",
        "STRATA_POLY_DF2_GEMM_TC": "1",
        "STRATA_POLY_QSA_TOPK_V2": "1",
        "STRATA_POLY_QSA_SHARED_PFX": "1",
    }),
    "grp_wide_graphs_fast": (FAST_ARGS, {
        "STRATA_POLY_WIDE_FAST_N32": "1",
        "STRATA_POLY_WIDE_MMA_FAST": "1",
        "STRATA_POLY_CUDA_BF16_WIDE_GEMV": "1",
        "STRATA_POLY_CUDA_INDIRECT_GRAPH": "1",
        "STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH": "1",
        "STRATA_POLY_CUDA_DRAFT_GRAPH": "1",
        "STRATA_POLY_DRAFT_GRAPH": "1",
        "STRATA_POLY_GPU_TOPK": "1",
        "STRATA_POLY_FAST_TOPP": "1",
    }),
    "grp_vmm_mem_fast": (FAST_ARGS, {
        "STRATA_POLY_VMM_BIG_POOL": "1",
        "STRATA_POLY_CUDA_VMM_INPLACE_RESIZE": "1",
        "STRATA_POLY_DEMOTE_RECLAIM": "1",
        "STRATA_POLY_STAGE_LEND_DECODE": "1",
        "STRATA_POLY_STAGE_REST_COALESCE": "1",
        "STRATA_POLY_HOST_RAM_GUARD_OPT": "1",
        "STRATA_POLY_LAZY_KV_COMPACT": "1",
        "STRATA_POLY_BELL_SPIN_BACKOFF": "1",
        "STRATA_POLY_BELL_PREARM": "1",
    }),
    "grp_gr_fp8_fast": (FAST_ARGS, {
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
    }),
    "grp_moe_agg_fast": (FAST_ARGS, {
        "STRATA_POLY_CUDA_MOE_AGG": "1",
        "STRATA_POLY_CUDA_MOE_KQUANT_TC": "1",
        "STRATA_POLY_CUDA_AGG_RING_STAGE": "3",
        "STRATA_POLY_CUDA_AGG_RING_STAGE_CAP_MIB": "192",
        "STRATA_POLY_CUDA_AGG_WIN_OUTER": "18432",
        "STRATA_POLY_CUDA_AGG_EMBED_BCAST": "1",
        "STRATA_POLY_CUDA_AGG_DEFER_SAVE": "1",
    }),
    "grp_win_io_fast": (FAST_ARGS, {
        "STRATA_READ_AHEAD": "0",
        "STRATA_POLY_WIN_READ_CACHED_NORMAL": "1",
        "STRATA_POLY_MIRROR": "0",
        "STRATA_PLE_GLOBAL_PREFETCH": "1",
        "STRATA_POLY_PLE_WIN_STRIDE": "-1",
    }),
    "grp_dense_q8_fast": (FAST_ARGS, {
        "STRATA_POLY_DENSE_Q8_REQUANT": "1",
    }),
    "grp_prefill_bias05": (FAST_ARGS + ["--prefill-cache-bias", "0.5", "--prefill-cache-bias-max", "4096"], {}),
    "grp_prefill_bias10": (FAST_ARGS + ["--prefill-cache-bias", "1.0", "--prefill-cache-bias-max", "4096"], {}),
    "grp_cons025_fast": (FAST_ARGS + ["--consensus-bias", "0.25"], {}),
    "grp_base_fast_b": (FAST_ARGS, {}),
    # Pair with pure (zero-bias) winners check
    "base_pure": (PURE_ARGS, {}),
    "grp_df2_qsa_pure": (PURE_ARGS, {
        "STRATA_POLY_DF2_FUSED_TOPK": "1",
        "STRATA_POLY_DF2_HEAD_MMA": "1",
        "STRATA_POLY_DF2_ATTN_TC": "1",
        "STRATA_POLY_DF2_GEMM_TC": "1",
        "STRATA_POLY_QSA_TOPK_V2": "1",
        "STRATA_POLY_QSA_SHARED_PFX": "1",
    }),
    "grp_vmm_mem_pure": (PURE_ARGS, {
        "STRATA_POLY_VMM_BIG_POOL": "1",
        "STRATA_POLY_CUDA_VMM_INPLACE_RESIZE": "1",
        "STRATA_POLY_HOST_RAM_GUARD_OPT": "1",
        "STRATA_POLY_LAZY_KV_COMPACT": "1",
        "STRATA_POLY_BELL_SPIN_BACKOFF": "1",
    }),
    "grp_wide_graphs_pure": (PURE_ARGS, {
        "STRATA_POLY_WIDE_FAST_N32": "1",
        "STRATA_POLY_WIDE_MMA_FAST": "1",
        "STRATA_POLY_CUDA_BF16_WIDE_GEMV": "1",
        "STRATA_POLY_CUDA_INDIRECT_GRAPH": "1",
        "STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH": "1",
        "STRATA_POLY_CUDA_DRAFT_GRAPH": "1",
        "STRATA_POLY_DRAFT_GRAPH": "1",
        "STRATA_POLY_GPU_TOPK": "1",
        "STRATA_POLY_FAST_TOPP": "1",
    }),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=str(tu.DEFAULT_BIN))
    ap.add_argument("--arms", default=",".join(GROUPS.keys()))
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--out", default=str(WS / "scratch" / "neon_mega_results" / "v6_sm89_bisect.json"))
    args = ap.parse_args()

    rc.lower_own_priority()
    exe = Path(args.bin)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    want = [x.strip() for x in args.arms.split(",") if x.strip()]
    results: list[dict[str, Any]] = []

    with rc.HeavyTaskLock("v6_sm89_bisect", min_ram_gib=4.0, wait_s=300), GpuLock("v6_sm89_bisect", wait_s=300):
        for nm in want:
            extra_args, extra_env = GROUPS[nm]
            row: dict[str, Any] = {"arm": nm}
            print(f"\n=== Bisect [{nm}] ===", flush=True)
            try:
                proc, fh, load_s = tu.start_arm(exe, nm, extra_args, extra_env, out_p.parent / f"bisect_{nm}.srv.log")
                wd = rc.RamWatchdog(proc, crit_ram_gib=1.2, crit_commit_gib=1.5).start()
                probe = bvs.UxProbe(proc.pid)
                probe.start()
                try:
                    e2e._chat_stream([{"role": "user", "content": "Reply OK"}], max_tokens=16, reasoning="none")
                    p_rows = []
                    for pid, prompt in tu.PROMPTS:
                        r = e2e._chat_stream([{"role": "user", "content": prompt}], max_tokens=args.max_tokens, reasoning="none", temperature=0.0)
                        p_rows.append({"id": pid, "tps": r["decode_tps"], "ttft_s": r["ttft_s"]})
                    rp = e2e._chat_stream([{"role": "user", "content": tu.PREFILL_4K_PROMPT}], max_tokens=128, reasoning="none", temperature=0.0)
                    tps = [x["tps"] for x in p_rows if x["tps"] > 0]
                    row.update({
                        "status": "ok", "load_s": load_s,
                        "avg_tps": round(statistics.mean(tps), 2) if tps else 0.0,
                        "med_tps": round(statistics.median(tps), 2) if tps else 0.0,
                        "max_tps": round(max(tps), 2) if tps else 0.0,
                        "prefill_tps": round(rp["prompt_tokens"] / max(rp["ttft_s"], 0.05), 1),
                        "prefill_ttft_s": rp["ttft_s"],
                        "prompts": p_rows,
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
