#!/usr/bin/env python3
"""AB/BA Benchmark: Unlock hidden sm89-8g-wddm-32g CUDA/WDDM tier flags in FastlyPolyStrata.

Discovery (cuda_hw_topo.hpp:635-1072):
  RTX 4060 Ti 8 GB (sm_89, 34 SMs, win-wddm, 31.6 GiB RAM) falls back to `profile=baseline`,
  leaving ~35+ ALREADY-COMPILED lossless CUDA/WDDM optimizations OFF!

Strictly sequential under HeavyTaskLock + GpuLock (BelowNormal, RamWatchdog).
Tests zero-routing-change Pure (bias=0) first, plus Fast (bias=0.80) and Smart (T=2) on winners.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

WS = Path(r"c:\Users\Yrik2\Downloads\YMI\Fastlylocalai")
sys.path.insert(0, str(WS / "scratch"))
sys.path.insert(0, str(WS / "scratch" / "nemochonk_exp"))

import resource_coordinator as rc
from gpu_lock import GpuLock
import bench_vs_strata as bvs
import test_fastly_v5_e2e as e2e

PORT = 18399
V5_TERM = WS / "scratch" / "fastly_polystrata_v5" / "terminal"
V5_SERVER = V5_TERM / "serve" / "server.py"
DEFAULT_BIN = WS / "scratch" / "fastly_polystrata_v5" / "bin" / "strata-poly.exe"
MODEL = WS / "scratch" / "models" / "agent_venus_heretic_max" / "Agent-Venus-35BA3B-Heretic-max-Q4_K_M.gguf"
TOK_DIR = WS / "scratch" / "models" / "agent_venus_heretic_max" / "tokenizer"
PROF = WS / "scratch" / "fastly_polystrata_v5" / "bin" / "qwen4exp-40x256.prof"
DFLASH2 = WS / "scratch" / "models" / "dflash2_qwen4"
LOOP_V4 = WS / "scratch" / "models" / "looped_qwen4_v4_t3"
VOCAB_CYR = V5_TERM / "data" / "draft_vocab_cyrillic.bin"
CUDA_BIN = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\x64"
BELOW_NORMAL = 0x00004000

PROMPTS = [
    ("py_alg", "Write a clean, complete Python implementation of Tarjan's strongly connected components algorithm with iterative DFS, docstrings, type hints, and a 5-case self-test block."),
    ("rs_sys", "Напиши на Rust потокобезопасный ограниченный кольцевой буфер RingBuf<T> с методами push, pop, len, capacity и набором модульных тестов."),
    ("ru_arch", "Объясни по шагам, как спроектировать подсистему горячего кэша KV на NVMe SSD с приоритетом отзывов Windows: архитектура очередей, выравнивание страниц, обработка сбоев и защита от перезаписи."),
    ("json_plan", "Generate a detailed JSON execution plan (array of 12 steps) to migrate a C++20 inference engine from single-stream polling to async overlapped DMA with rollback safety, verification metrics, and latency budgets."),
]

PREFILL_4K_PROMPT = (
    "".join(f"rec_{i:04d}: module=moe_router layer={i%40} hit_rate={(i*17)%100}% lat_us={80+(i*13)%320} pcie_mb={12+(i*7)%90}\n" for i in range(180))
    + "\nSummarize the highest-latency layer pattern in 3 concise Russian bullet points."
)

# Exact bundle mirroring cuda_hw_topo.hpp:1031-1072 (sm89-16g-wddm-32g)
SM89_16G_ENV = {
    "STRATA_READ_AHEAD": "0",
    "STRATA_POLY_VMM_BIG_POOL": "1",
    "STRATA_POLY_BELL_SPIN_BACKOFF": "1",
    "STRATA_POLY_FAST_TOPP": "1",
    "STRATA_POLY_LAZY_KV_COMPACT": "1",
    "STRATA_POLY_CUDA_CANON_WKEY": "1",
    "STRATA_POLY_GPU_TOPK": "1",
    "STRATA_POLY_CUDA_DRAFT_GRAPH": "1",
    "STRATA_POLY_DRAFT_GRAPH": "1",
    "STRATA_POLY_CUDA_GR_PLANES_MMA": "1",
    "STRATA_POLY_Q8P_WIDE_TC": "1",
    "STRATA_POLY_CUDA_GR_PREFILL_OPT": "1",
    "STRATA_POLY_DENSE_Q8_REQUANT": "1",
    "STRATA_POLY_DENSE_TC_SKIP_OUTPUT_NOTE": "1",
    "STRATA_POLY_GR_NORM_Q8_FUSED": "1",
    "STRATA_POLY_GR_Q8_DOWN_INJECT_PAIR": "1",
    "STRATA_POLY_QSA_GATHER_EPOCH_REUSE": "1",
    "STRATA_POLY_STAGE_REST_COALESCE": "1",
    "STRATA_POLY_HOST_RAM_GUARD_OPT": "1",
    "STRATA_POLY_CUDA_VMM_INPLACE_RESIZE": "1",
    "STRATA_POLY_WIN_READ_CACHED_NORMAL": "1",
    "STRATA_POLY_CUDA_MOE_AGG": "1",
    "STRATA_POLY_CUDA_MOE_KQUANT_TC": "1",
    "STRATA_POLY_CUDA_AGG_RING_STAGE": "3",
    "STRATA_POLY_CUDA_AGG_RING_STAGE_CAP_MIB": "192",
    "STRATA_POLY_CUDA_AGG_WIN_OUTER": "18432",
    "STRATA_POLY_CUDA_AGG_EMBED_BCAST": "1",
    "STRATA_POLY_CUDA_AGG_DEFER_SAVE": "1",
    "STRATA_POLY_BCO_COLD_PREFIX_SPLIT": "1",
    "STRATA_POLY_CUDA_AGG_BCO": "1",
    "STRATA_POLY_BCO_MULTI_WAVE": "1",
}

# Additional sm120-8g-wddm-32g lossless switches (excluding TMA/bulk_pin for separate test)
SM120_EXTRA_ENV = {
    **SM89_16G_ENV,
    "STRATA_POLY_MIRROR": "0",
    "STRATA_DRAFT_CACHE_BOOST": "2.0",
    "STRATA_POLY_WIDE_FAST_N32": "1",
    "STRATA_POLY_IDX_POOL_FP16": "1",
    "STRATA_POLY_IDX_POOL_FP16_TC": "1",
    "STRATA_POLY_DEMOTE_RECLAIM": "1",
    "STRATA_POLY_STAGE_LEND_DECODE": "1",
    "STRATA_POLY_BELL_PREARM": "1",
    "STRATA_POLY_QSA_PAIR_NVFP4": "1",
    "STRATA_POLY_QSA_PAIR_Q8": "1",
    "STRATA_POLY_HC_FP8_GR_OPT": "1",
    "STRATA_POLY_HC_FP8_UP_TC": "1",
    "STRATA_POLY_NVFP4_SWIGLU_FUSE": "1",
    "STRATA_POLY_NVFP4_DOWN_SCATTER": "1",
    "STRATA_POLY_CUDA_AGG_ASYNC_STAGE": "1",
    "STRATA_POLY_CUDA_AGG_ASYNC_OVERLAP": "1",
    "STRATA_POLY_CPU_IQ3_FAST_VBMI": "1",
    "STRATA_POLY_CPU_NVFP4_AVX512": "1",
    "STRATA_PLE_GLOBAL_PREFETCH": "1",
    "STRATA_POLY_PLE_WIN_STRIDE": "-1",
}

ARMS: dict[str, tuple[list[str], dict[str, str]]] = {
    "v5_base_pure": (["--dflash2-conf-cut", "auto"], {}),
    "sm89_16g_pure": (["--dflash2-conf-cut", "auto"], SM89_16G_ENV),
    "sm120_extra_pure": (["--dflash2-conf-cut", "auto"], SM120_EXTRA_ENV),
    "sm120_bulkpin_pure": (["--dflash2-conf-cut", "auto"], {
        **SM120_EXTRA_ENV,
        "STRATA_POLY_BULK_PIN_MIRROR": "1",
        "STRATA_POLY_BULK_PIN_CAP_MIB": "3072",
    }),
    "sm89_df2_qsa_pure": (["--dflash2-conf-cut", "auto"], {
        **SM89_16G_ENV,
        "STRATA_POLY_DF2_FUSED_TOPK": "1",
        "STRATA_POLY_DF2_HEAD_MMA": "1",
        "STRATA_POLY_DF2_ATTN_TC": "1",
        "STRATA_POLY_DF2_GEMM_TC": "1",
        "STRATA_POLY_QSA_TOPK_V2": "1",
        "STRATA_POLY_QSA_SHARED_PFX": "1",
        "STRATA_POLY_WIDE_FAST_N32": "1",
        "STRATA_POLY_WIDE_MMA_FAST": "1",
        "STRATA_POLY_CUDA_INDIRECT_GRAPH": "1",
        "STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH": "1",
        "STRATA_POLY_CUDA_BF16_WIDE_GEMV": "1",
    }),
    "sm120_extra_fast": (["--dflash2-conf-cut", "auto", "--cache-bias-from-rank", "2", "--cache-bias", "0.80", "--tail-renorm"], SM120_EXTRA_ENV),
    "sm89_16g_fast": (["--dflash2-conf-cut", "auto", "--cache-bias-from-rank", "2", "--cache-bias", "0.80", "--tail-renorm"], SM89_16G_ENV),
    "v5_base_fast": (["--dflash2-conf-cut", "auto", "--cache-bias-from-rank", "2", "--cache-bias", "0.80", "--tail-renorm"], {}),
    "sm120_fast_cons025": (["--dflash2-conf-cut", "auto", "--cache-bias-from-rank", "2", "--cache-bias", "0.80", "--consensus-bias", "0.25", "--tail-renorm"], SM120_EXTRA_ENV),
    "sm120_fast_prefill05": (["--dflash2-conf-cut", "auto", "--cache-bias-from-rank", "2", "--cache-bias", "0.80", "--tail-renorm", "--prefill-cache-bias", "0.5", "--prefill-cache-bias-max", "4096"], SM120_EXTRA_ENV),
    "sm120_extra_smart": (["--dflash2-conf-cut", "auto", "--dense-requant", "q4_k", "--cache-bias-from-rank", "2", "--cache-bias", "0.35", "--tail-renorm", "--loop-adapter", str(LOOP_V4), "--loop-passes", "2"], SM120_EXTRA_ENV),
    "sm89_16g_smart": (["--dflash2-conf-cut", "auto", "--dense-requant", "q4_k", "--cache-bias-from-rank", "2", "--cache-bias", "0.35", "--tail-renorm", "--loop-adapter", str(LOOP_V4), "--loop-passes", "2"], SM89_16G_ENV),
    "v5_base_smart": (["--dflash2-conf-cut", "auto", "--dense-requant", "q4_k", "--cache-bias-from-rank", "2", "--cache-bias", "0.35", "--tail-renorm", "--loop-adapter", str(LOOP_V4), "--loop-passes", "2"], {}),
}


def start_arm(exe: Path, name: str, extra_args: list[str], extra_env: dict[str, str], log_path: Path) -> tuple[subprocess.Popen, Any, float]:
    cache_root = WS / "scratch" / "ssd_kv_cache_v6_tier" / name
    conv, pins, shared = cache_root / "conv", cache_root / "pins", cache_root / "shared"
    for d in (conv, pins, shared):
        d.mkdir(parents=True, exist_ok=True)
    args = [
        "--model", str(MODEL), "--max-context", "32768", "--threads", "6",
        "--prompt-batch", "2048", "--vram-reserve-mib", "512", "--vram-pool",
        "--ple-direct", "--kv", "nvfp4", "--hc-fp8", "--window", "8",
        "--snap-dtype", "bf16", "--expert-swaps", "32",
        "--expert-profile", str(PROF),
        "--dflash2", str(DFLASH2), "--draft-head-q4", "--draft-screen",
        "--draft-vocab-file", str(VOCAB_CYR),
        "--conversation-cache-mib", "64",
        "--conversation-cache-disk-dir", str(conv),
        "--conversation-cache-disk-mib", "1024",
        "--conversation-cache-disk-queue-mib", "128",
        "--conversation-cache-disk-min-tokens", "512",
    ] + extra_args
    env_map = {"FASTLY_GOVERNOR": "auto", "STRATA_SLO_LOG": "0"}
    env_map.update(extra_env)
    cfg = {
        "exe": str(exe), "args": args, "cwd": str(V5_TERM), "tokenizer": str(TOK_DIR),
        "model_name": "agent-venus-35ba3b-heretic-max",
        "log": str(WS / "scratch" / "v6_tier_engine.log"),
        "lib_dirs": [CUDA_BIN], "host": "127.0.0.1", "port": PORT,
        "open_browser": False, "tool_call_recovery": True, "radix_prefix": False,
        "pin_dir": str(pins), "pin_cache_mib": 32,
        "shared_prefix_dir": str(shared), "shared_prefix_mib": 64,
        "env": env_map,
    }
    cfg_p = WS / "scratch" / "v6_tier_cfg.json"
    cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(V5_TERM)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = log_path.open("w", encoding="utf-8", errors="replace")
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [sys.executable, str(V5_SERVER), "--engine", "strata", "--config", str(cfg_p), "--host", "127.0.0.1", "--port", str(PORT)],
        stdout=fh, stderr=subprocess.STDOUT, env=env,
        creationflags=BELOW_NORMAL | getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    deadline = time.time() + 180.0
    while time.time() < deadline:
        if proc.poll() is not None:
            fh.close()
            raise RuntimeError(f"arm {name} exited rc={proc.returncode}: {log_path.read_text(encoding='utf-8', errors='replace')[-700:]}")
        try:
            code, body = e2e._http_get(f"http://127.0.0.1:{PORT}/health", timeout=2.0)
            if code == 200 and ("ok" in body.lower() or "ready" in body.lower()):
                return proc, fh, round(time.perf_counter() - t0, 2)
        except Exception:
            pass
        time.sleep(1.0)
    proc.terminate()
    fh.close()
    raise TimeoutError(f"arm {name} start timeout")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=str(DEFAULT_BIN))
    ap.add_argument("--arms", default="v5_base_pure,sm89_16g_pure,sm120_extra_pure,sm120_bulkpin_pure,sm89_df2_qsa_pure,v5_base_fast,sm89_16g_fast,sm120_extra_fast,sm120_fast_cons025,sm120_fast_prefill05,v5_base_smart,sm89_16g_smart,sm120_extra_smart")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--out", default=str(WS / "scratch" / "neon_mega_results" / "v6_sm89_tier_unlock.json"))
    args = ap.parse_args()

    rc.lower_own_priority()
    exe = Path(args.bin)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    want = [x.strip() for x in args.arms.split(",") if x.strip()]
    results: list[dict[str, Any]] = []
    ref_prefixes: dict[str, str] = {}

    with rc.HeavyTaskLock("v6_sm89_tier", min_ram_gib=4.0, wait_s=300), GpuLock("v6_sm89_tier", wait_s=300):
        for nm in want:
            if nm not in ARMS:
                print(f"Unknown arm: {nm}", flush=True)
                continue
            extra_args, extra_env = ARMS[nm]
            print(f"\n=== Tier Arm [{nm}] ===", flush=True)
            row: dict[str, Any] = {"arm": nm}
            try:
                proc, fh, load_s = start_arm(exe, nm, extra_args, extra_env, out_p.parent / f"tier_{nm}.srv.log")
                wd = rc.RamWatchdog(proc, crit_ram_gib=1.2, crit_commit_gib=1.5).start()
                probe = bvs.UxProbe(proc.pid)
                probe.start()
                try:
                    # Warmup call (excluded from speed stats)
                    e2e._chat_stream([{"role": "user", "content": "Reply OK"}], max_tokens=16, reasoning="none")
                    p_rows = []
                    for pid, prompt in PROMPTS:
                        r = e2e._chat_stream(
                            [{"role": "user", "content": prompt}],
                            max_tokens=args.max_tokens, reasoning="none", temperature=0.0,
                        )
                        pfx = (r["content"] or "")[:120]
                        if nm == "v5_base_pure":
                            ref_prefixes[pid] = pfx
                        same = (pfx == ref_prefixes.get(pid)) if nm.endswith("_pure") and pid in ref_prefixes else None
                        p_rows.append({"id": pid, "tps": r["decode_tps"], "ttft_s": r["ttft_s"], "ct": r["completion_tokens"], "match_ref": same})
                    rp = e2e._chat_stream([{"role": "user", "content": PREFILL_4K_PROMPT}], max_tokens=128, reasoning="none", temperature=0.0)
                    tps_vals = [x["tps"] for x in p_rows if x["tps"] > 0]
                    row.update({
                        "status": "ok",
                        "load_s": load_s,
                        "avg_tps": round(statistics.mean(tps_vals), 2) if tps_vals else 0.0,
                        "med_tps": round(statistics.median(tps_vals), 2) if tps_vals else 0.0,
                        "max_tps": round(max(tps_vals), 2) if tps_vals else 0.0,
                        "prefill_pt": rp["prompt_tokens"],
                        "prefill_ttft_s": rp["ttft_s"],
                        "prefill_tps": round(rp["prompt_tokens"] / max(rp["ttft_s"], 0.05), 1),
                        "prompts": p_rows,
                        "ux": probe.summary(),
                    })
                    print(
                        f"  [{nm:22s}] load={load_s:4.1f}s | avg={row['avg_tps']:6.2f} med={row['med_tps']:6.2f} max={row['max_tps']:5.1f} tok/s "
                        f"| prefill={row['prefill_tps']:6.1f} tok/s (ttft={row['prefill_ttft_s']}s) "
                        f"| ram_min={row['ux'].get('ram_free_min_gib','-')}G frz50={row['ux'].get('freezes_gt_50ms','-')}",
                        flush=True,
                    )
                finally:
                    wd.stop()
                    e2e.stop_v5_server(proc, fh)
            except Exception as exc:
                row["status"] = "error"
                row["error"] = str(exc)[:260]
                print(f"  [{nm:22s}] ERROR: {row['error']}", flush=True)
            results.append(row)
            out_p.write_text(json.dumps({"bin": str(exe), "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nSaved: {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
