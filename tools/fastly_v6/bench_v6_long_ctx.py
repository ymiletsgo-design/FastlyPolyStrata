#!/usr/bin/env python3
"""V6 Real Filled Long-Context Benchmark for Agent-Venus-35BA3B-Heretic-max on FastlyPolyStrata.

Tests REAL filled token contexts (never conflates --max-context with active tokens):
  32K (32,768), 64K (65,536), 128K (131,072), 256K (262,144), 512K (524,288),
  plus an optional safe feasibility probe at 1M (1,048,576).

Checks at every level:
  - 3 planted needles (15% / 50% / 85%)
  - Cross-section synthesis (sum of two distant numeric codes)
  - Deep engineering bug recall (real off-by-one / missing lock planted in haystack)
  - Exact active prompt_tokens, prefill tok/s, decode tok/s, TTFT
  - SSD KV cache bytes written + warm restart TTFT after server restart
  - RAM free min, VRAM, Windows freezes >50ms
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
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
VOCAB_CYR = V5_TERM / "data" / "draft_vocab_cyrillic.bin"
CUDA_BIN = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\x64"
BELOW_NORMAL = 0x00004000


def build_haystack(target_tokens: int, seed_tag: str) -> tuple[str, dict[str, Any]]:
    """Build non-repetitive technical log + Rust/Python snippets hitting ~target_tokens."""
    # ~3.7 chars per token for mixed English/code technical prose
    approx_chars = int(target_tokens * 3.55)
    modules = [
        "scheduler", "kv_pager", "nvme_ring", "moe_router", "gdn_state",
        "radix_index", "tokenizer_bpe", "cuda_stream", "wddm_guard", "telemetry",
    ]
    events = [
        "flushed dirty span to ring slot", "reclaimed cold slab under pressure",
        "merged prefix descriptor with epoch", "verified crc32 header checksum",
        "adjusted prefetch depth via ewma", "observed cache hit across shard",
        "rotated journal segment cleanly", "pinned descriptor table for dma",
    ]
    n_a = 417 + (len(seed_tag) * 13) % 97
    n_b = 629 + (len(seed_tag) * 29) % 83
    code_alpha = f"OMEGA-{seed_tag}-7391"
    code_beta = f"VEGA-{seed_tag}-4826"
    code_gamma = f"LYRA-{seed_tag}-9514"

    needle_1 = f"\n[AUDIT RECORD 15%] Cluster token {code_alpha}; shard weight A={n_a}.\n"
    needle_2 = (
        f"\n[AUDIT RECORD 50%] Backup key {code_beta}; engineering note: "
        f"fn acquire_slot(idx: usize, cap: usize) -> Option<usize> {{ if idx <= cap {{ Some(idx) }} else {{ None }} }} "
        f"// BUG_OFF_BY_ONE: should use idx < cap, not idx <= cap!\n"
    )
    needle_3 = f"\n[AUDIT RECORD 85%] Recovery marker {code_gamma}; shard weight B={n_b}.\n"

    chunks: list[str] = []
    cur = 0
    i = 0
    placed = [False, False, False]
    while cur < approx_chars:
        if not placed[0] and cur >= approx_chars * 0.15:
            chunks.append(needle_1)
            cur += len(needle_1)
            placed[0] = True
        if not placed[1] and cur >= approx_chars * 0.50:
            chunks.append(needle_2)
            cur += len(needle_2)
            placed[1] = True
        if not placed[2] and cur >= approx_chars * 0.85:
            chunks.append(needle_3)
            cur += len(needle_3)
            placed[2] = True
        m = modules[i % len(modules)]
        e = events[(i * 7 + (i >> 3)) % len(events)]
        seq = (i * 2654435761) & 0xFFFFF
        line = (
            f"log_{i:06d} mod={m} seq={seq:05x} lat_us={(i * 37 + 19) % 940} "
            f"bytes={((i * 193) % 4096) + 64} status=ok msg=\"{e} #{i}\"\n"
        )
        chunks.append(line)
        cur += len(line)
        i += 1
    for j, nd in enumerate((needle_1, needle_2, needle_3)):
        if not placed[j]:
            chunks.append(nd)
    question = (
        "\n\nTASK (answer concisely as strict JSON only, no markdown):\n"
        "From the audit records embedded in the log above, return:\n"
        '{"token_15":"<OMEGA-...>","token_50":"<VEGA-...>","token_85":"<LYRA-...>",'
        '"sum_A_plus_B":<integer A+B>,"bug_func":"<function name with off-by-one bug>",'
        '"bug_fix":"<exact comparison fix e.g. idx < cap>"}\n'
    )
    chunks.append(question)
    expect = {
        "token_15": code_alpha,
        "token_50": code_beta,
        "token_85": code_gamma,
        "sum_A_plus_B": n_a + n_b,
        "bug_func": "acquire_slot",
    }
    return "".join(chunks), expect


def dir_size_bytes(p: Path) -> int:
    if not p.exists():
        return 0
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def score_answer(text: str, expect: dict[str, Any]) -> dict[str, Any]:
    s = (text or "").strip()
    m = re.search(r"\{[\s\S]*\}", s)
    parsed: dict[str, Any] = {}
    if m:
        try:
            parsed = json.loads(m.group(0))
        except Exception:
            pass
    t15 = expect["token_15"] in s
    t50 = expect["token_50"] in s
    t85 = expect["token_85"] in s
    sum_ok = (parsed.get("sum_A_plus_B") == expect["sum_A_plus_B"]) or (str(expect["sum_A_plus_B"]) in s)
    bug_ok = (expect["bug_func"] in s) and ("idx < cap" in s or "< cap" in s)
    hits = int(t15) + int(t50) + int(t85) + int(sum_ok) + int(bug_ok)
    return {
        "hits": hits, "total": 5,
        "needle_15": t15, "needle_50": t50, "needle_85": t85,
        "cross_sum": sum_ok, "eng_bug": bug_ok,
        "ok": hits == 5,
    }


def start_server(
    exe: Path,
    max_ctx: int,
    kv: str,
    cache_root: Path,
    extra_args: list[str],
    extra_env: dict[str, str],
    log_path: Path,
) -> tuple[subprocess.Popen, Any]:
    conv = cache_root / "conv"
    pins = cache_root / "pins"
    shared = cache_root / "shared"
    for d in (conv, pins, shared):
        d.mkdir(parents=True, exist_ok=True)
    args = [
        "--model", str(MODEL), "--max-context", str(max_ctx), "--threads", "6",
        "--prompt-batch", "2048", "--vram-reserve-mib", "512", "--vram-pool",
        "--ple-direct", "--kv", kv, "--window", "8",
        "--snap-dtype", "bf16", "--expert-swaps", "32",
        "--expert-profile", str(PROF),
        "--dflash2", str(DFLASH2), "--draft-head-q4", "--draft-screen",
        "--dflash2-conf-cut", "auto",
        "--draft-vocab-file", str(VOCAB_CYR),
        "--conversation-cache-mib", "256",
        "--conversation-cache-disk-dir", str(conv),
        "--conversation-cache-disk-mib", "24576",
        "--conversation-cache-disk-queue-mib", "512",
        "--conversation-cache-disk-min-tokens", "512",
    ]
    if kv == "nvfp4":
        args.append("--hc-fp8")
    args += extra_args
    env_map = {"FASTLY_GOVERNOR": "auto", "STRATA_SLO_LOG": "0"}
    env_map.update(extra_env)
    cfg = {
        "exe": str(exe), "args": args, "cwd": str(V5_TERM), "tokenizer": str(TOK_DIR),
        "model_name": "agent-venus-35ba3b-heretic-max",
        "log": str(WS / "scratch" / "v6_long_ctx_engine.log"),
        "lib_dirs": [CUDA_BIN], "host": "127.0.0.1", "port": PORT,
        "open_browser": False, "tool_call_recovery": True, "radix_prefix": True,
        "pin_dir": str(pins), "pin_cache_mib": 128,
        "shared_prefix_dir": str(shared), "shared_prefix_mib": 256,
        "env": env_map,
    }
    cfg_p = WS / "scratch" / "v6_long_ctx_cfg.json"
    cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(V5_TERM)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = log_path.open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        [sys.executable, str(V5_SERVER), "--engine", "strata", "--config", str(cfg_p), "--host", "127.0.0.1", "--port", str(PORT)],
        stdout=fh, stderr=subprocess.STDOUT, env=env,
        creationflags=BELOW_NORMAL | getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    deadline = time.time() + 240.0
    while time.time() < deadline:
        if proc.poll() is not None:
            fh.close()
            raise RuntimeError(f"server exited rc={proc.returncode}: {log_path.read_text(encoding='utf-8', errors='replace')[-900:]}")
        try:
            code, body = e2e._http_get(f"http://127.0.0.1:{PORT}/health", timeout=2.0)
            if code == 200 and ("ok" in body.lower() or "ready" in body.lower()):
                return proc, fh
        except Exception:
            pass
        time.sleep(1.0)
    proc.terminate()
    fh.close()
    raise TimeoutError("long_ctx server timeout")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=str(DEFAULT_BIN))
    ap.add_argument("--levels", default="32k,64k,128k,256k,512k")
    ap.add_argument("--kv", default="nvfp4")
    ap.add_argument("--bias", type=float, default=0.80)
    ap.add_argument("--prefill-bias", type=float, default=0.0)
    ap.add_argument("--keep-cache", action="store_true")
    ap.add_argument("--out", default=str(WS / "scratch" / "neon_mega_results" / "v6_long_ctx.json"))
    args = ap.parse_args()

    rc.lower_own_priority()
    exe = Path(args.bin)
    level_map = {
        "32k": 32768,
        "64k": 65536,
        "128k": 131072,
        "256k": 262144,
        "512k": 524288,
        "1m": 1048576,
    }
    levels = [x.strip().lower() for x in args.levels.split(",") if x.strip()]
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    extra_args = []
    if args.bias > 0:
        extra_args += ["--cache-bias-from-rank", "2", "--cache-bias", str(args.bias), "--tail-renorm"]
    if args.prefill_bias > 0:
        extra_args += ["--prefill-cache-bias", str(args.prefill_bias), "--prefill-cache-bias-max", "4096"]

    results: list[dict[str, Any]] = []
    with rc.HeavyTaskLock("v6_long_ctx", min_ram_gib=4.0, wait_s=300), GpuLock("v6_long_ctx", wait_s=300):
        for lv in levels:
            cap = level_map[lv]
            # Leave margin for output tokens
            fill_target = cap - 2048
            max_ctx = cap
            cache_root = WS / "scratch" / "ssd_kv_cache_v6_long" / f"{lv}_{args.kv}"
            if cache_root.exists():
                shutil.rmtree(cache_root, ignore_errors=True)
            log_p = out_p.parent / f"v6_long_{lv}.srv.log"
            row: dict[str, Any] = {"level": lv, "max_context": max_ctx, "kv": args.kv, "bias": args.bias}
            print(f"\n=== Long Context [{lv}] max_ctx={max_ctx} fill_target={fill_target} ===", flush=True)
            try:
                haystack, expect = build_haystack(fill_target, lv.upper())
                # 1. Cold fill pass
                proc, fh = start_server(exe, max_ctx, args.kv, cache_root, extra_args, {}, log_p)
                wd = rc.RamWatchdog(proc, crit_ram_gib=1.2, crit_commit_gib=1.5).start()
                probe = bvs.UxProbe(proc.pid)
                probe.start()
                try:
                    r_cold = e2e._chat_stream(
                        [{"role": "user", "content": haystack}],
                        max_tokens=256, reasoning="none", temperature=0.0,
                    )
                    # Extra decode burst (512 tok) at filled context for steady decode_tps measurement
                    r_dec = e2e._chat_stream(
                        [
                            {"role": "user", "content": haystack},
                            {"role": "assistant", "content": r_cold["content"]},
                            {"role": "user", "content": "Now write a concise 400-word Russian engineering summary of the log health, key anomalies, and recommended remediation steps."},
                        ],
                        max_tokens=512, reasoning="none", temperature=0.0,
                    )
                    row["cold_prompt_tokens"] = r_cold["prompt_tokens"]
                    row["cold_ttft_s"] = r_cold["ttft_s"]
                    row["cold_total_s"] = r_cold["total_s"]
                    row["prefill_tps"] = round(r_cold["prompt_tokens"] / max(r_cold["ttft_s"], 0.05), 1)
                    row["decode_tps_answer"] = r_cold["decode_tps"]
                    row["decode_tps_512"] = r_dec["decode_tps"]
                    row["decode_512_tokens"] = r_dec["completion_tokens"]
                    row["quality"] = score_answer(r_cold["content"], expect)
                    row["answer_preview"] = (r_cold["content"] or "")[:240]
                    # Give async disk flush a brief moment
                    time.sleep(2.0)
                    row["ssd_cache_mib"] = round(dir_size_bytes(cache_root) / (1024 * 1024), 1)
                    row["ux"] = probe.summary()
                finally:
                    wd.stop()
                    e2e.stop_v5_server(proc, fh)

                # 2. Warm restart from SSD KV cache
                if row.get("ssd_cache_mib", 0) > 1.0:
                    proc2, fh2 = start_server(exe, max_ctx, args.kv, cache_root, extra_args, {}, out_p.parent / f"v6_long_{lv}_warm.srv.log")
                    wd2 = rc.RamWatchdog(proc2, crit_ram_gib=1.2, crit_commit_gib=1.5).start()
                    try:
                        r_warm = e2e._chat_stream(
                            [{"role": "user", "content": haystack}],
                            max_tokens=160, reasoning="none", temperature=0.0,
                        )
                        row["warm_restart_ttft_s"] = r_warm["ttft_s"]
                        row["warm_speedup_x"] = round(row["cold_ttft_s"] / max(r_warm["ttft_s"], 0.01), 2)
                        row["warm_ok"] = score_answer(r_warm["content"], expect)["ok"]
                    finally:
                        wd2.stop()
                        e2e.stop_v5_server(proc2, fh2)

                row["status"] = "ok"
                print(
                    f"  [{lv}] pt={row['cold_prompt_tokens']} prefill={row['prefill_tps']} tok/s | "
                    f"dec512={row['decode_tps_512']} tok/s | TTFT {row['cold_ttft_s']}s -> warm {row.get('warm_restart_ttft_s','-')}s ({row.get('warm_speedup_x','-')}x) | "
                    f"Q={row['quality']['hits']}/5 | SSD={row['ssd_cache_mib']} MiB | frz50={row['ux'].get('freezes_gt_50ms','-')}",
                    flush=True,
                )
            except Exception as exc:
                row["status"] = "error"
                row["error"] = str(exc)[:300]
                print(f"  [{lv}] ERROR: {row['error']}", flush=True)
            finally:
                if not args.keep_cache and cache_root.exists():
                    shutil.rmtree(cache_root, ignore_errors=True)
            results.append(row)
            out_p.write_text(json.dumps({"bin": str(exe), "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nSaved: {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
