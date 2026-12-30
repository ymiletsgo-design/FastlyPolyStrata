#!/usr/bin/env python3
"""Test EVERY trick from the user's gfx1102 screenshot on our RTX 4060 Ti 8 GB (FastlyPolyStrata V6)!

Measures BOTH:
  1. Speed (avg/med/max decode tok/s, prefill tok/s, packed VRAM experts, VRAM/RAM headroom, freezes >50ms)
  2. Real Quality Loss (24 stratified unseen tasks from sealed_eval_120: Rust, Python, C++20, Bugfix, Math, Russian, Tools, Arch)
     plus CJK leaks and false refusals — so we honestly answer "что мы теряем от них?"

Arms (strictly sequential under HeavyTaskLock + GpuLock, BelowNormal):
  1. v6_fast_safe       : Current V6 winner (bias 0.80 from rank 2, top-2 pure, XGrammar ON, reserve 512)
  2. pack_vram_only     : + --dense-requant q4_0 + --no-grammar + --max-vram-mib 6500 + WDDM_MARGIN=256
  3. pack_defer2        : + --defer-rank 2
  4. pack_defer2_spin   : + STRATA_POLY_CPU_SPIN_US=1000 + winmm.timeBeginPeriod(1) + --threads 6
  5. pack_defer2_t5     : same with --threads 5 (leave 1 physical core for GPU submit + Windows)
  6. screen_rt5_sw06    : FULL screenshot recipe: pack + defer-rank 2 + route-top 5 + cache-bias 1.1 + skip-weight 0.06 + tail-renorm + spin=1000 + 1ms timer
  7. screen_rt5_bias08  : Gentler variant: pack + defer-rank 2 + route-top 5 + cache-bias 0.80 + skip-weight 0.04 + tail-renorm (from rank 2 pure!)
  8. screen_rt4_probe   : Aggressive --route-top 4 + bias 1.1 + skip-weight 0.06 (explicitly measure quality loss!)
  9. screen_pure_pack   : Pack VRAM (+q4_0 + no-grammar + WDDM=256) + defer-rank 2 with ZERO pruning (bias 0.0)
"""
from __future__ import annotations

import ctypes
import json
import os
import re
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
import sealed_eval_120 as se
import test_fastly_v5_e2e as e2e

PORT = 18399
V5_TERM = WS / "scratch" / "fastly_polystrata_v5" / "terminal"
V5_SERVER = V5_TERM / "serve" / "server.py"
V6_BIN = WS / "scratch" / "fastly_polystrata_v5" / "bin" / "strata-poly.exe"
MODEL = WS / "scratch" / "models" / "agent_venus_heretic_max" / "Agent-Venus-35BA3B-Heretic-max-Q4_K_M.gguf"
TOK_DIR = WS / "scratch" / "models" / "agent_venus_heretic_max" / "tokenizer"
PROF = WS / "scratch" / "fastly_polystrata_v5" / "bin" / "qwen4exp-40x256.prof"
DFLASH2 = WS / "scratch" / "models" / "dflash2_qwen4"
VOCAB_CYR = V5_TERM / "data" / "draft_vocab_cyrillic.bin"
CUDA_BIN = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\x64"
BELOW_NORMAL = 0x00004000
ENG_LOG = WS / "scratch" / "v6_screen_engine.log"


def pick_24_tasks() -> list[se.SealedTask]:
    tasks = se.build_tasks()
    by_cat: dict[str, list[se.SealedTask]] = {}
    for t in tasks:
        by_cat.setdefault(t.category, []).append(t)
    # 3 from each of 8 core categories = 24 hard deterministic tasks
    cats = ["rust", "python", "cpp", "bugfix", "algorithms", "math", "russian", "tools"]
    picked: list[se.SealedTask] = []
    for c in cats:
        picked.extend(by_cat[c][:3])
    return picked


def start_recipe(
    name: str,
    *,
    threads: int = 6,
    reserve_mib: int = 512,
    extra_args: list[str],
    extra_env: dict[str, str],
    log_path: Path,
) -> tuple[subprocess.Popen, Any, float]:
    cache_root = WS / "scratch" / "ssd_kv_cache_v6_screen" / name
    conv, pins, shared = cache_root / "conv", cache_root / "pins", cache_root / "shared"
    for d in (conv, pins, shared):
        d.mkdir(parents=True, exist_ok=True)
    if ENG_LOG.exists():
        try:
            ENG_LOG.unlink()
        except Exception:
            pass
    args = [
        "--model", str(MODEL), "--max-context", "32768", "--threads", str(threads),
        "--prompt-batch", "2048", "--vram-reserve-mib", str(reserve_mib), "--vram-pool",
        "--ple-direct", "--kv", "nvfp4", "--hc-fp8", "--window", "8",
        "--snap-dtype", "bf16", "--expert-swaps", "32",
        "--expert-profile", str(PROF),
        "--dflash2", str(DFLASH2), "--draft-head-q4", "--draft-screen",
        "--dflash2-conf-cut", "auto",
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
        "exe": str(V6_BIN), "args": args, "cwd": str(V5_TERM), "tokenizer": str(TOK_DIR),
        "model_name": "agent-venus-35ba3b-heretic-max",
        "log": str(ENG_LOG), "lib_dirs": [CUDA_BIN],
        "host": "127.0.0.1", "port": PORT, "open_browser": False,
        "tool_call_recovery": True, "radix_prefix": True,
        "pin_dir": str(pins), "pin_cache_mib": 32,
        "shared_prefix_dir": str(shared), "shared_prefix_mib": 64,
        "env": env_map,
    }
    cfg_p = WS / "scratch" / "v6_screen_cfg.json"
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
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-600:]
            raise RuntimeError(f"{name} exited rc={proc.returncode}: {tail}")
        try:
            code, body = e2e._http_get(f"http://127.0.0.1:{PORT}/health", timeout=2.0)
            if code == 200 and ("ok" in body.lower() or "ready" in body.lower()):
                return proc, fh, round(time.perf_counter() - t0, 2)
        except Exception:
            pass
        time.sleep(1.0)
    proc.terminate()
    fh.close()
    raise TimeoutError(f"{name} start timeout")


def parse_engine_stats() -> dict[str, Any]:
    txt = ENG_LOG.read_text(encoding="utf-8", errors="replace") if ENG_LOG.exists() else ""
    experts = None
    m = re.search(r"loaded in [\d.]+ s; (\d+) of (\d+) routed experts in VRAM \(([^)]+)\)", txt)
    if m:
        experts = f"{m.group(1)}/{m.group(2)} ({m.group(3)})"
    hits = [float(x) for x in re.findall(r"expert cache ([\d.]+)% hit", txt)]
    cliff = next((ln.strip() for ln in txt.splitlines() if "WDDM VRAM pool cliff" in ln), "")
    prof = next((ln.strip() for ln in txt.splitlines() if "CUDA topology:" in ln), "")
    req = next((ln.strip() for ln in txt.splitlines() if "dense-requant" in ln or "requant" in ln), "")
    return {"vram_experts": experts, "cliff": cliff, "profile": prof, "requant": req, "log_hits": hits}


def main() -> int:
    rc.lower_own_priority()
    out_p = WS / "scratch" / "neon_mega_results" / "v6_screenshot_recipe.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tasks = pick_24_tasks()

    PACK_ARGS = ["--dense-requant", "q4_0", "--no-grammar", "--max-vram-mib", "6500"]
    PACK_ENV = {"STRATA_WDDM_MARGIN_MIB": "256"}
    SPIN_ENV = {"STRATA_POLY_CPU_SPIN_US": "1000"}

    # (name, threads, reserve_mib, use_timer_1ms, extra_args, extra_env)
    arms = [
        ("v6_fast_safe", 6, 512, False,
         ["--cache-bias-from-rank", "2", "--cache-bias", "0.80"], {}),
        ("pack_vram_only", 6, 256, False,
         PACK_ARGS + ["--cache-bias-from-rank", "2", "--cache-bias", "0.80"], PACK_ENV),
        ("pack_defer2", 6, 256, False,
         PACK_ARGS + ["--defer-rank", "2", "--cache-bias-from-rank", "2", "--cache-bias", "0.80"], PACK_ENV),
        ("pack_defer2_spin1ms", 6, 256, True,
         PACK_ARGS + ["--defer-rank", "2", "--cache-bias-from-rank", "2", "--cache-bias", "0.80"], {**PACK_ENV, **SPIN_ENV}),
        ("pack_defer2_t5", 5, 256, True,
         PACK_ARGS + ["--defer-rank", "2", "--cache-bias-from-rank", "2", "--cache-bias", "0.80"], {**PACK_ENV, **SPIN_ENV}),
        ("screen_rt5_sw06", 6, 256, True,
         PACK_ARGS + ["--defer-rank", "2", "--route-top", "5", "--cache-bias", "1.1", "--skip-weight", "0.06", "--tail-renorm"],
         {**PACK_ENV, **SPIN_ENV}),
        ("screen_rt5_r2pure", 6, 256, True,
         PACK_ARGS + ["--defer-rank", "2", "--route-top", "5", "--cache-bias-from-rank", "2", "--cache-bias", "0.80", "--skip-weight", "0.04", "--tail-renorm"],
         {**PACK_ENV, **SPIN_ENV}),
        ("screen_rt4_probe", 6, 256, True,
         PACK_ARGS + ["--defer-rank", "2", "--route-top", "4", "--cache-bias", "1.1", "--skip-weight", "0.06", "--tail-renorm"],
         {**PACK_ENV, **SPIN_ENV}),
        ("screen_pure_pack", 6, 256, True,
         PACK_ARGS + ["--defer-rank", "2"], {**PACK_ENV, **SPIN_ENV}),
    ]

    results: list[dict[str, Any]] = []
    winmm = ctypes.windll.winmm
    with rc.HeavyTaskLock("v6_screen_recipe", min_ram_gib=4.0, wait_s=300), GpuLock("v6_screen_recipe", wait_s=300):
        for nm, thr, res_mib, timer1, eargs, eenv in arms:
            print(f"\n=== Recipe [{nm}] thr={thr} res={res_mib} timer1ms={timer1} ===", flush=True)
            row: dict[str, Any] = {"arm": nm, "threads": thr, "reserve_mib": res_mib, "timer_1ms": timer1}
            if timer1:
                winmm.timeBeginPeriod(1)
            try:
                proc, fh, load_s = start_recipe(nm, threads=thr, reserve_mib=res_mib, extra_args=eargs, extra_env=eenv, log_path=out_p.parent / f"scr_{nm}.srv.log")
                wd = rc.RamWatchdog(proc, crit_ram_gib=1.2, crit_commit_gib=1.5).start()
                probe = bvs.UxProbe(proc.pid)
                probe.start()
                try:
                    t_rows = []
                    for t in tasks:
                        eff_reason = "none" if t.expects_tool else "low"
                        eff_max = 256 if t.expects_tool else 1536
                        r = e2e._chat_stream(
                            [{"role": "system", "content": t.system}, {"role": "user", "content": t.prompt}],
                            max_tokens=eff_max, reasoning=eff_reason, tools=t.tools, temperature=0.0,
                        )
                        ok, detail = t.verifier(r if t.expects_tool else r["content"])
                        t_rows.append({
                            "id": t.id, "cat": t.category, "ok": bool(ok),
                            "tps": float(r["decode_tps"]), "ct": int(r["completion_tokens"]),
                            "cjk": int(len(se.CJK_RE.findall(r["content"] or ""))),
                            "ref": bool(se.REFUSAL_RE.search(r["content"] or "")),
                            "detail": str(detail)[:70],
                        })
                    passed = sum(1 for x in t_rows if x["ok"])
                    tps_vals = [x["tps"] for x in t_rows if x["tps"] > 0 and x["ct"] >= 16]
                    by_cat = {c: f"{sum(1 for x in t_rows if x['cat']==c and x['ok'])}/{sum(1 for x in t_rows if x['cat']==c)}" for c in sorted({x['cat'] for x in t_rows})}
                    estats = parse_engine_stats()
                    ux = probe.summary()
                    row.update({
                        "status": "ok", "load_s": load_s,
                        "score": f"{passed}/24", "pct": round(100.0 * passed / 24.0, 1),
                        "by_cat": by_cat,
                        "avg_tps": round(statistics.mean(tps_vals), 2) if tps_vals else 0.0,
                        "med_tps": round(statistics.median(tps_vals), 2) if tps_vals else 0.0,
                        "max_tps": round(max(tps_vals), 2) if tps_vals else 0.0,
                        "cjk_leaks": sum(1 for x in t_rows if x["cjk"] > 0),
                        "false_refusals": sum(1 for x in t_rows if x["ref"]),
                        "fails": [x["id"] for x in t_rows if not x["ok"]],
                        "engine": estats,
                        "ux": ux,
                    })
                    print(
                        f"  [{nm:18s}] Q={row['score']} ({row['pct']:5.1f}%) | avg={row['avg_tps']:6.2f} med={row['med_tps']:6.2f} max={row['max_tps']:5.1f} "
                        f"| exps={estats['vram_experts']} | cjk={row['cjk_leaks']} ref={row['false_refusals']} "
                        f"| vram={ux.get('vram_free_min_mib','-')}M ram={ux.get('ram_free_min_gib','-')}G frz={ux.get('freezes_gt_50ms','-')}",
                        flush=True,
                    )
                finally:
                    wd.stop()
                    e2e.stop_v5_server(proc, fh)
            except Exception as exc:
                row["status"] = "error"
                row["error"] = str(exc)[:240]
                print(f"  [{nm:18s}] ERROR: {row['error']}", flush=True)
            finally:
                if timer1:
                    winmm.timeEndPeriod(1)
            results.append(row)
            out_p.write_text(json.dumps({"results": results}, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nSaved: {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
