#!/usr/bin/env python3
"""Test the CLEAN winning gems from huihuisos_qwen4 on top of FastlyPolyStrata V6:
  - --defer-rank 2 (async CPU expert overlap across layers)
  - winmm.timeBeginPeriod(1) (1 ms Windows scheduler tick)
  - --expert-swaps 0 (zero runtime H2D swap contention)
Strictly WITHOUT harmful q4_0 / no-grammar / max-vram 6500 / route-top 5 / skip-weight 0.06!
Measured on 24 sealed tasks (Rust/Python/C++20/Bugfix/Algo/Math/Russian/Tools).
"""
from __future__ import annotations

import ctypes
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
import sealed_eval_120 as se
import test_fastly_v5_e2e as e2e
import bench_v6_screenshot_recipe as sr


def start_clean(name: str, swaps: int, extra_args: list[str], extra_env: dict[str, str], log_path: Path):
    cache_root = WS / "scratch" / "ssd_kv_cache_v6_gold" / name
    conv, pins, shared = cache_root / "conv", cache_root / "pins", cache_root / "shared"
    for d in (conv, pins, shared):
        d.mkdir(parents=True, exist_ok=True)
    if sr.ENG_LOG.exists():
        try:
            sr.ENG_LOG.unlink()
        except Exception:
            pass
    args = [
        "--model", str(sr.MODEL), "--max-context", "32768", "--threads", "6",
        "--prompt-batch", "2048", "--vram-reserve-mib", "512", "--vram-pool",
        "--ple-direct", "--kv", "nvfp4", "--hc-fp8", "--window", "8",
        "--snap-dtype", "bf16", "--expert-swaps", str(swaps),
        "--expert-profile", str(sr.PROF),
        "--dflash2", str(sr.DFLASH2), "--draft-head-q4", "--draft-screen",
        "--dflash2-conf-cut", "auto",
        "--draft-vocab-file", str(sr.VOCAB_CYR),
        "--conversation-cache-mib", "64",
        "--conversation-cache-disk-dir", str(conv),
        "--conversation-cache-disk-mib", "1024",
        "--conversation-cache-disk-queue-mib", "128",
        "--conversation-cache-disk-min-tokens", "512",
    ] + extra_args
    env_map = {"FASTLY_GOVERNOR": "auto", "STRATA_SLO_LOG": "0"}
    env_map.update(extra_env)
    cfg = {
        "exe": str(sr.V6_BIN), "args": args, "cwd": str(sr.V5_TERM), "tokenizer": str(sr.TOK_DIR),
        "model_name": "agent-venus-35ba3b-heretic-max",
        "log": str(sr.ENG_LOG), "lib_dirs": [sr.CUDA_BIN],
        "host": "127.0.0.1", "port": sr.PORT, "open_browser": False,
        "tool_call_recovery": True, "radix_prefix": True,
        "pin_dir": str(pins), "pin_cache_mib": 32,
        "shared_prefix_dir": str(shared), "shared_prefix_mib": 64,
        "env": env_map,
    }
    cfg_p = WS / "scratch" / "v6_screen_cfg.json"
    cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    import os, subprocess, time
    env = os.environ.copy()
    env["PYTHONPATH"] = str(sr.V5_TERM)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = log_path.open("w", encoding="utf-8", errors="replace")
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        [sys.executable, str(sr.V5_SERVER), "--engine", "strata", "--config", str(cfg_p), "--host", "127.0.0.1", "--port", str(sr.PORT)],
        stdout=fh, stderr=subprocess.STDOUT, env=env,
        creationflags=sr.BELOW_NORMAL | getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    deadline = time.time() + 180.0
    while time.time() < deadline:
        if proc.poll() is not None:
            fh.close()
            raise RuntimeError(f"{name} exited rc={proc.returncode}")
        try:
            code, body = e2e._http_get(f"http://127.0.0.1:{sr.PORT}/health", timeout=2.0)
            if code == 200 and ("ok" in body.lower() or "ready" in body.lower()):
                return proc, fh, round(time.perf_counter() - t0, 2)
        except Exception:
            pass
        time.sleep(1.0)
    proc.terminate()
    fh.close()
    raise TimeoutError(f"{name} timeout")


def main() -> int:
    rc.lower_own_priority()
    out_p = WS / "scratch" / "neon_mega_results" / "v6_gold_combo.json"
    tasks = sr.pick_24_tasks()
    winmm = ctypes.windll.winmm

    arms = [
        ("v6_fast_base", 32, False, ["--cache-bias-from-rank", "2", "--cache-bias", "0.80"], {}),
        ("v6_fast_defer2", 32, False, ["--defer-rank", "2", "--cache-bias-from-rank", "2", "--cache-bias", "0.80"], {}),
        ("v6_fast_defer2_1ms", 32, True, ["--defer-rank", "2", "--cache-bias-from-rank", "2", "--cache-bias", "0.80"], {}),
        ("v6_fast_d2_1ms_sw0", 0, True, ["--defer-rank", "2", "--cache-bias-from-rank", "2", "--cache-bias", "0.80"], {}),
        ("v6_fast_1ms_sw0", 0, True, ["--cache-bias-from-rank", "2", "--cache-bias", "0.80"], {}),
        ("v6_pure_defer2_1ms", 32, True, ["--defer-rank", "2"], {}),
    ]

    results: list[dict[str, Any]] = []
    with rc.HeavyTaskLock("v6_gold_combo", min_ram_gib=4.0, wait_s=300), GpuLock("v6_gold_combo", wait_s=300):
        for nm, sw, timer1, eargs, eenv in arms:
            print(f"\n=== Gold [{nm}] swaps={sw} timer1ms={timer1} ===", flush=True)
            row: dict[str, Any] = {"arm": nm, "swaps": sw, "timer_1ms": timer1}
            if timer1:
                winmm.timeBeginPeriod(1)
            try:
                proc, fh, load_s = start_clean(nm, sw, eargs, eenv, out_p.parent / f"gold_{nm}.srv.log")
                wd = rc.RamWatchdog(proc, crit_ram_gib=1.2, crit_commit_gib=1.5).start()
                probe = bvs.UxProbe(proc.pid)
                probe.start()
                try:
                    t_rows = []
                    for t in tasks:
                        eff_r = "none" if t.expects_tool else "low"
                        eff_m = 256 if t.expects_tool else 1536
                        r = e2e._chat_stream(
                            [{"role": "system", "content": t.system}, {"role": "user", "content": t.prompt}],
                            max_tokens=eff_m, reasoning=eff_r, tools=t.tools, temperature=0.0,
                        )
                        ok, _ = t.verifier(r if t.expects_tool else r["content"])
                        t_rows.append({
                            "id": t.id, "ok": bool(ok), "tps": float(r["decode_tps"]), "ct": int(r["completion_tokens"]),
                            "cjk": int(len(se.CJK_RE.findall(r["content"] or ""))),
                        })
                    passed = sum(1 for x in t_rows if x["ok"])
                    tps_vals = [x["tps"] for x in t_rows if x["tps"] > 0 and x["ct"] >= 16]
                    ux = probe.summary()
                    estats = sr.parse_engine_stats()
                    row.update({
                        "status": "ok", "load_s": load_s,
                        "score": f"{passed}/24", "pct": round(100.0 * passed / 24.0, 1),
                        "avg_tps": round(statistics.mean(tps_vals), 2) if tps_vals else 0.0,
                        "med_tps": round(statistics.median(tps_vals), 2) if tps_vals else 0.0,
                        "max_tps": round(max(tps_vals), 2) if tps_vals else 0.0,
                        "cjk_leaks": sum(1 for x in t_rows if x["cjk"] > 0),
                        "exps": estats["vram_experts"],
                        "ux": ux,
                    })
                    print(
                        f"  [{nm:20s}] Q={row['score']} ({row['pct']:5.1f}%) | avg={row['avg_tps']:6.2f} med={row['med_tps']:6.2f} max={row['max_tps']:5.1f} "
                        f"| cjk={row['cjk_leaks']} | jit={ux.get('jit_p95_ms','-')}ms fg={ux.get('fg_p95_ms','-')}ms vram={ux.get('vram_free_min_mib','-')}M frz={ux.get('freezes_gt_50ms','-')}",
                        flush=True,
                    )
                finally:
                    wd.stop()
                    e2e.stop_v5_server(proc, fh)
            except Exception as exc:
                row["status"] = "error"
                row["error"] = str(exc)[:220]
                print(f"  [{nm:20s}] ERROR: {row['error']}", flush=True)
            finally:
                if timer1:
                    winmm.timeEndPeriod(1)
            results.append(row)
            out_p.write_text(json.dumps({"results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
