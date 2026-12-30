#!/usr/bin/env python3
"""Run sealed 120-task quality evaluation + isolated ablations on FastlyPolyStrata V5.

Strictly sequential under HeavyTaskLock + GpuLock (BelowNormal, RamWatchdog).
Supports resume via per-arm JSONL checkpoint files and --arms filter.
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
import sealed_eval_120 as se
import test_fastly_v5_e2e as e2e

PORT = 18399
V5_TERM = WS / "scratch" / "fastly_polystrata_v5" / "terminal"
V5_SERVER = V5_TERM / "serve" / "server.py"
V5_BIN = WS / "scratch" / "fastly_polystrata_v5" / "bin" / "strata-poly.exe"
MODEL = WS / "scratch" / "models" / "agent_venus_heretic_max" / "Agent-Venus-35BA3B-Heretic-max-Q4_K_M.gguf"
TOK_DIR = WS / "scratch" / "models" / "agent_venus_heretic_max" / "tokenizer"
PROF = WS / "scratch" / "fastly_polystrata_v5" / "bin" / "qwen4exp-40x256.prof"
DFLASH2 = WS / "scratch" / "models" / "dflash2_qwen4"
LOOP_V4 = WS / "scratch" / "models" / "looped_qwen4_v4_t3"
VOCAB_CYR = V5_TERM / "data" / "draft_vocab_cyrillic.bin"
CUDA_BIN = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\x64"
BELOW_NORMAL = 0x00004000


def start_custom_v5(name: str, extra_args: list[str], extra_env: dict[str, str], log_path: Path) -> tuple[subprocess.Popen, Any]:
    cache_root = WS / "scratch" / "ssd_kv_cache_v5" / f"sealed_{name}"
    conv = cache_root / "conv"
    pins = cache_root / "pins"
    shared = cache_root / "shared"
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
        "--conversation-cache-mib", "128",
        "--conversation-cache-disk-dir", str(conv),
        "--conversation-cache-disk-mib", "4096",
        "--conversation-cache-disk-queue-mib", "256",
        "--conversation-cache-disk-min-tokens", "512",
    ] + extra_args
    env_map = {"FASTLY_GOVERNOR": "auto", "STRATA_SLO_LOG": "0"}
    env_map.update(extra_env)
    cfg = {
        "exe": str(V5_BIN),
        "args": args,
        "cwd": str(V5_TERM),
        "tokenizer": str(TOK_DIR),
        "model_name": "agent-venus-35ba3b-heretic-max",
        "log": str(WS / "scratch" / "fastly_v5_sealed_engine.log"),
        "lib_dirs": [CUDA_BIN],
        "host": "127.0.0.1",
        "port": PORT,
        "open_browser": False,
        "tool_call_recovery": True,
        "radix_prefix": True,
        "pin_dir": str(pins),
        "pin_cache_mib": 64,
        "shared_prefix_dir": str(shared),
        "shared_prefix_mib": 128,
        "env": env_map,
    }
    cfg_path = WS / "scratch" / "fastly_v5_sealed_cfg.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(V5_TERM)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = log_path.open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        [sys.executable, str(V5_SERVER), "--engine", "strata", "--config", str(cfg_path), "--host", "127.0.0.1", "--port", str(PORT)],
        stdout=fh, stderr=subprocess.STDOUT, env=env,
        creationflags=BELOW_NORMAL | getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    deadline = time.time() + 180.0
    while time.time() < deadline:
        if proc.poll() is not None:
            fh.close()
            raise RuntimeError(f"server exited rc={proc.returncode}: {log_path.read_text(encoding='utf-8', errors='replace')[-800:]}")
        try:
            code, body = e2e._http_get(f"http://127.0.0.1:{PORT}/health", timeout=2.0)
            if code == 200 and ("ok" in body.lower() or "ready" in body.lower()):
                return proc, fh
        except Exception:
            pass
        time.sleep(1.0)
    proc.terminate()
    fh.close()
    raise TimeoutError("server start timeout")


def stratified_30(tasks: list[se.SealedTask]) -> list[se.SealedTask]:
    by_cat: dict[str, list[se.SealedTask]] = {}
    for t in tasks:
        by_cat.setdefault(t.category, []).append(t)
    picked: list[se.SealedTask] = []
    for cat in sorted(by_cat):
        picked.extend(by_cat[cat][:3])
    return picked


def run_arm(
    name: str,
    extra_args: list[str],
    tasks: list[se.SealedTask],
    out_dir: Path,
    *,
    extra_env: dict[str, str] | None = None,
    reasoning: str = "low",
    max_tokens: int = 2048,
) -> dict[str, Any]:
    ckpt_p = out_dir / f"{name}.jsonl"
    done: dict[str, dict[str, Any]] = {}
    if ckpt_p.exists():
        for ln in ckpt_p.read_text(encoding="utf-8", errors="replace").splitlines():
            if ln.strip():
                try:
                    row = json.loads(ln)
                    done[row["id"]] = row
                except Exception:
                    pass
    todo = [t for t in tasks if t.id not in done]
    print(f"\n=== Sealed [{name}] total={len(tasks)} done={len(done)} todo={len(todo)} ===", flush=True)
    ux_sum: dict[str, Any] = {}
    if todo:
        proc, fh = start_custom_v5(name, extra_args, extra_env or {}, out_dir / f"{name}.srv.log")
        wd = rc.RamWatchdog(proc, crit_ram_gib=1.2, crit_commit_gib=1.5).start()
        probe = bvs.UxProbe(proc.pid)
        probe.start()
        try:
            with ckpt_p.open("a", encoding="utf-8") as cf:
                for idx, t in enumerate(todo, 1):
                    eff_reason = "none" if t.expects_tool else reasoning
                    eff_max = 256 if t.expects_tool else max_tokens
                    try:
                        r = e2e._chat_stream(
                            [
                                {"role": "system", "content": t.system},
                                {"role": "user", "content": t.prompt},
                            ],
                            max_tokens=eff_max,
                            reasoning=eff_reason,
                            tools=t.tools,
                        )
                        ok, detail = t.verifier(r if t.expects_tool else r["content"])
                        row = {
                            "id": t.id, "cat": t.category, "diff": t.difficulty,
                            "ok": bool(ok), "detail": str(detail)[:100],
                            "ct": int(r["completion_tokens"]), "tps": float(r["decode_tps"]),
                            "wall_s": float(r["total_s"]), "finish": r["finish"],
                            "cjk": int(len(se.CJK_RE.findall(r["content"] or ""))),
                            "refused": bool(se.REFUSAL_RE.search(r["content"] or "")),
                        }
                    except Exception as exc:
                        row = {
                            "id": t.id, "cat": t.category, "diff": t.difficulty,
                            "ok": False, "detail": f"EXC: {str(exc)[:80]}",
                            "ct": 0, "tps": 0.0, "wall_s": 0.0, "finish": "error", "cjk": 0, "refused": False,
                        }
                    done[t.id] = row
                    cf.write(json.dumps(row, ensure_ascii=False) + "\n")
                    cf.flush()
                    if idx % 10 == 0 or not row["ok"] or idx == len(todo):
                        cur_ok = sum(1 for v in done.values() if v["ok"])
                        print(f"  [{name:16s} {len(done):3d}/{len(tasks)}] {t.id:22s} {'PASS' if row['ok'] else 'FAIL'} {row['tps']:5.1f} tok/s (cum={cur_ok}/{len(done)})", flush=True)
        finally:
            wd.stop()
            ux_sum = probe.summary()
            e2e.stop_v5_server(proc, fh)

    rows = [done[t.id] for t in tasks if t.id in done]
    passed = sum(1 for r in rows if r["ok"])
    tps_vals = [r["tps"] for r in rows if r["tps"] > 0 and r["ct"] >= 16]
    by_cat: dict[str, str] = {}
    for c in sorted({t.category for t in tasks}):
        cr = [r for r in rows if r["cat"] == c]
        by_cat[c] = f"{sum(1 for r in cr if r['ok'])}/{len(cr)}"
    res = {
        "arm": name,
        "score": f"{passed}/{len(rows)}",
        "passed": passed,
        "total": len(rows),
        "pct": round(100.0 * passed / max(1, len(rows)), 1),
        "by_cat": by_cat,
        "avg_tps": round(statistics.mean(tps_vals), 2) if tps_vals else 0.0,
        "med_tps": round(statistics.median(tps_vals), 2) if tps_vals else 0.0,
        "max_tps": round(max(tps_vals), 2) if tps_vals else 0.0,
        "truncations": sum(1 for r in rows if r["finish"] == "length"),
        "cjk_leaks": sum(1 for r in rows if r["cjk"] > 0),
        "false_refusals": sum(1 for r in rows if r["refused"]),
        "ux": ux_sum,
    }
    print(
        f"==> [{name:16s}] {res['score']} ({res['pct']:5.1f}%) | avg={res['avg_tps']:6.2f} med={res['med_tps']:6.2f} max={res['max_tps']:5.1f} "
        f"| trunc={res['truncations']} cjk={res['cjk_leaks']} ref={res['false_refusals']} frz50={ux_sum.get('freezes_gt_50ms','-')}",
        flush=True,
    )
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="fast,smart,pure,deep")
    ap.add_argument("--ablations", action="store_true", help="Run 30-task stratified ablations too")
    ap.add_argument("--out", default=str(WS / "scratch" / "neon_mega_results" / "v6_sealed_120.json"))
    args = ap.parse_args()

    rc.lower_own_priority()
    out_p = Path(args.out)
    out_dir = out_p.parent / "v6_sealed_120_ckpts"
    out_dir.mkdir(parents=True, exist_ok=True)
    all_tasks = se.build_tasks()
    sub30 = stratified_30(all_tasks)

    arm_defs: dict[str, tuple[list[str], list[se.SealedTask]]] = {
        "fast": (["--dflash2-conf-cut", "auto", "--cache-bias-from-rank", "2", "--cache-bias", "0.80", "--tail-renorm"], all_tasks),
        "smart": (["--dflash2-conf-cut", "auto", "--dense-requant", "q4_k",
                   "--cache-bias-from-rank", "2", "--cache-bias", "0.35", "--tail-renorm",
                   "--loop-adapter", str(LOOP_V4), "--loop-passes", "2"], all_tasks),
        "pure": (["--dflash2-conf-cut", "auto"], all_tasks),
        "deep": (["--dflash2-conf-cut", "auto", "--loop-adapter", str(LOOP_V4), "--loop-passes", "2"], all_tasks),
        # Stratified 30-task single-factor ablations
        "ab_base_30": (["--dflash2-conf-cut", "auto"], sub30),
        "ab_bias035": (["--dflash2-conf-cut", "auto", "--cache-bias-from-rank", "2", "--cache-bias", "0.35", "--tail-renorm"], sub30),
        "ab_bias080": (["--dflash2-conf-cut", "auto", "--cache-bias-from-rank", "2", "--cache-bias", "0.80", "--tail-renorm"], sub30),
        "ab_no_renorm": (["--dflash2-conf-cut", "auto", "--cache-bias-from-rank", "2", "--cache-bias", "0.80", "--no-tail-renorm"], sub30),
        "ab_no_confcut": (["--cache-bias-from-rank", "2", "--cache-bias", "0.80", "--tail-renorm"], sub30),
        "ab_dense_q4k": (["--dflash2-conf-cut", "auto", "--dense-requant", "q4_k"], sub30),
    }

    want = [x.strip() for x in args.arms.split(",") if x.strip()]
    if args.ablations:
        for k in ("ab_base_30", "ab_bias035", "ab_bias080", "ab_no_renorm", "ab_no_confcut", "ab_dense_q4k"):
            if k not in want:
                want.append(k)

    existing: dict[str, Any] = {}
    if out_p.exists():
        try:
            existing = json.loads(out_p.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    results_map: dict[str, Any] = {r["arm"]: r for r in existing.get("results", []) if isinstance(r, dict) and "arm" in r}

    with rc.HeavyTaskLock("v6_sealed_120", min_ram_gib=4.0, wait_s=300), GpuLock("v6_sealed_120", wait_s=300):
        for nm in want:
            if nm not in arm_defs:
                print(f"Unknown arm: {nm}", flush=True)
                continue
            extra, tlist = arm_defs[nm]
            results_map[nm] = run_arm(nm, extra, tlist, out_dir)
            out_p.write_text(json.dumps({"results": list(results_map.values())}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
