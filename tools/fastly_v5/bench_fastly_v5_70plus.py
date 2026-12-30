#!/usr/bin/env python3
"""FastlyPolyStrata v5 (sm_89 + WINDOW_MAX_T=16 + CUDA 13.4 + Fastly Governor) 70+ tok/s & Looped-Qwen4 v4 benchmark.

Runs identical 4 unique prompts (rust, python, ru_tech, json_schema; 512 tok each) on
Agent-Venus-35BA3B-Heretic-max-Q4_K_M.gguf strictly under HeavyTaskLock + GpuLock (BelowNormal, RamWatchdog).
"""
from __future__ import annotations

import argparse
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
sys.path.insert(0, str(WS / "scratch" / "fastly_polystrata_v5" / "terminal" / "tools"))

import resource_coordinator as rc
from gpu_lock import GpuLock
import bench_vs_strata as bvs
import global_engine_bench as geb
import strata_tokenizer  # type: ignore

DEFAULT_EXE = WS / "scratch" / "fastly_polystrata_v5" / "bin" / "strata-poly.exe"
POLY_PROF = WS / "scratch" / "fastly_polystrata_v5" / "bin" / "qwen4exp-40x256.prof"
VENUS_MODEL = WS / "scratch" / "models" / "agent_venus_heretic_max" / "Agent-Venus-35BA3B-Heretic-max-Q4_K_M.gguf"
VENUS_TOK_DIR = WS / "scratch" / "models" / "agent_venus_heretic_max" / "tokenizer"
DFLASH2_DIR = WS / "scratch" / "models" / "dflash2_qwen4"
LOOP_V4_DIR = WS / "scratch" / "models" / "looped_qwen4_v4_t3"
DRAFT_VOCAB = WS / "scratch" / "fastly_polystrata_v5" / "terminal" / "data" / "draft_vocab.bin"
DRAFT_VOCAB_CYR = WS / "scratch" / "fastly_polystrata_v5" / "terminal" / "data" / "draft_vocab_cyrillic.bin"
CUDA_BIN = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\x64"
BELOW_NORMAL = 0x00004000


def decode_tail_sample(tk: Any, stdout_text: str) -> str:
    """Decode the last prompt's generated token IDs for sanity verification."""
    tok_lines = [ln.strip() for ln in (stdout_text or "").splitlines() if ln.strip().startswith("TOK ")]
    if not tok_lines:
        return ""
    ids = []
    for ln in tok_lines[-80:]:
        parts = ln.split()
        if len(parts) >= 2 and parts[1].lstrip("-").isdigit():
            ids.append(int(parts[1]))
    try:
        return tk.decode(ids)[:260]
    except Exception:
        return ""


def run_arm(
    exe: Path,
    model: Path,
    spec: dict[str, Any],
    tok_prompts: list[tuple[str, str, int]],
    tk: Any,
    log_dir: Path,
) -> dict[str, Any]:
    log_dir.mkdir(parents=True, exist_ok=True)
    name = spec["name"]
    res: dict[str, Any] = {
        "arm": name,
        "exe": str(exe),
        "notes": spec.get("notes", ""),
        "quality_impact": spec.get("quality_impact", "none"),
        "ok": False,
        "prompts": {},
    }
    env = os.environ.copy()
    env["PATH"] = CUDA_BIN + os.pathsep + env.get("PATH", "")
    env.setdefault("FASTLY_GOVERNOR", "auto")
    env.update(spec.get("env", {}))

    cmd_base = [
        str(exe), "--model", str(model), "--serve",
        "--max-context", "16384", "--threads", "6", "--vram-reserve-mib", "512",
        "--ple-direct",
    ] + spec["args"]

    log_p = log_dir / f"{name}.stderr.log"
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd_base, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, env=env, creationflags=BELOW_NORMAL | getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    wd = rc.RamWatchdog(proc, crit_ram_gib=1.2, crit_commit_gib=1.5).start()
    probe = bvs.UxProbe(proc.pid)
    gsamp = geb.GpuSampler(1.0)
    probe.start()
    gsamp.start()
    try:
        lines = [f"GEN {mx} {ids}" for _, ids, mx in tok_prompts] + ["QUIT"]
        out, err = proc.communicate(input="\n".join(lines) + "\n", timeout=480)
    except Exception as exc:
        proc.kill()
        out, err = "", f"ERR: {exc}"
    finally:
        wd.stop()
        last_ux = probe.summary()
        last_gpu = gsamp.summary()

    wall = round(time.perf_counter() - t0, 2)
    log_p.write_text((err or "") + "\n---STDOUT_TAIL---\n" + (out or "")[-4000:], encoding="utf-8", errors="replace")

    if proc.returncode != 0:
        res["error"] = f"rc={proc.returncode}: {(err or '')[-450:].replace(chr(10), ' ')}"
        print(f"[{name:26s}] FAIL: {res['error'][:200]}", flush=True)
        return res

    m_gov = re.search(r"fastly-v5 governor:.*", err or "")
    m_ld = re.search(r"loaded in ([0-9.]+)\s*s;\s*(\d+)\s+of\s+(?:10240|10496)", err or "")
    m_tmac = re.search(r"cold T-MAC LUT handled (\d+) of (\d+)", err or "")
    load_s = float(m_ld.group(1)) if m_ld else None
    gpu_exps = int(m_ld.group(2)) if m_ld else None

    matches = re.findall(
        r"strata serve:\s+prompt\s+(\d+)\s+tokens\s*=.*?\(([0-9.]+)\s+tok/s\),\s+(\d+)\s+generated\s+in\s+([0-9.]+)\s*ms\s*\(([0-9.]+)\s+tok/s\)(?:,\s*drafts accepted\s+(\d+)\s+of\s+(\d+))?",
        err or "",
    )
    vals: list[float] = []
    acc_rates: list[float] = []
    for idx, (pname, _, _) in enumerate(tok_prompts):
        if idx < len(matches):
            pt, pf, gt, gms, dec, da, dt = matches[idx]
            dval = float(dec)
            vals.append(dval)
            arate = round(100.0 * int(da) / int(dt), 1) if (da and dt and int(dt) > 0) else None
            if arate is not None:
                acc_rates.append(arate)
            res["prompts"][pname] = {
                "pt": int(pt), "ct": int(gt), "prefill_tps": float(pf), "decode_tps": dval,
                "drafts_accepted": f"{da}/{dt}" if da else None, "accept_pct": arate,
            }

    if vals:
        res.update({
            "ok": True,
            "wall_s": wall,
            "load_s": load_s,
            "gpu_experts": gpu_exps,
            "governor_line": m_gov.group(0).strip() if m_gov else None,
            "tmac_line": m_tmac.group(0).strip() if m_tmac else None,
            "mean_tps": round(statistics.mean(vals), 2),
            "median_tps": round(statistics.median(vals), 2),
            "max_tps": round(max(vals), 2),
            "avg_accept_pct": round(statistics.mean(acc_rates), 1) if acc_rates else None,
            "tail_sample": decode_tail_sample(tk, out or ""),
            "ux": last_ux,
            "gpu": last_gpu,
        })
        print(
            f"[{name:26s}] load={str(load_s):>4s}s exps={str(gpu_exps):>4s} "
            f"mean={res['mean_tps']:5.2f} med={res['median_tps']:5.2f} max={res['max_tps']:5.2f} "
            f"acc={str(res['avg_accept_pct']):>5s}% | pwr={last_gpu.get('power_avg_w','-')}W "
            f"ramMin={last_ux.get('ram_free_min_gib','-')}G vramMin={last_gpu.get('vram_free_min_mib','-')}M frz50={last_ux.get('freezes_gt_50ms','-')}",
            flush=True,
        )
    else:
        res["error"] = "no serve timing lines matched; check stderr log"
        print(f"[{name:26s}] NO_MATCH", flush=True)
    time.sleep(2.0)
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default=str(DEFAULT_EXE))
    ap.add_argument("--model", default=str(VENUS_MODEL))
    ap.add_argument("--out", default=str(WS / "scratch" / "neon_mega_results" / "fastly_v5_sm89_70plus.json"))
    ap.add_argument("--only", default="", help="Comma-separated arm names to run")
    args = ap.parse_args()

    rc.lower_own_priority()
    exe = Path(args.exe)
    model = Path(args.model)
    out_p = Path(args.out)
    log_dir = out_p.parent / (out_p.stem + "_logs")

    tk = strata_tokenizer.Tokenizer.from_dir(str(VENUS_TOK_DIR))
    chosen = [p for p in geb.PROMPTS if p[0] in ("rust", "python", "ru_tech", "json_schema")]
    tok_prompts = []
    for nm, txt, mx in chosen:
        wrapped = f"<|im_start|>user\n{txt}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
        ids = tk.encode(wrapped, parse_special=True)
        tok_prompts.append((nm, ",".join(str(i) for i in ids), mx))

    prof = ["--expert-profile", str(POLY_PROF)] if POLY_PROF.exists() else []
    vcur = ["--draft-vocab-file", str(DRAFT_VOCAB)] if DRAFT_VOCAB.exists() else []
    vcyr = ["--draft-vocab-file", str(DRAFT_VOCAB_CYR)] if DRAFT_VOCAB_CYR.exists() else []
    DRAFT_VOCAB_EN = WS / "scratch" / "fastly_polystrata_v5" / "terminal" / "data" / "draft_vocab_en.bin"
    ven = ["--draft-vocab-file", str(DRAFT_VOCAB_EN)] if DRAFT_VOCAB_EN.exists() else []
    df2 = ["--dflash2", str(DFLASH2_DIR), "--draft-head-q4", "--draft-screen"]

    specs: list[dict[str, Any]] = [
        {
            "name": "v5_w8_q4_lossless",
            "notes": "Native sm_89 CUDA 13.4 + lossless q4_0 KV + DFlash2 w=8 + draft_vocab",
            "quality_impact": "lossless_q4_kv",
            "args": ["--kv", "q4_0", "--vram-pool", "--window", "8"] + df2 + vcur + prof,
        },
        {
            "name": "v5_w8_nvfp4_vcur",
            "notes": "Native sm_89 CUDA 13.4 + nvfp4 + hc-fp8 + DFlash2 w=8 + draft_vocab (apples-to-apples vs prebuilt 55.45)",
            "quality_impact": "nvfp4_kv_hcfp8",
            "args": ["--kv", "nvfp4", "--hc-fp8", "--vram-pool", "--window", "8"] + df2 + vcur + prof,
        },
        {
            "name": "v5_w8_nvfp4_screen_only",
            "notes": "Native sm_89 + nvfp4 + hc-fp8 + DFlash2 w=8 + --draft-screen ONLY (no --draft-head-q4 -> 2-bit shortlist active!)",
            "quality_impact": "nvfp4_kv_hcfp8",
            "args": ["--kv", "nvfp4", "--hc-fp8", "--vram-pool", "--window", "8",
                     "--dflash2", str(DFLASH2_DIR), "--draft-screen"] + vcur + prof,
        },
        {
            "name": "v5_w8_nvfp4_bf16snap",
            "notes": "Native sm_89 + nvfp4 + hc-fp8 + DFlash2 w=8 + --snap-dtype bf16 (half rollback snapshot VRAM)",
            "quality_impact": "nvfp4_kv_hcfp8_bf16snap",
            "args": ["--kv", "nvfp4", "--hc-fp8", "--vram-pool", "--window", "8", "--snap-dtype", "bf16"] + df2 + vcur + prof,
        },
        {
            "name": "v5_w8_nvfp4_en_vocab",
            "notes": "Native sm_89 + nvfp4 + hc-fp8 + DFlash2 w=8 + compact draft_vocab_en.bin (40.5K, -62% draft head!)",
            "quality_impact": "nvfp4_kv_hcfp8",
            "args": ["--kv", "nvfp4", "--hc-fp8", "--vram-pool", "--window", "8"] + df2 + ven + prof,
        },
        {
            "name": "v5_w8_nvfp4_conf_en",
            "notes": "Native sm_89 + nvfp4 + hc-fp8 + DFlash2 w=8 + conf-cut auto + draft_vocab_en.bin",
            "quality_impact": "nvfp4_kv_hcfp8",
            "args": ["--kv", "nvfp4", "--hc-fp8", "--vram-pool", "--window", "8", "--dflash2-conf-cut", "auto"] + df2 + ven + prof,
        },
        {
            "name": "v5_w8_nvfp4_cyr",
            "notes": "Native sm_89 + nvfp4 + hc-fp8 + DFlash2 w=8 + conf-cut auto + draft_vocab_cyrillic (RU+EN)",
            "quality_impact": "nvfp4_kv_hcfp8",
            "args": ["--kv", "nvfp4", "--hc-fp8", "--vram-pool", "--window", "8", "--dflash2-conf-cut", "auto"] + df2 + vcyr + prof,
        },
        {
            "name": "v5_w8_nvfp4_ramexp14g",
            "notes": "Native sm_89 + nvfp4 + DFlash2 w=8 + --ram-experts-mib 14500",
            "quality_impact": "nvfp4_kv_hcfp8",
            "args": ["--kv", "nvfp4", "--hc-fp8", "--vram-pool", "--window", "8", "--ram-experts-mib", "14500"] + df2 + ven + prof,
        },
        {
            "name": "v5_w8_nvfp4_coldlut",
            "notes": "Native sm_89 + nvfp4 + DFlash2 w=8 + --cold-lut (AVX-512 T-MAC CPU experts, heap 11 GiB)",
            "quality_impact": "nvfp4_kv_hcfp8",
            "args": ["--kv", "nvfp4", "--hc-fp8", "--vram-pool", "--window", "8",
                     "--cold-lut", "--cold-lut-cache", "off", "--ram-experts-mib", "11264"] + df2 + ven + prof,
        },
        {
            "name": "v5_w8_nvfp4_swap32",
            "notes": "Native sm_89 + nvfp4 + DFlash2 w=8 + --expert-swaps 32 + --snap-dtype bf16 + draft_vocab_en",
            "quality_impact": "nvfp4_kv_hcfp8_bf16snap",
            "args": ["--kv", "nvfp4", "--hc-fp8", "--vram-pool", "--window", "8", "--snap-dtype", "bf16",
                     "--expert-swaps", "32"] + df2 + ven + prof,
        },
        {
            "name": "v5_w8_turbo_bias035",
            "notes": "Opt-in Turbo: nvfp4 + w=8 + cache-bias-from-rank 2 --cache-bias 0.35 --tail-renorm (top-2 unbiased)",
            "quality_impact": "opt_in_tail_cache_bias",
            "args": ["--kv", "nvfp4", "--hc-fp8", "--vram-pool", "--window", "8", "--snap-dtype", "bf16",
                     "--cache-bias-from-rank", "2", "--cache-bias", "0.35", "--tail-renorm"] + df2 + ven + prof,
        },
        {
            "name": "v5_w8_turbo_bias08",
            "notes": "Opt-in Turbo+: nvfp4 + w=8 + cache-bias-from-rank 2 --cache-bias 0.80 --tail-renorm (top-2 unbiased)",
            "quality_impact": "opt_in_tail_cache_bias",
            "args": ["--kv", "nvfp4", "--hc-fp8", "--vram-pool", "--window", "8", "--snap-dtype", "bf16",
                     "--cache-bias-from-rank", "2", "--cache-bias", "0.80", "--tail-renorm"] + df2 + ven + prof,
        },
        {
            "name": "v5_w8_loop_t2",
            "notes": "Thinking Mode: Agent-Venus + DFlash2 w=8 + Looped-Qwen4 v4 (T=2 passes)",
            "quality_impact": "looped_qwen4_t2_reasoning_boost",
            "args": ["--kv", "nvfp4", "--hc-fp8", "--vram-pool", "--window", "8", "--dflash2-conf-cut", "auto",
                     "--loop-adapter", str(LOOP_V4_DIR), "--loop-passes", "2"] + df2 + vcyr + prof,
        },
        {
            "name": "v5_w8_loop_t2_cd025",
            "notes": "Thinking Mode+: Agent-Venus + DFlash2 w=8 + Looped-Qwen4 v4 (T=2 + LoopCD-Hidden 0.25)",
            "quality_impact": "looped_qwen4_t2_loopcd",
            "args": ["--kv", "nvfp4", "--hc-fp8", "--vram-pool", "--window", "8", "--dflash2-conf-cut", "auto",
                     "--loop-adapter", str(LOOP_V4_DIR), "--loop-passes", "2", "--loopcd-hidden", "0.25"] + df2 + vcyr + prof,
        },
        {
            "name": "v5_w8_loop_t3",
            "notes": "Deep Thinking Mode: Agent-Venus + DFlash2 w=8 + Looped-Qwen4 v4 (T=3 passes)",
            "quality_impact": "looped_qwen4_t3_reasoning_boost",
            "args": ["--kv", "nvfp4", "--hc-fp8", "--vram-pool", "--window", "8", "--dflash2-conf-cut", "auto",
                     "--loop-adapter", str(LOOP_V4_DIR), "--loop-passes", "3"] + df2 + vcyr + prof,
        },
    ]

    if args.only:
        want = {x.strip() for x in args.only.split(",") if x.strip()}
        specs = [s for s in specs if s["name"] in want]

    results = []
    with rc.HeavyTaskLock("fastly_v5_70plus", min_ram_gib=4.0, wait_s=300), GpuLock("fastly_v5_70plus", wait_s=300):
        for sp in specs:
            results.append(run_arm(exe, model, sp, tok_prompts, tk, log_dir))
            out_p.write_text(
                json.dumps({"exe": str(exe), "model": str(model), "results": results}, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
    print(f"\nSaved: {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
