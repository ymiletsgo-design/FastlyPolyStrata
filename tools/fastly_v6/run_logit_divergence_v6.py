#!/usr/bin/env python3
"""Measure token-level probability/logit distribution divergence via `strata-poly --top-probs 10`.

Compares every approximate optimization strictly against `pure` (bias=0.0, q4_0 KV, no dense requant, no conf-cut)
on teacher-forced identical token sequences (--follow) across 5 diverse prompts (rust, python, ru_tech, math, json).
Reports:
  - top-1 agreement %
  - top-5 overlap %
  - KL(P_pure || P_arm) over truncated renormalized top-10 support
  - TV distance 0.5 * sum |p - q|
  - max |p_top1 - q_top1|
"""
from __future__ import annotations

import json
import math
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

WS = Path(r"c:\Users\Yrik2\Downloads\YMI\Fastlylocalai")
sys.path.insert(0, str(WS / "scratch"))
sys.path.insert(0, str(WS / "scratch" / "nemochonk_exp"))
sys.path.insert(0, str(WS / "scratch" / "fastly_polystrata_v5" / "terminal" / "tools"))

import resource_coordinator as rc
from gpu_lock import GpuLock
import strata_tokenizer  # type: ignore

EXE = WS / "scratch" / "fastly_polystrata_v5" / "bin" / "strata-poly.exe"
MODEL = WS / "scratch" / "models" / "agent_venus_heretic_max" / "Agent-Venus-35BA3B-Heretic-max-Q4_K_M.gguf"
TOK_DIR = WS / "scratch" / "models" / "agent_venus_heretic_max" / "tokenizer"
PROF = WS / "scratch" / "fastly_polystrata_v5" / "bin" / "qwen4exp-40x256.prof"
DFLASH2 = WS / "scratch" / "models" / "dflash2_qwen4"
LOOP_V4 = WS / "scratch" / "models" / "looped_qwen4_v4_t3"
VOCAB_CYR = WS / "scratch" / "fastly_polystrata_v5" / "terminal" / "data" / "draft_vocab_cyrillic.bin"
CUDA_BIN = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\x64"
BELOW_NORMAL = 0x00004000

PROMPTS = [
    ("rust", "Write a short idiomatic Rust function `pub fn clamp_u64(x: u64, lo: u64, hi: u64) -> u64`."),
    ("python", "Write a Python function `binary_search(a, target)` returning index or -1."),
    ("ru_tech", "Объясни на русском в двух предложениях, зачем хранить таблицу энграмм на SSD."),
    ("math", "Compute 7^5 mod 13 step by step and end with ANSWER: <int>."),
    ("json", 'Return ONLY JSON: {"engine":"v6","speed_tps":113.9,"freezes":0}'),
]


def parse_top_lines(stderr_text: str) -> list[dict[int, float]]:
    steps: list[dict[int, float]] = []
    for ln in (stderr_text or "").splitlines():
        if ln.startswith("top "):
            d: dict[int, float] = {}
            for tok in ln.split()[1:]:
                if ":" in tok:
                    tid_s, p_s = tok.split(":", 1)
                    try:
                        d[int(tid_s)] = float(p_s)
                    except ValueError:
                        pass
            if d:
                steps.append(d)
    return steps


def run_once(prompt_ids: list[int], extra_args: list[str], *, follow_ids: list[int] | None = None, max_new: int = 32) -> tuple[list[int], list[dict[int, float]]]:
    env = os.environ.copy()
    env["PATH"] = CUDA_BIN + os.pathsep + env.get("PATH", "")
    env["FASTLY_GOVERNOR"] = "auto"
    env["STRATA_FREEZE_EXPERTS"] = "1"
    cmd = [
        str(EXE), "--model", str(MODEL), "--max-context", "4096",
        "--threads", "6", "--vram-reserve-mib", "512", "--ple-direct",
        "--vram-pool", "--window", "1", "--temp", "0",
        "--tokens", ",".join(str(i) for i in prompt_ids),
        "--max-new", str(len(follow_ids) if follow_ids else max_new),
        "--top-probs", "10",
        "--expert-profile", str(PROF),
    ] + extra_args
    if follow_ids:
        cmd += ["--follow", ",".join(str(i) for i in follow_ids)]
    r = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
        env=env, timeout=240, creationflags=BELOW_NORMAL | getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if r.returncode != 0:
        raise RuntimeError(f"rc={r.returncode}: {(r.stderr or '')[-400:]}")
    out_line = (r.stdout or "").strip().splitlines()[-1] if (r.stdout or "").strip() else ""
    gen_ids = [int(x) for x in out_line.split(",") if x.strip().lstrip("-").isdigit()]
    return gen_ids, parse_top_lines(r.stderr)


def compare_dists(base: list[dict[int, float]], other: list[dict[int, float]]) -> dict[str, float]:
    n = min(len(base), len(other))
    if n == 0:
        return {"steps": 0}
    top1_eq = 0
    top5_ov = []
    kls = []
    tvs = []
    max_dp = 0.0
    eps = 1e-7
    for i in range(n):
        pb, po = base[i], other[i]
        tb1 = max(pb.items(), key=lambda x: x[1])[0]
        to1 = max(po.items(), key=lambda x: x[1])[0]
        if tb1 == to1:
            top1_eq += 1
        sb5 = {k for k, _ in sorted(pb.items(), key=lambda x: -x[1])[:5]}
        so5 = {k for k, _ in sorted(po.items(), key=lambda x: -x[1])[:5]}
        top5_ov.append(len(sb5 & so5) / max(1, len(sb5)))
        keys = set(pb) | set(po)
        zb = sum(max(pb.get(k, 0.0), eps) for k in keys)
        zo = sum(max(po.get(k, 0.0), eps) for k in keys)
        kl = 0.0
        tv = 0.0
        for k in keys:
            p = max(pb.get(k, 0.0), eps) / zb
            q = max(po.get(k, 0.0), eps) / zo
            kl += p * math.log(p / q)
            tv += 0.5 * abs(p - q)
            max_dp = max(max_dp, abs(pb.get(k, 0.0) - po.get(k, 0.0)))
        kls.append(max(0.0, kl))
        tvs.append(tv)
    return {
        "steps": n,
        "top1_agree_pct": round(100.0 * top1_eq / n, 1),
        "top5_overlap_pct": round(100.0 * statistics.mean(top5_ov), 1),
        "mean_kl_top10": round(statistics.mean(kls), 4),
        "max_kl_top10": round(max(kls), 4),
        "mean_tv": round(statistics.mean(tvs), 4),
        "max_prob_diff": round(max_dp, 4),
    }


def main() -> int:
    rc.lower_own_priority()
    tk = strata_tokenizer.Tokenizer.from_dir(str(TOK_DIR))
    out_p = WS / "scratch" / "neon_mega_results" / "v6_logit_divergence.json"

    arms = [
        ("pure_q4_ref", ["--kv", "q4_0"]),
        ("nvfp4_hcfp8", ["--kv", "nvfp4", "--hc-fp8"]),
        ("only_bias035_renorm", ["--kv", "q4_0", "--cache-bias-from-rank", "2", "--cache-bias", "0.35", "--tail-renorm"]),
        ("only_bias035_no_renorm", ["--kv", "q4_0", "--cache-bias-from-rank", "2", "--cache-bias", "0.35", "--no-tail-renorm"]),
        ("only_bias080_renorm", ["--kv", "q4_0", "--cache-bias-from-rank", "2", "--cache-bias", "0.80", "--tail-renorm"]),
        ("only_dense_q4k", ["--kv", "q4_0", "--dense-requant", "q4_k"]),
        ("fast_stack", ["--kv", "nvfp4", "--hc-fp8", "--snap-dtype", "bf16", "--cache-bias-from-rank", "2", "--cache-bias", "0.80", "--tail-renorm"]),
        ("smart_loop_t2", ["--kv", "nvfp4", "--hc-fp8", "--snap-dtype", "bf16", "--dense-requant", "q4_k",
                           "--cache-bias-from-rank", "2", "--cache-bias", "0.35", "--tail-renorm",
                           "--loop-adapter", str(LOOP_V4), "--loop-passes", "2"]),
        ("deep_loop_t2", ["--kv", "nvfp4", "--hc-fp8", "--snap-dtype", "bf16",
                          "--loop-adapter", str(LOOP_V4), "--loop-passes", "2"]),
    ]

    report: dict[str, Any] = {"prompts": [p[0] for p in PROMPTS], "arms": {}}
    with rc.HeavyTaskLock("v6_logit_div", min_ram_gib=4.0, wait_s=300), GpuLock("v6_logit_div", wait_s=300):
        # Collect reference greedy tokens + top-10 distributions once per prompt
        refs: dict[str, tuple[list[int], list[int], list[dict[int, float]]]] = {}
        for pname, txt in PROMPTS:
            wrapped = f"<|im_start|>user\n{txt}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
            pids = tk.encode(wrapped, parse_special=True)
            gids, tops = run_once(pids, ["--kv", "q4_0"], max_new=32)
            refs[pname] = (pids, gids, tops)
            print(f"[ref {pname:8s}] steps={len(tops)} gen={len(gids)}", flush=True)

        for aname, eargs in arms:
            if aname == "pure_q4_ref":
                report["arms"][aname] = {"summary": {"top1_agree_pct": 100.0, "mean_kl_top10": 0.0, "mean_tv": 0.0}}
                continue
            per_p = {}
            all_t1, all_t5, all_kl, all_tv, all_mp = [], [], [], [], []
            for pname, _ in PROMPTS:
                pids, gids, btops = refs[pname]
                _, otops = run_once(pids, eargs, follow_ids=gids)
                m = compare_dists(btops, otops)
                per_p[pname] = m
                if m.get("steps", 0) > 0:
                    all_t1.append(m["top1_agree_pct"])
                    all_t5.append(m["top5_overlap_pct"])
                    all_kl.append(m["mean_kl_top10"])
                    all_tv.append(m["mean_tv"])
                    all_mp.append(m["max_prob_diff"])
            summ = {
                "top1_agree_pct": round(statistics.mean(all_t1), 1) if all_t1 else 0.0,
                "top5_overlap_pct": round(statistics.mean(all_t5), 1) if all_t5 else 0.0,
                "mean_kl_top10": round(statistics.mean(all_kl), 4) if all_kl else 0.0,
                "mean_tv": round(statistics.mean(all_tv), 4) if all_tv else 0.0,
                "worst_max_prob_diff": round(max(all_mp), 4) if all_mp else 0.0,
            }
            report["arms"][aname] = {"summary": summ, "prompts": per_p}
            out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
            print(
                f"[{aname:24s}] top1={summ['top1_agree_pct']:5.1f}% top5={summ['top5_overlap_pct']:5.1f}% "
                f"KL={summ['mean_kl_top10']:.4f} TV={summ['mean_tv']:.4f} max|dp|={summ['worst_max_prob_diff']:.3f}",
                flush=True,
            )
    print(f"\nSaved: {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
