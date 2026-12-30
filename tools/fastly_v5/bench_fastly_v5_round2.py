#!/usr/bin/env python3
"""FastlyPolyStrata v5 Round 2: combine winning flags + test --defer-rank & --dense-requant q4_k."""
from __future__ import annotations

import json
import sys
from pathlib import Path

WS = Path(r"c:\Users\Yrik2\Downloads\YMI\Fastlylocalai")
sys.path.insert(0, str(WS / "scratch"))
sys.path.insert(0, str(WS / "scratch" / "nemochonk_exp"))
sys.path.insert(0, str(WS / "scratch" / "fastly_polystrata_v5" / "terminal" / "tools"))
import resource_coordinator as rc
from gpu_lock import GpuLock
import bench_fastly_v5_70plus as b5
import global_engine_bench as geb
import strata_tokenizer  # type: ignore

DFLASH2_DIR = WS / "scratch" / "models" / "dflash2_qwen4"
LOOP_V4_DIR = WS / "scratch" / "models" / "looped_qwen4_v4_t3"
POLY_PROF = WS / "scratch" / "fastly_polystrata_v5" / "bin" / "qwen4exp-40x256.prof"
DRAFT_VOCAB_CYR = WS / "scratch" / "fastly_polystrata_v5" / "terminal" / "data" / "draft_vocab_cyrillic.bin"


def main() -> int:
    rc.lower_own_priority()
    exe = b5.DEFAULT_EXE
    model = b5.VENUS_MODEL
    out_p = WS / "scratch" / "neon_mega_results" / "fastly_v5_round2.json"
    log_dir = out_p.parent / "fastly_v5_round2_logs"
    tk = strata_tokenizer.Tokenizer.from_dir(str(b5.VENUS_TOK_DIR))
    chosen = [p for p in geb.PROMPTS if p[0] in ("rust", "python", "ru_tech", "json_schema")]
    tok_prompts = []
    for nm, txt, mx in chosen:
        wrapped = f"<|im_start|>user\n{txt}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
        ids = tk.encode(wrapped, parse_special=True)
        tok_prompts.append((nm, ",".join(str(i) for i in ids), mx))

    prof = ["--expert-profile", str(POLY_PROF)]
    vcyr = ["--draft-vocab-file", str(DRAFT_VOCAB_CYR)]
    df2 = ["--dflash2", str(DFLASH2_DIR), "--draft-head-q4", "--draft-screen"]
    base = ["--kv", "nvfp4", "--hc-fp8", "--vram-pool", "--window", "8", "--snap-dtype", "bf16"]

    specs = [
        {
            "name": "r2_clean_bf16_cyr_sw32",
            "notes": "Zero routing bias: nvfp4 + bf16snap + conf-cut auto + cyrillic + expert-swaps 32",
            "quality_impact": "nvfp4_kv_hcfp8_bf16snap",
            "args": base + ["--dflash2-conf-cut", "auto", "--expert-swaps", "32"] + df2 + vcyr + prof,
        },
        {
            "name": "r2_clean_defer4",
            "notes": "Expert Deferral (--defer-rank 4): overlaps cold tail CPU misses with next GPU layer",
            "quality_impact": "approx_overlap_rank4",
            "args": base + ["--dflash2-conf-cut", "auto", "--expert-swaps", "32", "--defer-rank", "4"] + df2 + vcyr + prof,
        },
        {
            "name": "r2_clean_dense_q4k",
            "notes": "Dense requant q4_k (more VRAM experts + lower GDDR6 BW per token) + cyrillic + conf-cut auto",
            "quality_impact": "dense_q4k_requant",
            "args": base + ["--dflash2-conf-cut", "auto", "--expert-swaps", "32", "--dense-requant", "q4_k"] + df2 + vcyr + prof,
        },
        {
            "name": "r2_bias035_cyr_conf_sw32",
            "notes": "Opt-in Balanced Turbo: bias 0.35 (k>=2) + tail-renorm + conf-cut auto + cyrillic + swap32",
            "quality_impact": "opt_in_tail_cache_bias_035",
            "args": base + ["--dflash2-conf-cut", "auto", "--expert-swaps", "32",
                            "--cache-bias-from-rank", "2", "--cache-bias", "0.35", "--tail-renorm"] + df2 + vcyr + prof,
        },
        {
            "name": "r2_bias080_cyr_conf_sw32",
            "notes": "Opt-in Turbo+: bias 0.80 (k>=2) + tail-renorm + conf-cut auto + cyrillic + swap32",
            "quality_impact": "opt_in_tail_cache_bias_080",
            "args": base + ["--dflash2-conf-cut", "auto", "--expert-swaps", "32",
                            "--cache-bias-from-rank", "2", "--cache-bias", "0.80", "--tail-renorm"] + df2 + vcyr + prof,
        },
        {
            "name": "r2_bias035_loop_t2",
            "notes": "Turbo Thinking: Looped-Qwen4 v4 (T=2) + bias 0.35 (k>=2) + tail-renorm + conf-cut auto + cyrillic",
            "quality_impact": "looped_t2_plus_bias_035",
            "args": base + ["--dflash2-conf-cut", "auto", "--expert-swaps", "32",
                            "--cache-bias-from-rank", "2", "--cache-bias", "0.35", "--tail-renorm",
                            "--loop-adapter", str(LOOP_V4_DIR), "--loop-passes", "2"] + df2 + vcyr + prof,
        },
    ]

    results = []
    with rc.HeavyTaskLock("fastly_v5_r2", min_ram_gib=4.0, wait_s=300), GpuLock("fastly_v5_r2", wait_s=300):
        for sp in specs:
            results.append(b5.run_arm(exe, model, sp, tok_prompts, tk, log_dir))
            out_p.write_text(json.dumps({"exe": str(exe), "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
