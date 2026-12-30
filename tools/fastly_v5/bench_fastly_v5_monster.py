#!/usr/bin/env python3
"""FastlyPolyStrata v5 Monster Speed Sweep: pushing T=1 toward 150+ tok/s & Looped-Qwen4 v4 (T=2) toward 90-110+ tok/s!

Tests orthogonal stacks (strictly under HeavyTaskLock + GpuLock, BelowNormal, RamWatchdog):
  1. m_t1_b08_dense_defer:     T=1 + bias 0.80 (k>=2) + dense-requant q4_k + defer-rank 4 + prefill-cache-bias
  2. m_t1_b08_densehead_def:   T=1 + bias 0.80 (k>=2) + dense-requant q4_k+head + defer-rank 4
  3. m_t1_b12_dense_def:       T=1 + bias 1.20 (k>=2) + dense-requant q4_k + defer-rank 4
  4. m_t1_b16_dense_def:       T=1 + bias 1.60 (k>=2) + dense-requant q4_k + defer-rank 4
  5. m_t1_b08_skip005:         T=1 + bias 0.80 (k>=2) + gpu-skip-weight 0.05 + tail-renorm + dense-requant q4_k
  6. m_loop_t2_b08_dense_def:  Looped-Qwen4 v4 (T=2) + bias 0.80 (k>=2) + dense-requant q4_k + defer-rank 4
  7. m_loop_t2_b12_dense_def:  Looped-Qwen4 v4 (T=2) + bias 1.20 (k>=2) + dense-requant q4_k + defer-rank 4
  8. m_loop_t2_b16_densehead:  Looped-Qwen4 v4 (T=2) + bias 1.60 (k>=2) + dense-requant q4_k+head + defer-rank 4
  9. m_loop_t2_b12_skip005:    Looped-Qwen4 v4 (T=2) + bias 1.20 (k>=2) + gpu-skip-weight 0.05 + dense-requant q4_k
 10. m_loop_t2_b08_en_nocut:   Looped-Qwen4 v4 (T=2) + bias 0.80 + draft_vocab_en (no conf-cut) + dense-requant q4_k
"""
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
VOCAB_CYR = WS / "scratch" / "fastly_polystrata_v5" / "terminal" / "data" / "draft_vocab_cyrillic.bin"
VOCAB_EN = WS / "scratch" / "fastly_polystrata_v5" / "terminal" / "data" / "draft_vocab_en.bin"


def main() -> int:
    rc.lower_own_priority()
    exe = b5.DEFAULT_EXE
    model = b5.VENUS_MODEL
    out_p = WS / "scratch" / "neon_mega_results" / "fastly_v5_monster_sweep.json"
    log_dir = out_p.parent / "fastly_v5_monster_logs"
    tk = strata_tokenizer.Tokenizer.from_dir(str(b5.VENUS_TOK_DIR))
    chosen = [p for p in geb.PROMPTS if p[0] in ("rust", "python", "ru_tech", "json_schema")]
    tok_prompts = []
    for nm, txt, mx in chosen:
        wrapped = f"<|im_start|>user\n{txt}<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n"
        ids = tk.encode(wrapped, parse_special=True)
        tok_prompts.append((nm, ",".join(str(i) for i in ids), mx))

    prof = ["--expert-profile", str(POLY_PROF)]
    vcyr = ["--draft-vocab-file", str(VOCAB_CYR)]
    ven = ["--draft-vocab-file", str(VOCAB_EN)]
    df2 = ["--dflash2", str(DFLASH2_DIR), "--draft-head-q4", "--draft-screen"]
    base = ["--kv", "nvfp4", "--hc-fp8", "--vram-pool", "--window", "8", "--snap-dtype", "bf16", "--expert-swaps", "32"]
    loop = ["--loop-adapter", str(LOOP_V4_DIR), "--loop-passes", "2"]

    specs = [
        {
            "name": "m_t1_b08_en_nocut_def4",
            "notes": "T=1 + bias 0.80 + en vocab (no conf-cut) + dense q4_k + defer-rank 4",
            "quality_impact": "bias_080_dense_q4k_defer4",
            "args": base + ["--dense-requant", "q4_k", "--defer-rank", "4",
                            "--cache-bias-from-rank", "2", "--cache-bias", "0.80", "--tail-renorm"] + df2 + ven + prof,
        },
        {
            "name": "m_t1_b08_densehead_def4",
            "notes": "T=1 + bias 0.80 + en vocab + dense q4_k+head + defer-rank 4",
            "quality_impact": "bias_080_densehead_q4k_defer4",
            "args": base + ["--dense-requant", "q4_k+head", "--defer-rank", "4",
                            "--cache-bias-from-rank", "2", "--cache-bias", "0.80", "--tail-renorm"] + df2 + ven + prof,
        },
        {
            "name": "m_t1_b12_dense_def4",
            "notes": "T=1 + bias 1.20 + en vocab + dense q4_k + defer-rank 4",
            "quality_impact": "bias_120_dense_q4k_defer4",
            "args": base + ["--dense-requant", "q4_k", "--defer-rank", "4",
                            "--cache-bias-from-rank", "2", "--cache-bias", "1.20", "--tail-renorm"] + df2 + ven + prof,
        },
        {
            "name": "m_t1_b16_dense_def4",
            "notes": "T=1 + bias 1.60 + en vocab + dense q4_k + defer-rank 4",
            "quality_impact": "bias_160_dense_q4k_defer4",
            "args": base + ["--dense-requant", "q4_k", "--defer-rank", "4",
                            "--cache-bias-from-rank", "2", "--cache-bias", "1.60", "--tail-renorm"] + df2 + ven + prof,
        },
        {
            "name": "m_t1_b08_skip005",
            "notes": "T=1 + bias 0.80 + gpu-skip-weight 0.05 + dense q4_k + defer-rank 4",
            "quality_impact": "bias_080_skip005_dense_q4k",
            "args": base + ["--dense-requant", "q4_k", "--defer-rank", "4",
                            "--gpu-skip-weight", "0.05",
                            "--cache-bias-from-rank", "2", "--cache-bias", "0.80", "--tail-renorm"] + df2 + ven + prof,
        },
        {
            "name": "m_loop_t2_b08_dense_def",
            "notes": "Looped-Qwen4 v4 (T=2) + bias 0.80 + cyr + conf-cut + dense q4_k + defer-rank 4",
            "quality_impact": "loop_t2_bias_080_dense_def4",
            "args": base + ["--dflash2-conf-cut", "auto", "--dense-requant", "q4_k", "--defer-rank", "4",
                            "--cache-bias-from-rank", "2", "--cache-bias", "0.80", "--tail-renorm"] + loop + df2 + vcyr + prof,
        },
        {
            "name": "m_loop_t2_b08_en_nocut",
            "notes": "Looped-Qwen4 v4 (T=2) + bias 0.80 + en (no conf-cut) + dense q4_k + defer-rank 4",
            "quality_impact": "loop_t2_bias_080_dense_def4",
            "args": base + ["--dense-requant", "q4_k", "--defer-rank", "4",
                            "--cache-bias-from-rank", "2", "--cache-bias", "0.80", "--tail-renorm"] + loop + df2 + ven + prof,
        },
        {
            "name": "m_loop_t2_b12_dense_def",
            "notes": "Looped-Qwen4 v4 (T=2) + bias 1.20 + en + dense q4_k + defer-rank 4",
            "quality_impact": "loop_t2_bias_120_dense_def4",
            "args": base + ["--dense-requant", "q4_k", "--defer-rank", "4",
                            "--cache-bias-from-rank", "2", "--cache-bias", "1.20", "--tail-renorm"] + loop + df2 + ven + prof,
        },
        {
            "name": "m_loop_t2_b16_densehead",
            "notes": "Looped-Qwen4 v4 (T=2) + bias 1.60 + en + dense q4_k+head + defer-rank 4",
            "quality_impact": "loop_t2_bias_160_densehead_def4",
            "args": base + ["--dense-requant", "q4_k+head", "--defer-rank", "4",
                            "--cache-bias-from-rank", "2", "--cache-bias", "1.60", "--tail-renorm"] + loop + df2 + ven + prof,
        },
        {
            "name": "m_loop_t2_b12_skip005",
            "notes": "Looped-Qwen4 v4 (T=2) + bias 1.20 + gpu-skip-weight 0.05 + en + dense q4_k + defer-rank 4",
            "quality_impact": "loop_t2_bias_120_skip005_dense",
            "args": base + ["--dense-requant", "q4_k", "--defer-rank", "4", "--gpu-skip-weight", "0.05",
                            "--cache-bias-from-rank", "2", "--cache-bias", "1.20", "--tail-renorm"] + loop + df2 + ven + prof,
        },
    ]

    results = []
    with rc.HeavyTaskLock("fastly_v5_monster", min_ram_gib=4.0, wait_s=300), GpuLock("fastly_v5_monster", wait_s=300):
        for sp in specs:
            results.append(b5.run_arm(exe, model, sp, tok_prompts, tk, log_dir))
            out_p.write_text(json.dumps({"exe": str(exe), "results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
