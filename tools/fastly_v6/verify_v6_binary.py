#!/usr/bin/env python3
"""Verify compiled FastlyPolyStrata V6 binary natively activates sm89-8g-wddm-32g with zero env overrides,
and compare directly AB/BA against the preserved v5.0-baseline binary."""
from __future__ import annotations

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
import bench_v6_io_sub as ios

V5_BIN = WS / "scratch" / "bin_backup" / "v5.0-baseline_strata-poly.exe"
V6_BIN = WS / "scratch" / "fastly_polystrata_v5" / "bin" / "strata-poly.exe"
ENGINE_LOG = WS / "scratch" / "v6_tier_engine.log"

DEEP = ["--dflash2-conf-cut", "auto", "--loop-adapter", str(tu.LOOP_V4), "--loop-passes", "2"]


def main() -> int:
    rc.lower_own_priority()
    out_p = WS / "scratch" / "neon_mega_results" / "v6_binary_verify.json"
    arms = [
        ("v5_pure", V5_BIN, ios.PURE, {}),
        ("v6_pure", V6_BIN, ios.PURE, {}),
        ("v5_fast", V5_BIN, ios.FAST, {}),
        ("v6_fast", V6_BIN, ios.FAST, {}),
        ("v6_fast_pb05", V6_BIN, ios.FAST + ["--prefill-cache-bias", "0.5", "--prefill-cache-bias-max", "4096"], {}),
        ("v5_smart", V5_BIN, ios.SMART, {}),
        ("v6_smart", V6_BIN, ios.SMART, {}),
        ("v6_deep", V6_BIN, DEEP, {}),
    ]
    results: list[dict[str, Any]] = []
    with rc.HeavyTaskLock("v6_bin_verify", min_ram_gib=4.0, wait_s=300), GpuLock("v6_bin_verify", wait_s=300):
        for nm, exe, eargs, eenv in arms:
            print(f"\n=== Verify [{nm}] ({exe.name}) ===", flush=True)
            row: dict[str, Any] = {"arm": nm, "exe": str(exe)}
            proc, fh, load_s = tu.start_arm(exe, nm, eargs, eenv, out_p.parent / f"ver_{nm}.srv.log")
            wd = rc.RamWatchdog(proc, crit_ram_gib=1.2, crit_commit_gib=1.5).start()
            probe = bvs.UxProbe(proc.pid)
            probe.start()
            try:
                e2e._chat_stream([{"role": "user", "content": "Reply OK"}], max_tokens=16, reasoning="none")
                ps = []
                for pid, prompt in tu.PROMPTS:
                    r = e2e._chat_stream([{"role": "user", "content": prompt}], max_tokens=512, reasoning="none", temperature=0.0)
                    ps.append({"id": pid, "tps": r["decode_tps"], "ttft_s": r["ttft_s"]})
                rp = e2e._chat_stream([{"role": "user", "content": tu.PREFILL_4K_PROMPT}], max_tokens=128, reasoning="none", temperature=0.0)
                tps = [x["tps"] for x in ps if x["tps"] > 0]
                eng_txt = ENGINE_LOG.read_text(encoding="utf-8", errors="replace") if ENGINE_LOG.exists() else ""
                prof_line = next((ln.strip() for ln in eng_txt.splitlines() if "CUDA topology:" in ln), "")
                gov_line = next((ln.strip() for ln in eng_txt.splitlines() if "governor:" in ln), "")
                row.update({
                    "status": "ok", "load_s": load_s,
                    "gov_line": gov_line,
                    "profile_line": prof_line,
                    "avg_tps": round(statistics.mean(tps), 2),
                    "med_tps": round(statistics.median(tps), 2),
                    "max_tps": round(max(tps), 2),
                    "prefill_tps": round(rp["prompt_tokens"] / max(rp["ttft_s"], 0.05), 1),
                    "prefill_ttft_s": rp["ttft_s"],
                    "prompts": ps,
                    "ux": probe.summary(),
                })
                print(f"  {gov_line}", flush=True)
                print(f"  {prof_line}", flush=True)
                print(
                    f"  [{nm:14s}] avg={row['avg_tps']:6.2f} med={row['med_tps']:6.2f} max={row['max_tps']:5.1f} "
                    f"| pf={row['prefill_tps']:6.1f} ({row['prefill_ttft_s']}s) | vram={row['ux'].get('vram_free_min_mib','-')}M ram={row['ux'].get('ram_free_min_gib','-')}G frz={row['ux'].get('freezes_gt_50ms','-')}",
                    flush=True,
                )
            finally:
                wd.stop()
                e2e.stop_v5_server(proc, fh)
            results.append(row)
            out_p.write_text(json.dumps({"results": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
