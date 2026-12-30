#!/usr/bin/env python3
"""Polite native build of FastlyPolyStrata V6 (sm_89 RTX 4060 Ti + native sm89-8g-wddm-32g tier).

Preserves v5.0-baseline_strata-poly.exe untouched!
Holds HeavyTaskLock + GpuLock, runs at BelowNormal priority, builds with -j 2 per AGENTS.md.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

WS = Path(r"c:\Users\Yrik2\Downloads\YMI\Fastlylocalai")
sys.path.insert(0, str(WS / "scratch"))
sys.path.insert(0, str(WS / "scratch" / "nemochonk_exp"))

import resource_coordinator as rc
from gpu_lock import GpuLock

SRC = WS / "scratch" / "fastly_polystrata_v5" / "engine"
BLD = WS / "scratch" / "fastly_polystrata_v5" / "build_sm89_v6"
ACTIVE_BIN = WS / "scratch" / "fastly_polystrata_v5" / "bin" / "strata-poly.exe"
BACKUP_BIN = WS / "scratch" / "bin_backup" / "fastly_polystrata_v6_sm89.exe"
BUILD_JSON = WS / "scratch" / "fastly_polystrata_v5" / "bin" / "BUILD.json"
VCVARS = r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
BELOW_NORMAL = 0x00004000


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main() -> int:
    rc.lower_own_priority()
    t0 = time.perf_counter()
    bat_file = WS / "scratch" / "build_v6_sm89.bat"
    bat_file.write_text(
        "@echo off\r\n"
        f'call "{VCVARS}" || exit /b 1\r\n'
        f'cmake -S "{SRC}" -B "{BLD}" -G Ninja '
        f'-DCMAKE_BUILD_TYPE=Release '
        f'-DSTRATA_ENABLE_CUDA=ON '
        f'-DCMAKE_CUDA_ARCHITECTURES=89 '
        f'-DSTRATA_WINDOW_MAX_T=16 '
        f'-DSTRATA_PORTABLE=OFF '
        f'-DSTRATA_BUILD_TESTS=OFF '
        f'-DSTRATA_POLY_MINIMAL_UPSTREAM=ON '
        f'-DSTRATA_POLY_NVCC_THREADS=2 || exit /b 1\r\n'
        f'cmake --build "{BLD}" --target strata-poly -j 2 || exit /b 1\r\n',
        encoding="utf-8",
    )
    print("[build_v6] Building strata-poly (sm_89, sm89-8g-wddm-32g tier, WINDOW_MAX_T=16, -j 2, BelowNormal)...", flush=True)
    log_p = WS / "scratch" / "build_v6_sm89.log"
    with rc.HeavyTaskLock("build_fastly_v6_sm89", min_ram_gib=4.0, wait_s=300), GpuLock("build_fastly_v6_sm89", wait_s=300):
        proc = subprocess.Popen(
            ["cmd.exe", "/c", str(bat_file)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace",
            creationflags=BELOW_NORMAL | getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        wd = rc.RamWatchdog(proc, crit_ram_gib=1.2, crit_commit_gib=1.5).start()
        try:
            assert proc.stdout is not None
            with log_p.open("w", encoding="utf-8", errors="replace") as lf:
                for ln in proc.stdout:
                    lf.write(ln)
                    s = ln.rstrip()
                    if s and (s.startswith("[") or "error" in s.lower() or "Strata:" in s or "LINK" in s or "Built target" in s or "fatal" in s.lower()):
                        print(s, flush=True)
            ret = proc.wait()
        finally:
            wd.stop()

    wall = round(time.perf_counter() - t0, 1)
    built = BLD / "strata-poly.exe"
    if ret == 0 and built.exists():
        BACKUP_BIN.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(built, BACKUP_BIN)
        shutil.copy2(built, ACTIVE_BIN)
        digest = sha256_file(ACTIVE_BIN)
        BUILD_JSON.write_text(json.dumps({
            "source": "fastly-local-build",
            "version": "6.0.0-fastly",
            "archs": [89],
            "cuda_tier": "sm89-8g-wddm-32g",
            "vision": "gpu",
            "platform": "windows-x64",
            "polystrata": "v0.2.20-poly.18+fastly-v6",
            "window_max_t": 16,
            "cuda": "13.4",
            "toolkit": 13,
            "cuda_version": "13.4.59",
            "sha256": digest,
            "bytes": ACTIVE_BIN.stat().st_size,
        }, indent=2), encoding="utf-8")
        print(f"[build_v6] SUCCESS in {wall}s -> {ACTIVE_BIN} ({ACTIVE_BIN.stat().st_size / 1048576:.1f} MiB, sha256={digest[:12]})", flush=True)
        return 0
    print(f"[build_v6] FAILED rc={ret} after {wall}s (built exists={built.exists()})", flush=True)
    return ret or 1


if __name__ == "__main__":
    raise SystemExit(main())
