#!/usr/bin/env python3
"""Direct AB comparison of 1920x1080 Computer Use latency: Legacy Full-Frame vs V6 FastVisionRouter."""
from __future__ import annotations

import argparse
import base64
import io
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

WS = Path(r"c:\Users\Yrik2\Downloads\YMI\Fastlylocalai")
sys.path.insert(0, str(WS / "scratch"))
sys.path.insert(0, str(WS / "scratch" / "nemochonk_exp"))
sys.path.insert(0, str(WS / "scratch" / "v6_computer_use"))

import resource_coordinator as rc
from gpu_lock import GpuLock
import bench_computer_use_engines as bcu
import test_fastly_v5_e2e as e2e
from fast_vision_router import FastVisionRouter
import bench_noca_50 as b50


def _decode_data_url(url: str) -> Image.Image:
    _, _, b64 = url.partition(",")
    return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=str(b50.DEFAULT_BIN))
    ap.add_argument("--out", default=str(WS / "scratch" / "neon_mega_results" / "v6_vision_ab.json"))
    args = ap.parse_args()

    rc.lower_own_priority()
    exe = Path(args.bin)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    router = FastVisionRouter()
    scenarios = [s for s in bcu.build_scenarios() if s["id"] != "multistep_fix"]

    report: dict[str, Any] = {"bin": str(exe), "arms": {}}
    with rc.HeavyTaskLock("v6_vision_ab", min_ram_gib=4.0, wait_s=300), GpuLock("v6_vision_ab", wait_s=300):
        for arm_name, max_vis_tok, prefill_bias, mode in [
            ("legacy_full_1920", 2048, 0.0, "full"),
            ("v6_dyn1280_pb05", 1024, 0.5, "dyn1280"),
            ("v6_local_crop_pb05", 1024, 0.5, "crop"),
        ]:
            print(f"\n=== Vision AB [{arm_name}] ===", flush=True)
            proc, fh = b50.start_v6_cu_server(exe, 600, max_vis_tok, prefill_bias, out_p.parent / f"visab_{arm_name}.srv.log")
            wd = rc.RamWatchdog(proc, crit_ram_gib=1.2, crit_commit_gib=1.5).start()
            items = []
            try:
                # Warm vision once so all arms measure steady hot encoder latency (not cold spawn)
                warm_im = _decode_data_url(scenarios[0]["image_url"])
                warm_pay = router.prepare_payload(warm_im, max_dim=640)
                e2e._chat_stream([{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": warm_pay.image_data_url}},
                    {"type": "text", "text": "Reply OK"},
                ]}], max_tokens=8, reasoning="none")

                for sc in scenarios:
                    im = _decode_data_url(sc["image_url"])
                    box = sc["target_bbox"]
                    if mode == "full":
                        pay = router.prepare_payload(im, max_dim=1920)
                    elif mode == "dyn1280":
                        pay = router.prepare_payload(im, max_dim=1280)
                    else:
                        roi = (max(0, box[0] - 160), max(0, box[1] - 120), min(im.width, box[2] + 160), min(im.height, box[3] + 120))
                        pay = router.prepare_payload(im, roi=roi, max_dim=1024, margin=24)
                    t0 = time.perf_counter()
                    r = e2e._chat_stream([{"role": "user", "content": [
                        {"type": "image_url", "image_url": {"url": pay.image_data_url}},
                        {"type": "text", "text": sc["prompt"]},
                    ]}], max_tokens=96, reasoning="none", temperature=0.0)
                    lat = round(time.perf_counter() - t0, 3)
                    obj = b50._parse_json(r["content"])
                    gx, gy = router.map_to_screen(float(obj.get("x", -999)), float(obj.get("y", -999)), pay)
                    hit = b50._point_in_box(gx, gy, box, pad=24)
                    items.append({
                        "id": sc["id"], "lat_s": lat, "ttft_s": r["ttft_s"],
                        "est_img_tok": pay.est_tokens, "pt": r["prompt_tokens"],
                        "hit": hit, "pred": [gx, gy],
                    })
                    print(f"  [{sc['id']:16s}] lat={lat:5.2f}s ttft={r['ttft_s']:5.2f}s pt={r['prompt_tokens']:4d} hit={hit}", flush=True)
            finally:
                wd.stop()
                e2e.stop_v5_server(proc, fh)
            lats = [x["lat_s"] for x in items]
            hits = sum(1 for x in items if x["hit"])
            report["arms"][arm_name] = {
                "hits": f"{hits}/{len(items)}",
                "med_lat_s": round(statistics.median(lats), 3) if lats else 0.0,
                "avg_lat_s": round(statistics.mean(lats), 3) if lats else 0.0,
                "items": items,
            }
            out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
