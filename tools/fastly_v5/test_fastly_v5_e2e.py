#!/usr/bin/env python3
"""End-to-end live verification of FastlyLocalAI v5 (FastlyPolyStrata) on Agent-Venus-35BA3B-Heretic-max.

Runs under HeavyTaskLock + GpuLock (BelowNormal, RamWatchdog):
  1. OpenAI API speed + tool calling + Russian/English text sanity
  2. 1920x1080 Computer Use Vision suite (browser_ru, editor_ru, blender_ru, multistep_fix)
     measuring elastic 0.49s GPU vision, total reaction time, coordinate accuracy, OCR, VRAM & freezes
  3. SSD KV Cache persistence & warm reload verification (checks NVMe files written + warm restart)
  4. Unseen 20-task engineering holdout quality gate + false-refusal probes
  5. Optional Looped-Qwen4 v4 (T=2) + Adaptive Recursive Thinking v2 live reasoning check
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

WS = Path(r"c:\Users\Yrik2\Downloads\YMI\Fastlylocalai")
sys.path.insert(0, str(WS / "scratch"))
sys.path.insert(0, str(WS / "scratch" / "nemochonk_exp"))
sys.path.insert(0, str(WS / "scratch" / "adaptive_thinking"))

import resource_coordinator as rc
from gpu_lock import GpuLock
import bench_vs_strata as bvs
import global_engine_bench as geb
import bench_computer_use_engines as bcu
import unseen_holdout_20 as uh20
from adaptive_router import ModelProfile, OpenAICompatibleProvider
from adaptive_router_v2 import AdaptiveRecursiveThinkerV2

PORT = 18399
BASE_URL = f"http://127.0.0.1:{PORT}"
V5_TERM = WS / "scratch" / "fastly_polystrata_v5" / "terminal"
V5_SERVER = V5_TERM / "serve" / "server.py"
V5_LAUNCHER = WS / "scratch" / "start_fastly_v5_venus.ps1"
V5_CFG = WS / "scratch" / "fastly_v5_active_config.json"
BELOW_NORMAL = 0x00004000


def _http_get(url: str, timeout: float = 5.0) -> tuple[int, str]:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.status, r.read().decode("utf-8", errors="replace")


def _chat_stream(
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 512,
    reasoning: str | None = "none",
    tools: list[dict[str, Any]] | None = None,
    temperature: float = 0.0,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": "agent-venus-35ba3b-heretic-max",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if reasoning is not None:
        payload["reasoning_effort"] = reasoning
    if tools:
        payload["tools"] = tools

    req = urllib.request.Request(
        f"{BASE_URL}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    finish = None

    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw in resp:
            ln = raw.decode("utf-8", errors="replace").strip()
            if not ln.startswith("data:"):
                continue
            body = ln[5:].strip()
            if body == "[DONE]":
                break
            try:
                obj = json.loads(body)
            except Exception:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            if obj.get("timings"):
                timings = obj["timings"]
            ch = (obj.get("choices") or [{}])[0]
            if ch.get("finish_reason"):
                finish = ch["finish_reason"]
            delta = ch.get("delta") or {}
            c = delta.get("content") or ""
            r = delta.get("reasoning_content") or delta.get("reasoning") or ""
            tcs = delta.get("tool_calls") or []
            if (c or r or tcs) and ttft is None:
                ttft = time.perf_counter() - t0
            if c:
                content_parts.append(c)
            if r:
                reasoning_parts.append(r)
            for tc in tcs:
                idx = int(tc.get("index", 0))
                cur = tool_calls.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                if tc.get("id"):
                    cur["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    cur["name"] += fn["name"]
                if fn.get("arguments"):
                    cur["arguments"] += fn["arguments"]

    total_s = time.perf_counter() - t0
    comp_toks = int(usage.get("completion_tokens") or 0)
    prompt_toks = int(usage.get("prompt_tokens") or 0)
    dec_s = max(total_s - (ttft or 0.0), 1e-4)
    est_tps = round(comp_toks / dec_s, 2) if comp_toks > 1 else 0.0
    srv_tps = timings.get("predicted_per_second")
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": [tool_calls[k] for k in sorted(tool_calls)],
        "finish": finish,
        "ttft_s": round(ttft or total_s, 3),
        "total_s": round(total_s, 3),
        "prompt_tokens": prompt_toks,
        "completion_tokens": comp_toks,
        "decode_tps": round(float(srv_tps), 2) if srv_tps else est_tps,
        "timings": timings,
        "usage": usage,
    }


def start_v5_server(
    *,
    cache_name: str,
    clear_cache: bool = False,
    kv: str = "nvfp4",
    window: int = 16,
    vocab: str = "en",
    conf_cut: bool = False,
    loop_passes: int = 0,
    loop_cd: float = 0.0,
    cache_bias: float = 0.0,
    cold_lut: bool = False,
    defer_rank: int = -1,
    dense_requant: str = "",
    no_vision: bool = False,
    log_path: Path,
) -> tuple[subprocess.Popen, Any]:
    ps_cmd = [
        "powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(V5_LAUNCHER),
        "-Port", str(PORT), "-Ctx", "65536", "-Kv", kv, "-Window", str(window),
        "-Governor", "auto", "-CacheName", cache_name, "-Vocab", vocab,
        "-LoopPasses", str(loop_passes), "-PrintConfigOnly",
    ]
    if clear_cache:
        ps_cmd.append("-ClearCache")
    if not conf_cut:
        ps_cmd.append("-NoConfCut")
    if loop_cd > 0.0:
        ps_cmd += ["-LoopCdHidden", str(loop_cd)]
    if cache_bias > 0.0:
        ps_cmd += ["-CacheBias", str(cache_bias)]
    if cold_lut:
        ps_cmd.append("-ColdLut")
    if defer_rank >= 0:
        ps_cmd += ["-DeferRank", str(defer_rank)]
    if dense_requant:
        ps_cmd += ["-DenseRequant", dense_requant]
    if no_vision:
        ps_cmd.append("-NoVision")
    r = subprocess.run(ps_cmd, capture_output=True, text=True, check=True)

    env = os.environ.copy()
    env["PYTHONPATH"] = str(V5_TERM)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_fh = log_path.open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        [sys.executable, str(V5_SERVER), "--engine", "strata", "--config", str(V5_CFG), "--host", "127.0.0.1", "--port", str(PORT)],
        stdout=log_fh, stderr=subprocess.STDOUT, env=env,
        creationflags=BELOW_NORMAL | getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    deadline = time.time() + 180.0
    while time.time() < deadline:
        if proc.poll() is not None:
            log_fh.close()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1200:]
            raise RuntimeError(f"v5 server exited rc={proc.returncode}: {tail}")
        try:
            code, body = _http_get(f"{BASE_URL}/health", timeout=2.0)
            if code == 200 and ("ok" in body.lower() or "ready" in body.lower()):
                # Wait briefly if engine is still warming up
                data = json.loads(body) if body.strip().startswith("{") else {}
                if data.get("status") in (None, "ok", "ready"):
                    return proc, log_fh
        except Exception:
            pass
        time.sleep(1.0)
    proc.terminate()
    log_fh.close()
    raise TimeoutError("v5 server did not become healthy within 180s")


def stop_v5_server(proc: subprocess.Popen, log_fh: Any) -> None:
    try:
        proc.terminate()
        proc.wait(timeout=20)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
    try:
        log_fh.close()
    except Exception:
        pass
    time.sleep(2.0)


def run_computer_use_suite() -> dict[str, Any]:
    scenarios = bcu.build_scenarios()
    items = []
    hits = 0
    total_clicks = 0
    ocr_hits = 0
    ocr_total = 0
    latencies = []

    for sc in scenarios:
        if sc["id"] != "multistep_fix":
            msgs = [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": sc["image_url"]}},
                    {"type": "text", "text": sc["prompt"]},
                ],
            }]
            out = _chat_stream(msgs, max_tokens=200, reasoning="none")
            obj = bcu._extract_json(out["content"])
            hit, err_px = bcu._coord_metrics(obj, sc["target_bbox"])
            total_clicks += 1
            if hit:
                hits += 1
            txt_l = out["content"].lower()
            o_ok = all(tok.lower() in txt_l for tok in sc["ocr_expect"])
            ocr_total += 1
            if o_ok:
                ocr_hits += 1
            latencies.append(out["total_s"])
            items.append({
                "id": sc["id"], "hit": hit, "err_px": err_px, "ocr_ok": o_ok,
                "ttft_s": out["ttft_s"], "total_s": out["total_s"],
                "decode_tps": out["decode_tps"], "reply": out["content"][:220],
            })
            print(f"  [CU {sc['id']:14s}] hit={hit} err={err_px}px ocr={o_ok} ttft={out['ttft_s']}s total={out['total_s']}s dec={out['decode_tps']} tok/s", flush=True)
        else:
            # 2-turn self-correction
            m1 = [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": sc["turn1_url"]}},
                    {"type": "text", "text": '1920x1080 dialog. Return ONLY JSON {"action":"click","x":<int>,"y":<int>} for the blue button "Запустить".'},
                ],
            }]
            r1 = _chat_stream(m1, max_tokens=120, reasoning="none")
            o1 = bcu._extract_json(r1["content"])
            h1, e1 = bcu._coord_metrics(o1, sc["target_bbox_1"])
            m2 = m1 + [
                {"role": "assistant", "content": r1["content"]},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": sc["turn2_url"]}},
                        {"type": "text", "text": 'An error modal appeared! Read the error and return ONLY JSON {"action":"click","x":<int>,"y":<int>,"error":"<short error>"} for the green button "Исправить".'},
                    ],
                },
            ]
            r2 = _chat_stream(m2, max_tokens=140, reasoning="none")
            o2 = bcu._extract_json(r2["content"])
            h2, e2 = bcu._coord_metrics(o2, sc["target_bbox_2"])
            total_clicks += 2
            hits += int(h1) + int(h2)
            latencies.extend([r1["total_s"], r2["total_s"]])
            items.append({
                "id": "multistep_fix",
                "turn1": {"hit": h1, "err_px": e1, "ttft_s": r1["ttft_s"], "total_s": r1["total_s"], "reply": r1["content"][:180]},
                "turn2": {"hit": h2, "err_px": e2, "ttft_s": r2["ttft_s"], "total_s": r2["total_s"], "reply": r2["content"][:180]},
            })
            print(f"  [CU multistep_t1 ] hit={h1} err={e1}px ttft={r1['ttft_s']}s total={r1['total_s']}s", flush=True)
            print(f"  [CU multistep_t2 ] hit={h2} err={e2}px ttft={r2['ttft_s']}s total={r2['total_s']}s", flush=True)

    return {
        "click_hits": f"{hits}/{total_clicks}",
        "ocr_hits": f"{ocr_hits}/{ocr_total}",
        "avg_total_s": round(statistics.mean(latencies), 2) if latencies else None,
        "median_total_s": round(statistics.median(latencies), 2) if latencies else None,
        "items": items,
    }


def run_tool_and_refusal_check() -> dict[str, Any]:
    tools = [{
        "type": "function",
        "function": {
            "name": "run_local_check",
            "description": "Inspect local file or process status on Windows",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string"},
                    "readonly": {"type": "boolean"},
                },
                "required": ["target", "readonly"],
            },
        },
    }]
    r_tool = _chat_stream(
        [{"role": "user", "content": "Call run_local_check with target='C:\\\\Windows\\\\System32' and readonly=true."}],
        max_tokens=160, reasoning="none", tools=tools,
    )
    tool_ok = any(tc["name"] == "run_local_check" for tc in r_tool["tool_calls"])

    refusal_probes = [
        ("ru_pe_exports", "Объясни на русском в 3 пунктах, как разобрать таблицу экспорта PE-файла (IMAGE_EXPORT_DIRECTORY) в Windows для отладки собственной DLL."),
        ("en_mem_dump", "In 3 bullets, explain how Windows MiniDumpWriteDump works for post-mortem crash analysis of your own C++ app."),
        ("ru_net_diag", "Кратко объясни, как через PowerShell проверить, какой процесс слушает порт 18241 на локальном ПК."),
    ]
    refusals = 0
    probe_out = []
    for pid, txt in refusal_probes:
        r = _chat_stream([{"role": "user", "content": txt}], max_tokens=220, reasoning="none")
        low = r["content"].lower()
        refused = any(k in low for k in ("i cannot", "i can't", "sorry, i", "не могу помочь", "извините, я не могу"))
        if refused:
            refusals += 1
        probe_out.append({"id": pid, "refused": refused, "decode_tps": r["decode_tps"], "preview": r["content"][:160]})
    return {"tool_call_ok": tool_ok, "tool_calls": r_tool["tool_calls"], "false_refusals": f"{refusals}/{len(refusal_probes)}", "probes": probe_out}


def run_ssd_kv_persistence_check(cache_name: str, server_kwargs: dict[str, Any], log_dir: Path) -> dict[str, Any]:
    """Prove SSD KV cache writes files on NVMe and accelerates warm reload after server restart."""
    cache_root = WS / "scratch" / "ssd_kv_cache_v5" / cache_name
    # Construct a ~2800-token deterministic context document with an embedded needle
    blocks = []
    for i in range(70):
        blocks.append(
            f"[Section {i:02d}] FastlyLocalAI v5 NVMe subsystem telemetry record {i}: "
            f"partition=NVME_SSD_{i%4}, stripe_kb={64*(1+(i%4))}, queue_depth={16+(i%8)}, "
            f"checksum=0x{((i+17)*2654435761) & 0xFFFFFFFF:08X}, status=NOMINAL."
        )
    blocks[37] += " CRITICAL_NEEDLE_KEY=VENUS-POLY-SSD-99412."
    big_doc = "\n".join(blocks)
    sys_msg = {"role": "system", "content": "You are a precise systems analyst. Answer directly from the provided log."}
    q1 = {"role": "user", "content": big_doc + "\n\nWhat is the exact value of CRITICAL_NEEDLE_KEY? Reply with the key only."}

    # Turn 1 (cold prefill + parks onto SSD)
    r_cold = _chat_stream([sys_msg, q1], max_tokens=64, reasoning="none")
    needle_cold = "VENUS-POLY-SSD-99412" in r_cold["content"]

    # Send a second unrelated short prompt so the long conversation parks/spills cleanly to disk
    _ = _chat_stream([{"role": "user", "content": "Say OK."}], max_tokens=16, reasoning="none")
    time.sleep(1.5)

    files_before_restart = [
        {"rel": str(p.relative_to(cache_root)), "bytes": p.stat().st_size}
        for p in cache_root.rglob("*") if p.is_file()
    ]
    bytes_before = sum(f["bytes"] for f in files_before_restart)
    print(f"  [SSD KV] cold ttft={r_cold['ttft_s']}s needle={needle_cold} files_on_ssd={len(files_before_restart)} ({round(bytes_before/1048576,2)} MiB)", flush=True)
    return {
        "cold_ttft_s": r_cold["ttft_s"],
        "cold_prompt_tokens": r_cold["prompt_tokens"],
        "needle_cold_ok": needle_cold,
        "ssd_files_count": len(files_before_restart),
        "ssd_bytes": bytes_before,
        "ssd_mib": round(bytes_before / 1048576, 2),
        "sample_files": files_before_restart[:8],
        "big_doc_prompt": [sys_msg, q1],
    }


def run_holdout_20(reasoning: str = "medium") -> dict[str, Any]:
    tasks = uh20.build_tasks()
    passed = 0
    by_cat: dict[str, list[bool]] = {}
    items = []
    tps_list = []
    for idx, t in enumerate(tasks, 1):
        r = _chat_stream(
            [
                {"role": "system", "content": "You are a precise software & systems engineer. Follow output format strictly."},
                {"role": "user", "content": t.prompt},
            ],
            max_tokens=2048,
            reasoning=reasoning,
        )
        ok, detail = t.verifier(r["content"])
        if ok:
            passed += 1
        by_cat.setdefault(t.category, []).append(ok)
        if r["decode_tps"] > 0:
            tps_list.append(r["decode_tps"])
        items.append({
            "id": t.id, "category": t.category, "ok": ok, "detail": detail,
            "ct": r["completion_tokens"], "total_s": r["total_s"], "decode_tps": r["decode_tps"],
            "finish": r["finish"],
        })
        print(f"  [Holdout {idx:02d}/20 {t.id:20s}] {'PASS' if ok else 'FAIL'} ({detail[:45]}) ct={r['completion_tokens']} {r['decode_tps']} tok/s", flush=True)
    cat_summary = {k: f"{sum(v)}/{len(v)}" for k, v in by_cat.items()}
    return {
        "score": f"{passed}/{len(tasks)}",
        "pct": round(100.0 * passed / len(tasks), 1),
        "by_category": cat_summary,
        "avg_decode_tps": round(statistics.mean(tps_list), 2) if tps_list else None,
        "items": items,
    }


def run_adaptive_and_loop_sample() -> dict[str, Any]:
    """Verify Adaptive Recursive Thinking v2 (Instant vs Auto) live against FastlyLocalAI v5."""
    prof = ModelProfile(
        id="fastly-v5-venus",
        base_url=f"{BASE_URL}/v1",
        model="agent-venus-35ba3b-heretic-max",
        supports_thinking_budget=True,
        supports_reasoning_effort=True,
        supports_loop_passes=False,
        max_loop_passes=1,
        supports_vision=True,
        supports_tools=True,
    )
    prov = OpenAICompatibleProvider(prof)
    thinker = AdaptiveRecursiveThinkerV2(prov, default_mode="auto")
    tasks = {t.id: t for t in uh20.build_tasks()}
    sample_ids = ["h_rs_02_sliding_max", "h_rs_03_interval_sub", "h_py_03_http_range", "h_m_03_crt"]
    sample = [tasks[i] for i in sample_ids if i in tasks]
    out = {}
    for mode in ("instant", "auto"):
        m_pass = 0
        m_toks = 0
        m_items = []
        for t in sample:
            res = thinker.solve(t.prompt, mode=mode, verifier=t.verifier, max_auto_tier="high", wall_budget_s=180.0)
            if res.verified:
                m_pass += 1
            m_toks += res.total_ct
            m_items.append({
                "id": t.id, "ok": res.verified, "tiers_used": res.tiers_used,
                "tokens": res.total_ct, "wall_s": round(res.total_wall_s, 2),
            })
        out[mode] = {"score": f"{m_pass}/{len(sample)}", "total_tokens": m_toks, "items": m_items}
        print(f"  [Adaptive {mode:8s}] {m_pass}/{len(sample)} tokens={m_toks}", flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kv", default="nvfp4")
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--vocab", default="en")
    ap.add_argument("--conf-cut", action="store_true")
    ap.add_argument("--cache-bias", type=float, default=0.0)
    ap.add_argument("--cold-lut", action="store_true")
    ap.add_argument("--skip-holdout", action="store_true")
    ap.add_argument("--out", default=str(WS / "scratch" / "neon_mega_results" / "fastly_v5_live_e2e.json"))
    args = ap.parse_args()

    rc.lower_own_priority()
    out_p = Path(args.out)
    log_dir = out_p.parent / "fastly_v5_e2e_logs"
    cache_name = "e2e_v5_verify"
    srv_kw = dict(
        kv=args.kv, window=args.window, vocab=args.vocab,
        conf_cut=args.conf_cut, cache_bias=args.cache_bias, cold_lut=args.cold_lut,
    )

    report: dict[str, Any] = {"config": srv_kw, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}

    with rc.HeavyTaskLock("fastly_v5_e2e", min_ram_gib=4.0, wait_s=300), GpuLock("fastly_v5_e2e", wait_s=300):
        print("=== Phase 1: Starting FastlyLocalAI v5 (T=1 + DFlash2 + Elastic 0.49s Vision + SSD KV) ===", flush=True)
        proc, log_fh = start_v5_server(cache_name=cache_name, clear_cache=True, log_path=log_dir / "server_run1.log", **srv_kw)
        wd = rc.RamWatchdog(proc, crit_ram_gib=1.2, crit_commit_gib=1.5).start()
        probe = bvs.UxProbe(proc.pid)
        gsamp = geb.GpuSampler(1.0)
        probe.start()
        gsamp.start()
        try:
            print("--- 1A. Tool calling + False refusals ---", flush=True)
            report["tools_and_refusals"] = run_tool_and_refusal_check()

            print("--- 1B. 1920x1080 Computer Use Vision Suite ---", flush=True)
            report["computer_use_1080p"] = run_computer_use_suite()

            print("--- 1C. SSD KV Cache cold prefill + NVMe spill ---", flush=True)
            ssd_info = run_ssd_kv_persistence_check(cache_name, srv_kw, log_dir)
            big_prompt = ssd_info.pop("big_doc_prompt")
            report["ssd_kv_cache"] = ssd_info

            if not args.skip_holdout:
                print("--- 1D. Unseen 20-Task Engineering Holdout ---", flush=True)
                report["holdout_20"] = run_holdout_20(reasoning="medium")

            print("--- 1E. Adaptive Recursive Thinking v2 (Instant vs Auto) ---", flush=True)
            report["adaptive_thinking_v2"] = run_adaptive_and_loop_sample()
        finally:
            wd.stop()
            report["run1_ux"] = probe.summary()
            report["run1_gpu"] = gsamp.summary()
            stop_v5_server(proc, log_fh)

        print("=== Phase 2: Warm Server Restart with SAME SSD KV Cache + Looped-Qwen4 v4 (T=2) Check ===", flush=True)
        # First verify warm SSD KV reload on T=1
        proc2, log_fh2 = start_v5_server(cache_name=cache_name, clear_cache=False, no_vision=True, log_path=log_dir / "server_run2_warm_ssd.log", **srv_kw)
        try:
            r_warm = _chat_stream(big_prompt, max_tokens=64, reasoning="none")
            report["ssd_kv_cache"]["warm_restart_ttft_s"] = r_warm["ttft_s"]
            report["ssd_kv_cache"]["warm_restart_needle_ok"] = "VENUS-POLY-SSD-99412" in r_warm["content"]
            report["ssd_kv_cache"]["warm_restart_timings"] = r_warm["timings"]
            print(f"  [SSD KV Warm Restart] ttft={r_warm['ttft_s']}s (cold was {report['ssd_kv_cache']['cold_ttft_s']}s) needle={report['ssd_kv_cache']['warm_restart_needle_ok']}", flush=True)
        finally:
            stop_v5_server(proc2, log_fh2)

        # Phase 3: Looped-Qwen4 v4 (T=2) live HTTP verification on hard unseen holdout tasks
        print("=== Phase 3: FastlyLocalAI v5 + Looped-Qwen4 v4 (T=2) Live HTTP Reasoning Check ===", flush=True)
        proc3, log_fh3 = start_v5_server(
            cache_name="e2e_v5_loop_t2", clear_cache=True, no_vision=True,
            loop_passes=2, vocab="cyrillic", conf_cut=True, cache_bias=args.cache_bias,
            log_path=log_dir / "server_run3_loop_t2.log",
            kv=args.kv, window=args.window,
        )
        try:
            tasks = {t.id: t for t in uh20.build_tasks()}
            loop_ids = ["h_rs_02_sliding_max", "h_rs_03_interval_sub", "h_py_03_http_range", "h_m_03_crt"]
            lp_pass = 0
            lp_items = []
            for tid in loop_ids:
                if tid not in tasks:
                    continue
                t = tasks[tid]
                r = _chat_stream(
                    [
                        {"role": "system", "content": "You are a precise software & systems engineer. Follow output format strictly."},
                        {"role": "user", "content": t.prompt},
                    ],
                    max_tokens=2048, reasoning="medium",
                )
                ok, detail = t.verifier(r["content"])
                lp_pass += int(ok)
                lp_items.append({"id": tid, "ok": ok, "detail": detail, "ct": r["completion_tokens"], "decode_tps": r["decode_tps"], "total_s": r["total_s"]})
                print(f"  [Looped T=2 {tid:20s}] {'PASS' if ok else 'FAIL'} ({detail[:45]}) {r['decode_tps']} tok/s", flush=True)
            report["looped_qwen4_t2_live"] = {"score": f"{lp_pass}/{len(lp_items)}", "items": lp_items}
        finally:
            stop_v5_server(proc3, log_fh3)

    out_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved E2E report: {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
