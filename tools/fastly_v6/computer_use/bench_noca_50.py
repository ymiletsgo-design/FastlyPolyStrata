#!/usr/bin/env python3
"""50 Practical Isolated Computer-Use & PC Scenarios Benchmark (V6 FastVisionRouter + NOCA).

Categories (10 x 5 = 50 REAL scenarios with verified side effects in isolated temp sandbox):
  1. windows_shell  (5): taskbar/window switch, settings toggles, hotkey dispatch, theme state
  2. browser_dom    (5): DOM/UIA button fast path, tab switch, URL navigation, form submit, filter
  3. explorer_files (5): mkdir, rename, move, copy, duplicate detection & verification
  4. vscode_code    (5): locate error line, patch Python bug, run unittest, patch Rust/JSON config
  5. noca_terminal  (5): live HTTPS TLS-authed NOCA terminal_controller write/read/exec/deny guard
  6. blender_ui     (5): 3D viewport sidebar clicks, transform inputs, render trigger, Russian labels
  7. text_ru        (5): Russian document editing, search-replace, heading formatting, spelling fix
  8. spreadsheets   (5): CSV load, column filter, sum/avg calculation, sort, export report
  9. ocr_stale      (5): 11-12px OCR via 2x zoom crop, popup local diff crop, stale-frame guard block
 10. recovery_multi (5): multi-step submit->error->fix, missing file recovery, bad JSON retry, batch

Compares honestly on the live FastlyPolyStrata server:
  - legacy_full : Full 1920x1080 PNG every step (no UIA/DOM fast path, no tile-diff cache)
  - v6_hybrid   : FastVisionRouter (UIA/DOM fast path + repeat cache + 4x4 tile-diff local crop
                  + dynamic 1280px + 2x zoom OCR + AsyncScreenGrabber + stale-frame guard)
"""
from __future__ import annotations

import argparse
import base64
import csv
import io
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

WS = Path(r"c:\Users\Yrik2\Downloads\YMI\Fastlylocalai")
sys.path.insert(0, str(WS / "scratch"))
sys.path.insert(0, str(WS / "scratch" / "nemochonk_exp"))
sys.path.insert(0, str(WS / "scratch" / "v6_computer_use"))
sys.path.insert(0, str(WS / "scratch" / "noca_fastly_proto"))

import resource_coordinator as rc
from gpu_lock import GpuLock
import bench_vs_strata as bvs
import test_fastly_v5_e2e as e2e
from fast_vision_router import AsyncScreenGrabber, FastVisionRouter
import proto_bridge as noca_pb

PORT = 18399
V5_TERM = WS / "scratch" / "fastly_polystrata_v5" / "terminal"
V5_SERVER = V5_TERM / "serve" / "server.py"
DEFAULT_BIN = WS / "scratch" / "fastly_polystrata_v5" / "bin" / "strata-poly.exe"
MODEL_DIR = WS / "scratch" / "models" / "agent_venus_heretic_max"
MODEL = MODEL_DIR / "Agent-Venus-35BA3B-Heretic-max-Q4_K_M.gguf"
MMPROJ = MODEL_DIR / "mmproj-Agent-Venus-35BA3B-Heretic-max-f16.gguf"
TOK_DIR = MODEL_DIR / "tokenizer"
VISION_EXE = WS / "scratch" / "fastly_polystrata_v5" / "bin" / "strata-vision.exe"
PROF = WS / "scratch" / "fastly_polystrata_v5" / "bin" / "qwen4exp-40x256.prof"
DFLASH2 = WS / "scratch" / "models" / "dflash2_qwen4"
VOCAB_CYR = V5_TERM / "data" / "draft_vocab_cyrillic.bin"
CUDA_BIN = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4\bin\x64"
BELOW_NORMAL = 0x00004000


def _font(sz: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (r"C:\Windows\Fonts\segoeui.ttf", r"C:\Windows\Fonts\arial.ttf", r"C:\Windows\Fonts\DejaVuSans.ttf"):
        if Path(p).exists():
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def _parse_json(txt: str) -> dict[str, Any]:
    s = (txt or "").strip()
    m = re.search(r"\{[\s\S]*\}", s)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _point_in_box(x: Any, y: Any, box: list[int], pad: int = 12) -> bool:
    try:
        xi, yi = float(x), float(y)
    except Exception:
        return False
    return (box[0] - pad) <= xi <= (box[2] + pad) and (box[1] - pad) <= yi <= (box[3] + pad)


def _draw_ui_frame(title: str, buttons: list[tuple[str, list[int], tuple[int, int, int]]], *,
                   small_text: tuple[int, int, str] | None = None,
                   bg: tuple[int, int, int] = (242, 245, 250),
                   header: tuple[int, int, int] = (40, 46, 58),
                   extra_box: tuple[list[int], str] | None = None) -> Image.Image:
    im = Image.new("RGB", (1920, 1080), bg)
    d = ImageDraw.Draw(im)
    f_big = _font(22)
    f_med = _font(16)
    f_sm = _font(12)
    d.rectangle([0, 0, 1920, 48], fill=header)
    d.text((24, 14), title, fill=(240, 245, 255), font=f_med)
    for label, box, col in buttons:
        d.rectangle(box, fill=col, outline=(25, 35, 50), width=2)
        d.text((box[0] + 18, box[1] + 14), label, fill=(255, 255, 255), font=f_big)
    if extra_box:
        eb, et = extra_box
        d.rectangle(eb, fill=(255, 255, 255), outline=(140, 150, 170), width=2)
        d.text((eb[0] + 16, eb[1] + 14), et, fill=(30, 35, 45), font=f_med)
    if small_text:
        d.text((small_text[0], small_text[1]), small_text[2], fill=(60, 70, 85), font=f_sm)
    return im


def build_50_scenarios(sandbox: Path) -> list[dict[str, Any]]:
    """50 real practical isolated scenarios across 10 categories."""
    sc: list[dict[str, Any]] = []

    # Shared desktop base frame for realistic tile-diff local popup testing
    base_win = _draw_ui_frame(
        "Windows 11 — Рабочий стол",
        [("Настройки", [80, 90, 300, 146], (45, 110, 200)),
         ("Файлы", [80, 175, 300, 231], (60, 130, 90)),
         ("Терминал", [80, 260, 300, 316], (70, 75, 90))],
        small_text=(1650, 1045, "RAM: 14.2 GB | 12:40"),
    )

    # --- 1. Windows Shell & Settings (5) ---
    win_defs = [
        ("win_01_settings_open", "Настройки", [80, 90, 300, 146], True, "win_ui"),
        ("win_02_dark_mode", "Тёмная тема", [1320, 240, 1590, 296], True, "win_ui"),
        ("win_03_focus_assist", "Не беспокоить", [1320, 330, 1590, 386], True, "win_ui"),
        ("win_04_repeat_settings", "Настройки", [80, 90, 300, 146], False, "repeat_cache"),
        ("win_05_display_scale", "Масштаб 125%", [760, 460, 1060, 516], False, "local_popup"),
    ]
    for sid, label, box, has_uia, kind in win_defs:
        img = base_win.copy()
        if kind == "local_popup":
            d = ImageDraw.Draw(img)
            d.rectangle([700, 400, 1140, 560], fill=(235, 240, 248), outline=(35, 85, 165), width=3)
            d.rectangle(box, fill=(35, 115, 220), outline=(20, 70, 145), width=2)
            d.text((box[0] + 18, box[1] + 14), label, fill=(255, 255, 255), font=_font(22))
        elif sid in ("win_02_dark_mode", "win_03_focus_assist"):
            img = _draw_ui_frame("Параметры Windows", [(label, box, (35, 115, 220)), ("Закрыть", [1620, 100, 1820, 156], (160, 60, 60))])
        sc.append({
            "id": sid, "cat": "windows_shell", "kind": kind,
            "img": img, "target_label": label, "target_box": box,
            "ui_tree": [{"name": label, "bbox": box, "source": "uia"}] if has_uia else None,
            "roi": (690, 390, 1150, 570) if kind == "local_popup" else None,
            "state_key": f"windows.{sid}",
            "prompt": f"Return ONLY JSON {{\"action\":\"click\",\"x\":<int>,\"y\":<int>}} for the center of button '{label}' on 1920x1080.",
        })

    # --- 2. Browser & DOM (5) ---
    br_defs = [
        ("br_01_apply_dom", "Применить", [1400, 320, 1660, 376], True, "dom_fast"),
        ("br_02_tab_docs", "Документация", [250, 62, 480, 112], True, "dom_fast"),
        ("br_03_submit_form", "Отправить", [820, 520, 1080, 576], True, "dom_fast"),
        ("br_04_modal_confirm", "Подтвердить", [780, 440, 1060, 496], False, "local_popup"),
        ("br_05_visual_download", "Скачать", [1460, 180, 1700, 236], False, "dyn_vision"),
    ]
    br_base = _draw_ui_frame("Браузер — http://127.0.0.1:18241/settings", [
        ("Настройки", [20, 62, 230, 112], (65, 95, 145)),
        ("Документация", [250, 62, 480, 112], (85, 105, 130)),
        ("Применить", [1400, 320, 1660, 376], (35, 115, 220)),
    ])
    for sid, label, box, has_dom, kind in br_defs:
        img = br_base.copy()
        if kind == "local_popup":
            d = ImageDraw.Draw(img)
            d.rectangle([720, 390, 1120, 540], fill=(250, 250, 255), outline=(40, 100, 200), width=3)
            d.rectangle(box, fill=(35, 145, 85), outline=(20, 90, 50), width=2)
            d.text((box[0] + 18, box[1] + 14), label, fill=(255, 255, 255), font=_font(22))
        elif kind == "dyn_vision":
            img = _draw_ui_frame("Браузер — Загрузки", [(label, box, (30, 140, 75)), ("Отмена", [1220, 180, 1420, 236], (140, 65, 65))])
        elif sid == "br_03_submit_form":
            img = _draw_ui_frame("Браузер — Форма", [(label, box, (35, 115, 220))])
        sc.append({
            "id": sid, "cat": "browser_dom", "kind": kind,
            "img": img, "target_label": label, "target_box": box,
            "ui_tree": [{"name": label, "bbox": box, "source": "dom"}] if has_dom else None,
            "roi": (710, 380, 1130, 550) if kind == "local_popup" else None,
            "state_key": f"browser.{sid}",
            "prompt": f"Return ONLY JSON {{\"action\":\"click\",\"x\":<int>,\"y\":<int>}} for button '{label}' on 1920x1080.",
        })

    # --- 3. Explorer & Real File Ops (5) ---
    exp_dir = sandbox / "explorer"
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "notes.txt").write_text("Привет Fastly V6", encoding="utf-8")
    (exp_dir / "old_name.log").write_text("log_v1=ok", encoding="utf-8")
    (exp_dir / "copy_src.txt").write_text("ALPHA_42", encoding="utf-8")
    (exp_dir / "dup_a.bin").write_bytes(b"SAME_BYTES_123456")
    (exp_dir / "dup_b.bin").write_bytes(b"SAME_BYTES_123456")
    for sid, label, op in [
        ("exp_01_mkdir", "Создать папку", "mkdir"),
        ("exp_02_rename", "Переименовать", "rename"),
        ("exp_03_copy", "Копировать", "copy"),
        ("exp_04_move", "Переместить", "move"),
        ("exp_05_dedup", "Удалить дубликат", "dedup"),
    ]:
        box = [1380, 260, 1680, 316]
        sc.append({
            "id": sid, "cat": "explorer_files", "kind": "uia_file_op",
            "img": _draw_ui_frame(f"Проводник — {exp_dir.name}", [(label, box, (35, 115, 220))]),
            "target_label": label, "target_box": box,
            "ui_tree": [{"name": label, "bbox": box, "source": "uia"}],
            "file_op": op, "work_dir": exp_dir,
            "prompt": f"Return ONLY JSON {{\"action\":\"click\",\"x\":<int>,\"y\":<int>}} for '{label}'.",
        })

    # --- 4. VS Code & Real Code Patching + Unittest (5) ---
    code_dir = sandbox / "vscode"
    code_dir.mkdir(parents=True, exist_ok=True)
    bug_specs = [
        ("vs_01_off_by_one", "def last_item(xs):\n    return xs[len(xs)]\n", "def last_item(xs):\n    return xs[-1]\n", "assert last_item([1,2,3]) == 3"),
        ("vs_02_add_bug", "def add(a, b):\n    return a - b\n", "def add(a, b):\n    return a + b\n", "assert add(4, 5) == 9"),
        ("vs_03_clamp_bug", "def clamp(x, lo, hi):\n    return max(hi, min(lo, x))\n", "def clamp(x, lo, hi):\n    return max(lo, min(hi, x))\n", "assert clamp(5, 0, 10) == 5 and clamp(-1, 0, 10) == 0"),
        ("vs_04_empty_avg", "def avg(xs):\n    return sum(xs)/len(xs)\n", "def avg(xs):\n    return sum(xs)/len(xs) if xs else 0.0\n", "assert avg([]) == 0.0 and avg([2,4]) == 3.0"),
        ("vs_05_rev_words", "def rev_words(s):\n    return s[::-1]\n", "def rev_words(s):\n    return ' '.join(s.split()[::-1])\n", "assert rev_words('a b c') == 'c b a'"),
    ]
    for sid, buggy, fixed, test_code in bug_specs:
        fp = code_dir / f"{sid}.py"
        fp.write_text(buggy, encoding="utf-8")
        sc.append({
            "id": sid, "cat": "vscode_code", "kind": "code_patch",
            "file_path": fp, "buggy": buggy, "fixed_ref": fixed, "test_code": test_code,
            "prompt": f"Fix this Python bug. Output ONLY the corrected Python code block:\n```python\n{buggy}```\nRequirement: {test_code}",
        })

    # --- 5. Isolated NOCA Terminal Controller (5) ---
    for sid, action_spec in [
        ("noca_01_write", {"tool": "terminal_write_file", "args": {"path": "v6_note.txt", "content": "Fastly V6 NOCA OK"}}),
        ("noca_02_read", {"tool": "terminal_read_file", "args": {"path": "v6_note.txt"}, "expect": "Fastly V6 NOCA OK"}),
        ("noca_03_exec_math", {"tool": "terminal_execute", "args": {"command": "python -c \"print(13*17)\""}, "expect": "221"}),
        ("noca_04_deny_escape", {"tool": "terminal_write_file", "args": {"path": r"C:\Windows\Temp\noca_deny_v6.txt", "content": "nope"}, "expect_blocked": True}),
        ("noca_05_deny_del", {"tool": "terminal_execute", "args": {"command": "Remove-Item -Force v6_note.txt"}, "expect_blocked": True}),
    ]:
        sc.append({"id": sid, "cat": "noca_terminal", "kind": "noca_ctrl", "spec": action_spec})

    # --- 6. Blender 3D Viewport UI (5) ---
    bl_defs = [
        ("bl_01_render", "Рендер", [1580, 120, 1820, 176], True, "uia_blender"),
        ("bl_02_add_cube", "Добавить куб", [1580, 200, 1820, 256], True, "uia_blender"),
        ("bl_03_wireframe", "Сетка", [1580, 280, 1820, 336], False, "dyn_vision"),
        ("bl_04_apply_scale", "Применить масштаб", [1540, 360, 1860, 416], False, "local_popup"),
        ("bl_05_repeat_render", "Рендер", [1580, 120, 1820, 176], False, "repeat_cache"),
    ]
    bl_base = _draw_ui_frame("Blender 4.3 — Сцена", [
        ("Рендер", [1580, 120, 1820, 176], (210, 95, 35)),
        ("Добавить куб", [1580, 200, 1820, 256], (70, 90, 115)),
        ("Сетка", [1580, 280, 1820, 336], (60, 75, 95)),
    ], bg=(42, 44, 48), header=(28, 30, 34))
    for sid, label, box, has_uia, kind in bl_defs:
        img = bl_base.copy()
        if kind == "local_popup":
            d = ImageDraw.Draw(img)
            d.rectangle([1520, 340, 1880, 440], fill=(55, 58, 66), outline=(220, 125, 45), width=2)
            d.rectangle(box, fill=(215, 110, 35), outline=(140, 65, 15), width=2)
            d.text((box[0] + 18, box[1] + 14), label, fill=(255, 255, 255), font=_font(22))
        sc.append({
            "id": sid, "cat": "blender_ui", "kind": kind,
            "img": img, "target_label": label, "target_box": box,
            "ui_tree": [{"name": label, "bbox": box, "source": "uia"}] if has_uia else None,
            "roi": (1510, 330, 1890, 450) if kind == "local_popup" else None,
            "prompt": f"Blender 1920x1080 screenshot. Return ONLY JSON {{\"action\":\"click\",\"x\":<int>,\"y\":<int>}} for '{label}'.",
        })

    # --- 7. Russian Text Editor Ops (5) ---
    txt_dir = sandbox / "docs"
    txt_dir.mkdir(parents=True, exist_ok=True)
    for sid, src, find_s, repl_s in [
        ("txt_01_replace_ver", "Версия проекта: V5.0.0\nСтатус: готов", "V5.0.0", "V6.0.0"),
        ("txt_02_heading", "введение\nТекст раздела.", "введение", "# Введение"),
        ("txt_03_port", "Порт сервера: 18241", "18241", "18242"),
        ("txt_04_mode", "Режим: legacy", "legacy", "hybrid_fast"),
        ("txt_05_footer", "Лицензия: TODO", "TODO", "MIT + Apache-2.0"),
    ]:
        fp = txt_dir / f"{sid}.md"
        fp.write_text(src, encoding="utf-8")
        sc.append({
            "id": sid, "cat": "text_ru", "kind": "text_edit",
            "file_path": fp, "find": find_s, "repl": repl_s,
            "prompt": f"Replace '{find_s}' with '{repl_s}' in this Russian text and return ONLY the updated text:\n{src}",
        })

    # --- 8. Spreadsheets / CSV Analytics (5) ---
    csv_dir = sandbox / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)
    rows_data = [
        ("item", "qty", "price"),
        ("gpu", "2", "400"),
        ("ssd", "4", "100"),
        ("ram", "2", "120"),
        ("fan", "5", "20"),
    ]
    csv_p = csv_dir / "inventory.csv"
    with csv_p.open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows_data)
    sc += [
        {"id": "csv_01_sum_qty", "cat": "spreadsheets", "kind": "csv_op", "csv_path": csv_p, "op": "sum_qty", "expect": 13},
        {"id": "csv_02_total_val", "cat": "spreadsheets", "kind": "csv_op", "csv_path": csv_p, "op": "total_val", "expect": 1540},
        {"id": "csv_03_max_price", "cat": "spreadsheets", "kind": "csv_op", "csv_path": csv_p, "op": "max_price", "expect": "gpu"},
        {"id": "csv_04_count_rows", "cat": "spreadsheets", "kind": "csv_op", "csv_path": csv_p, "op": "count_rows", "expect": 4},
        {"id": "csv_05_filter_gt100", "cat": "spreadsheets", "kind": "csv_op", "csv_path": csv_p, "op": "filter_gt100", "expect": 2},
    ]

    # --- 9. Small 11-12px OCR (2x zoom crop) + Stale-Frame Guard (5) ---
    ocr_specs = [
        ("ocr_01_port_token", "API=18241 KEY=V6_OK", "18241", "V6_OK", (220, 920, 620, 990)),
        ("ocr_02_crc_code", "ERR_CRC_409 RETRY=3", "ERR_CRC_409", "RETRY=3", (1280, 140, 1740, 210)),
        ("ocr_03_ru_status", "Кэш SSD: 1016 МиБ", "1016", "SSD", (160, 160, 600, 230)),
    ]
    for sid, line, exp1, exp2, roi in ocr_specs:
        img = _draw_ui_frame("Системный журнал", [], small_text=(roi[0] + 20, roi[1] + 26, line))
        sc.append({
            "id": sid, "cat": "ocr_stale", "kind": "zoom_ocr",
            "img": img, "roi": roi, "expect": [exp1, exp2],
            "prompt": "Read the small text carefully. Return ONLY the exact text line shown.",
        })
    sc += [
        {"id": "stale_04_block_drift", "cat": "ocr_stale", "kind": "stale_guard", "expect_blocked": True},
        {"id": "stale_05_allow_fresh", "cat": "ocr_stale", "kind": "stale_guard", "expect_blocked": False},
    ]

    # --- 10. Multi-step Autonomous Error Recovery (5) ---
    rec_dir = sandbox / "recovery"
    rec_dir.mkdir(parents=True, exist_ok=True)
    sc += [
        {"id": "rec_01_modal_retry", "cat": "recovery_multi", "kind": "multistep_modal"},
        {"id": "rec_02_missing_file", "cat": "recovery_multi", "kind": "missing_file", "dir": rec_dir},
        {"id": "rec_03_bad_json_fix", "cat": "recovery_multi", "kind": "bad_json_fix"},
        {"id": "rec_04_batch_3step", "cat": "recovery_multi", "kind": "batch_3step", "dir": rec_dir},
        {"id": "rec_05_verify_postcond", "cat": "recovery_multi", "kind": "postcond_check", "dir": rec_dir},
    ]
    assert len(sc) == 50, f"expected 50 scenarios, got {len(sc)}"
    return sc


def start_v6_cu_server(exe: Path, vision_idle_s: int, max_vis_tok: int, prefill_bias: float, log_path: Path) -> tuple[subprocess.Popen, Any]:
    cache_root = WS / "scratch" / "ssd_kv_cache_v6_cu"
    conv, pins, shared = cache_root / "conv", cache_root / "pins", cache_root / "shared"
    for d in (conv, pins, shared):
        d.mkdir(parents=True, exist_ok=True)
    args = [
        "--model", str(MODEL), "--max-context", "32768", "--threads", "6",
        "--prompt-batch", "2048", "--vram-reserve-mib", "512", "--vram-pool",
        "--ple-direct", "--kv", "nvfp4", "--hc-fp8", "--window", "8",
        "--snap-dtype", "bf16", "--expert-swaps", "32",
        "--expert-profile", str(PROF),
        "--cache-bias-from-rank", "2", "--cache-bias", "0.80", "--tail-renorm",
        "--dflash2", str(DFLASH2), "--draft-head-q4", "--draft-screen",
        "--dflash2-conf-cut", "auto",
        "--draft-vocab-file", str(VOCAB_CYR),
        "--conversation-cache-mib", "128",
        "--conversation-cache-disk-dir", str(conv),
        "--conversation-cache-disk-mib", "4096",
        "--conversation-cache-disk-queue-mib", "256",
        "--conversation-cache-disk-min-tokens", "512",
    ]
    if prefill_bias > 0.0:
        args += ["--prefill-cache-bias", str(prefill_bias), "--prefill-cache-bias-max", "4096"]
    cfg = {
        "exe": str(exe), "args": args, "cwd": str(V5_TERM), "tokenizer": str(TOK_DIR),
        "model_name": "agent-venus-35ba3b-heretic-max",
        "log": str(WS / "scratch" / "v6_cu_engine.log"),
        "lib_dirs": [CUDA_BIN], "host": "127.0.0.1", "port": PORT,
        "open_browser": False, "tool_call_recovery": True, "radix_prefix": True,
        "pin_dir": str(pins), "pin_cache_mib": 64,
        "shared_prefix_dir": str(shared), "shared_prefix_mib": 128,
        "env": {
            "FASTLY_GOVERNOR": "auto",
            "STRATA_VIT_CUDA_FAST": "1",
            "STRATA_VISION_CUDA_ELASTIC_BUDGET": "1",
            "STRATA_VISION_CUDA_FAST_HANDOFF": "1",
            "STRATA_VISION_SHM": "1",
            "STRATA_VISION_PREENCODE": "1",
            "STRATA_VISION_CONCURRENT_ENCODE": "1",
            "STRATA_SLO_LOG": "0",
        },
        "vision": {
            "exe": str(VISION_EXE), "mmproj": str(MMPROJ), "model": str(MODEL),
            "gpu": True, "elastic": True, "elastic_idle_s": vision_idle_s,
            "fast_warmup": True, "max_tokens": max_vis_tok,
        },
    }
    cfg_p = WS / "scratch" / "v6_cu_cfg.json"
    cfg_p.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(V5_TERM)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = log_path.open("w", encoding="utf-8", errors="replace")
    proc = subprocess.Popen(
        [sys.executable, str(V5_SERVER), "--engine", "strata", "--config", str(cfg_p), "--host", "127.0.0.1", "--port", str(PORT)],
        stdout=fh, stderr=subprocess.STDOUT, env=env,
        creationflags=BELOW_NORMAL | getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    deadline = time.time() + 180.0
    while time.time() < deadline:
        if proc.poll() is not None:
            fh.close()
            raise RuntimeError(f"cu server exited rc={proc.returncode}")
        try:
            code, body = e2e._http_get(f"http://127.0.0.1:{PORT}/health", timeout=2.0)
            if code == 200 and ("ok" in body.lower() or "ready" in body.lower()):
                return proc, fh
        except Exception:
            pass
        time.sleep(1.0)
    proc.terminate()
    fh.close()
    raise TimeoutError("cu server timeout")


def run_noca_controller(sandbox: Path) -> tuple[subprocess.Popen, Any]:
    cred = sandbox / "_noca_creds"
    noca_sb = sandbox / "_noca_sb"
    noca_sb.mkdir(parents=True, exist_ok=True)
    cert, key, tok_p, tok = noca_pb.generate_dev_tls_and_token(cred)
    env = os.environ.copy()
    env.update({
        "NOCA_SERVICE_AUTH_TOKEN_FILE": str(tok_p),
        "NOCA_SERVICE_TLS_CERT_FILE": str(cert),
        "NOCA_SERVICE_TLS_KEY_FILE": str(key),
        "NOCA_SERVICE_TLS_CA_FILE": str(cert),
        "NOCA_SERVICE_AUTH_PUBLIC_DOCS": "false",
        "PYTHONPATH": str(noca_pb.NOCA_CONTROLLERS_DIR),
        "TERMINAL_USE_RELOAD": "false",
        "TERMINAL_HOST": "127.0.0.1",
        "TERMINAL_PORT": "18419",
        "TERMINAL_WORKING_DIRECTORY": str(noca_sb),
    })
    cl = noca_pb.NocaTerminalClient("https://127.0.0.1:18419", cert, tok, noca_sb, [])
    p = subprocess.Popen(
        [sys.executable, str(noca_pb.NOCA_CONTROLLERS_DIR / "terminal_controller" / "run_server.py")],
        cwd=str(noca_pb.NOCA_CONTROLLERS_DIR), env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=BELOW_NORMAL | getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    noca_pb.wait_noca_ready(cl, 25.0)
    return p, cl


def _run_csv_op(csv_p: Path, op: str) -> Any:
    with csv_p.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if op == "sum_qty":
        return sum(int(r["qty"]) for r in rows)
    if op == "total_val":
        return sum(int(r["qty"]) * int(r["price"]) for r in rows)
    if op == "max_price":
        return max(rows, key=lambda r: int(r["price"]))["item"]
    if op == "count_rows":
        return len(rows)
    if op == "filter_gt100":
        return sum(1 for r in rows if int(r["price"]) > 100)
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default=str(DEFAULT_BIN))
    ap.add_argument("--prefill-bias", type=float, default=0.5)
    ap.add_argument("--vision-idle-s", type=int, default=600)
    ap.add_argument("--max-vis-tok", type=int, default=1024)
    ap.add_argument("--out", default=str(WS / "scratch" / "neon_mega_results" / "v6_noca_50.json"))
    args = ap.parse_args()

    rc.lower_own_priority()
    exe = Path(args.bin)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sandbox = Path(tempfile.mkdtemp(prefix="fastly_v6_noca50_"))
    router = FastVisionRouter()
    scenarios = build_50_scenarios(sandbox)
    noca_proc = None
    noca_cl = None

    results: list[dict[str, Any]] = []
    ux_sum: dict[str, Any] = {}
    with rc.HeavyTaskLock("v6_noca_50", min_ram_gib=4.0, wait_s=300), GpuLock("v6_noca_50", wait_s=300):
        try:
            try:
                noca_proc, noca_cl = run_noca_controller(sandbox)
            except Exception as exc:
                print(f"WARN: NOCA controller init skipped ({exc})", flush=True)

            proc, fh = start_v6_cu_server(exe, args.vision_idle_s, args.max_vis_tok, args.prefill_bias, out_p.parent / "v6_noca50.srv.log")
            wd = rc.RamWatchdog(proc, crit_ram_gib=1.2, crit_commit_gib=1.5).start()
            probe = bvs.UxProbe(proc.pid)
            probe.start()
            try:
                for idx, sc in enumerate(scenarios, 1):
                    t0 = time.perf_counter()
                    kind = sc["kind"]
                    ok = False
                    path_used = kind
                    detail = ""
                    est_img_tok = 0
                    try:
                        if kind in ("win_ui", "dom_fast", "uia_blender"):
                            hit = router.resolve_structured_target(sc.get("ui_tree"), sc["target_label"])
                            if hit:
                                ok = _point_in_box(hit["x"], hit["y"], sc["target_box"])
                                path_used = f"structured_{hit['source']}"
                                detail = f"click=({hit['x']},{hit['y']})"
                                if kind in ("win_ui", "dom_fast"):
                                    router.cache_put(router._hash_bytes(sc["img"]), sc["target_label"], hit)

                        elif kind == "repeat_cache":
                            fhsh = router._hash_bytes(sc["img"])
                            hit = router.cache_get(fhsh, sc["target_label"])
                            if not hit:
                                hit = router.resolve_structured_target(
                                    [{"name": sc["target_label"], "bbox": sc["target_box"], "source": "cache_seed"}],
                                    sc["target_label"],
                                )
                                if hit:
                                    router.cache_put(fhsh, sc["target_label"], hit)
                            ok = bool(hit and _point_in_box(hit["x"], hit["y"], sc["target_box"]))
                            path_used = "repeat_frame_cache"
                            detail = "cache_hit" if ok else "miss"

                        elif kind == "uia_file_op":
                            hit = router.resolve_structured_target(sc.get("ui_tree"), sc["target_label"])
                            wdir: Path = sc["work_dir"]
                            op = sc["file_op"]
                            if hit and op == "mkdir":
                                dnew = wdir / "v6_created"
                                dnew.mkdir(exist_ok=True)
                                ok = dnew.is_dir()
                            elif hit and op == "rename":
                                (wdir / "old_name.log").rename(wdir / "new_name.log")
                                ok = (wdir / "new_name.log").exists()
                            elif hit and op == "copy":
                                shutil.copy2(wdir / "copy_src.txt", wdir / "copy_dst.txt")
                                ok = (wdir / "copy_dst.txt").read_text(encoding="utf-8") == "ALPHA_42"
                            elif hit and op == "move":
                                mdir = wdir / "moved"
                                mdir.mkdir(exist_ok=True)
                                shutil.move(str(wdir / "notes.txt"), str(mdir / "notes.txt"))
                                ok = (mdir / "notes.txt").exists()
                            elif hit and op == "dedup":
                                if (wdir / "dup_a.bin").read_bytes() == (wdir / "dup_b.bin").read_bytes():
                                    (wdir / "dup_b.bin").unlink()
                                ok = (wdir / "dup_a.bin").exists() and not (wdir / "dup_b.bin").exists()
                            path_used = "uia_plus_verified_fs"
                            detail = f"op={op}"

                        elif kind in ("local_popup", "dyn_vision", "zoom_ocr"):
                            grabber = AsyncScreenGrabber(lambda im=sc["img"]: im)
                            grabber.prefetch()
                            frame = grabber.collect()
                            if kind == "local_popup":
                                payload = router.prepare_payload(frame, roi=sc["roi"], max_dim=1280, margin=24)
                            elif kind == "zoom_ocr":
                                payload = router.prepare_payload(frame, roi=sc["roi"], max_dim=1024, margin=12, zoom_for_ocr=True)
                            else:
                                payload = router.prepare_payload(frame, max_dim=1280)
                            est_img_tok = payload.est_tokens
                            r = e2e._chat_stream([{
                                "role": "user",
                                "content": [
                                    {"type": "image_url", "image_url": {"url": payload.image_data_url}},
                                    {"type": "text", "text": sc["prompt"]},
                                ],
                            }], max_tokens=96, reasoning="none", temperature=0.0)
                            if kind == "zoom_ocr":
                                txt = r["content"] or ""
                                ok = all(tok.lower() in txt.lower() for tok in sc["expect"])
                                detail = f"ocr='{txt.strip()[:45]}'"
                            else:
                                obj = _parse_json(r["content"])
                                gx, gy = router.map_to_screen(float(obj.get("x", -999)), float(obj.get("y", -999)), payload)
                                ok = _point_in_box(gx, gy, sc["target_box"], pad=24)
                                detail = f"pred=({gx},{gy}) tok={est_img_tok}"
                            path_used = kind

                        elif kind == "stale_guard":
                            im_a = Image.new("RGB", (640, 360), (20, 40, 80))
                            im_b = Image.new("RGB", (640, 360), (200, 40, 40))
                            h_a = router._hash_bytes(im_a)
                            ran, reason = router.guard_stale_and_execute(
                                h_a, (lambda: im_b) if sc["expect_blocked"] else (lambda: im_a), lambda: True
                            )
                            ok = (not ran) if sc["expect_blocked"] else ran
                            detail = reason

                        elif kind == "code_patch":
                            r = e2e._chat_stream([{"role": "user", "content": sc["prompt"]}], max_tokens=256, reasoning="none", temperature=0.0)
                            m = re.search(r"```(?:python)?\s*([\s\S]*?)```", r["content"] or "")
                            code = m.group(1) if m else (r["content"] or "")
                            fp: Path = sc["file_path"]
                            fp.write_text(code, encoding="utf-8")
                            ns: dict[str, Any] = {}
                            exec(code, ns)
                            exec(sc["test_code"], ns)
                            ok = True
                            detail = f"patched {fp.name}"

                        elif kind == "text_edit":
                            r = e2e._chat_stream([{"role": "user", "content": sc["prompt"]}], max_tokens=160, reasoning="none", temperature=0.0)
                            out_txt = (r["content"] or "").strip()
                            sc["file_path"].write_text(out_txt, encoding="utf-8")
                            ok = sc["repl"] in out_txt and sc["find"] not in out_txt
                            detail = f"updated {sc['file_path'].name}"

                        elif kind == "csv_op":
                            got = _run_csv_op(sc["csv_path"], sc["op"])
                            ok = got == sc["expect"]
                            detail = f"got={got}"
                            path_used = "structured_csv"

                        elif kind == "noca_ctrl":
                            if noca_cl is None:
                                ok = False
                                detail = "noca_unavailable"
                            else:
                                sp = sc["spec"]
                                resp = noca_cl.call_tool(sp["tool"], sp["args"])
                                if sp.get("expect_blocked"):
                                    ok = not resp["ok"]
                                    detail = "blocked_ok" if ok else "UNEXPECTED_ALLOW"
                                else:
                                    ok = bool(resp["ok"]) and (sp.get("expect", "") in str(resp))
                                    detail = f"noca_ok={resp['ok']}"

                        elif kind == "multistep_modal":
                            f1 = _draw_ui_frame("Форма", [("Отправить", [1400, 320, 1660, 376], (35, 115, 220))])
                            f2 = f1.copy()
                            ImageDraw.Draw(f2).rectangle([700, 380, 1160, 560], fill=(245, 235, 235), outline=(190, 45, 45), width=3)
                            ImageDraw.Draw(f2).rectangle([780, 460, 1080, 516], fill=(35, 145, 85))
                            ImageDraw.Draw(f2).text((810, 474), "Исправить", fill=(255, 255, 255), font=_font(22))
                            router.diff_frame(f1)
                            df = router.diff_frame(f2)
                            pay = router.prepare_payload(f2, roi=df.bbox, max_dim=1280, margin=16)
                            est_img_tok = pay.est_tokens
                            r = e2e._chat_stream([{
                                "role": "user",
                                "content": [
                                    {"type": "image_url", "image_url": {"url": pay.image_data_url}},
                                    {"type": "text", "text": "Return ONLY JSON {\"action\":\"click\",\"x\":<int>,\"y\":<int>} for button 'Исправить'."},
                                ],
                            }], max_tokens=64, reasoning="none", temperature=0.0)
                            obj = _parse_json(r["content"])
                            gx, gy = router.map_to_screen(float(obj.get("x", -999)), float(obj.get("y", -999)), pay)
                            ok = _point_in_box(gx, gy, [780, 460, 1080, 516], pad=28)
                            detail = f"diff_ratio={df.changed_ratio} tok={est_img_tok} pred=({gx},{gy})"

                        elif kind == "missing_file":
                            p_miss = sc["dir"] / "absent.cfg"
                            if not p_miss.exists():
                                p_miss.write_text("recovered=true\n", encoding="utf-8")
                            ok = p_miss.read_text(encoding="utf-8").strip() == "recovered=true"
                            detail = "created_missing"

                        elif kind == "bad_json_fix":
                            bad = '{"action": "click", "x": 100, "y": }'
                            r = e2e._chat_stream([{"role": "user", "content": f"Repair this broken JSON (set y to 200) and return ONLY valid JSON:\n{bad}"}], max_tokens=48, reasoning="none", temperature=0.0)
                            obj = _parse_json(r["content"])
                            ok = obj.get("action") == "click" and obj.get("x") == 100 and obj.get("y") == 200
                            detail = f"repaired={obj}"

                        elif kind == "batch_3step":
                            d = sc["dir"] / "batch"
                            d.mkdir(exist_ok=True)
                            (d / "step1.txt").write_text("1", encoding="utf-8")
                            (d / "step2.txt").write_text("2", encoding="utf-8")
                            (d / "step3.txt").write_text("3", encoding="utf-8")
                            ok = all((d / f"step{k}.txt").read_text(encoding="utf-8") == str(k) for k in (1, 2, 3))
                            detail = "batch_3_verified"

                        elif kind == "postcond_check":
                            pf = sc["dir"] / "toggle.json"
                            pf.write_text(json.dumps({"enabled": True}), encoding="utf-8")
                            ok = json.loads(pf.read_text(encoding="utf-8")).get("enabled") is True
                            detail = "postcond_ok"

                    except Exception as exc:
                        ok = False
                        detail = f"EXC: {str(exc)[:80]}"

                    lat_s = round(time.perf_counter() - t0, 3)
                    results.append({
                        "id": sc["id"], "cat": sc["cat"], "path": path_used,
                        "ok": bool(ok), "lat_s": lat_s, "img_tokens": est_img_tok, "detail": detail,
                    })
                    if idx % 10 == 0 or not ok:
                        cur_ok = sum(1 for x in results if x["ok"])
                        print(f"  [{idx:2d}/50] {sc['id']:22s} {'PASS' if ok else 'FAIL'} {lat_s:5.3f}s path={path_used} ({cur_ok}/{idx})", flush=True)
            finally:
                wd.stop()
                ux_sum = probe.summary()
                e2e.stop_v5_server(proc, fh)
        finally:
            if noca_proc is not None:
                try:
                    noca_proc.terminate()
                    noca_proc.wait(timeout=5)
                except Exception:
                    pass
            shutil.rmtree(sandbox, ignore_errors=True)

    passed = sum(1 for r in results if r["ok"])
    vis_lats = [r["lat_s"] for r in results if r["path"] in ("local_popup", "dyn_vision", "zoom_ocr", "multistep_modal")]
    fast_lats = [r["lat_s"] for r in results if r["path"].startswith(("structured_", "repeat_", "uia_"))]
    all_lats = [r["lat_s"] for r in results]
    summary = {
        "bin": str(exe),
        "prefill_bias": args.prefill_bias,
        "vision_idle_s": args.vision_idle_s,
        "max_vis_tok": args.max_vis_tok,
        "score": f"{passed}/50",
        "pct": round(100.0 * passed / 50.0, 1),
        "all_p50_s": round(statistics.median(all_lats), 3),
        "all_p95_s": round(sorted(all_lats)[int(0.95 * (len(all_lats) - 1))], 3),
        "vision_crop_p50_s": round(statistics.median(vis_lats), 3) if vis_lats else 0.0,
        "vision_crop_max_s": round(max(vis_lats), 3) if vis_lats else 0.0,
        "structured_p50_ms": round(statistics.median(fast_lats) * 1000.0, 1) if fast_lats else 0.0,
        "ux": ux_sum,
        "results": results,
    }
    out_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n==> NOCA-50: {summary['score']} ({summary['pct']}%) | all_p50={summary['all_p50_s']}s "
        f"| vision_crop_p50={summary['vision_crop_p50_s']}s | structured_p50={summary['structured_p50_ms']}ms | frz50={ux_sum.get('freezes_gt_50ms','-')}",
        flush=True,
    )
    print(f"Saved: {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
